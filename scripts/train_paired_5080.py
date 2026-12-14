"""Paired 5080 run. Preserve original CIFAR10 sample order, transforms, model, SGD and evaluation."""

import sys, os, time, json, random, hashlib, math, argparse, ctypes, csv, statistics, subprocess
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch, torchvision, numpy as np
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from src.resnet import create_model

ROOT = Path.cwd()
DATA = Path(os.environ.get("CIFAR10_DATA", ROOT / "data"))
HERE = Path(__file__).resolve().parent
MODELS = ["plain20", "plain56", "resnet20", "resnet56"]


def load(p):
    return json.loads(Path(p).read_bytes())


def write(p, x):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2), encoding="utf-8")
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load("results/seed1/plain20/config.json")
    assert (
        torch.__version__ == cfg["torch"]
        and torchvision.__version__ == cfg["torchvision"]
        and np.__version__ == cfg["numpy"]
    )
    assert torch.cuda.get_device_name() == cfg["gpu"]
    for key, f in [
        ("mean", DATA / "cifar10_train_mean.npy"),
        ("model", "src/resnet.py"),
        ("data_code", "src/data.py"),
        ("trainer", "scripts/train_comparison.py"),
    ]:
        digests = {sha(f)}
        if str(f).endswith(".py"):
            lf = Path(f).read_bytes().replace(b"\r\n", b"\n")
            digests.update(hashlib.sha256(v).hexdigest() for v in (lf, lf.replace(b"\n", b"\r\n")))
        if cfg[key + "_sha256"] not in digests:
            raise ValueError(f"Unexpected input or source: {f}")


def worker_draws(base, n=12544):
    # torch.rand and the two scalar torch.randint calls draw one MT19937 value each.
    v = np.random.RandomState(base & 0xFFFFFFFF).randint(0, 2**32, (n, 3), dtype=np.uint32)
    v[:, 0] = (v[:, 0] & 0xFFFFFF) < (1 << 23)
    v[:, 1:] %= 9
    return v.astype(np.int32)


def check_rng():
    for seed in (1, 2, 3):
        gen = torch.Generator().manual_seed(seed)
        b = torch.empty((), dtype=torch.int64).random_(generator=gen).item()
        for j in range(4):
            g = torch.Generator().manual_seed(b + j)
            arr = worker_draws(b + j, 1400)
            obs = np.array(
                [
                    (
                        int(torch.rand(1, generator=g).item() < 0.5),
                        torch.randint(0, 9, (1,), generator=g).item(),
                        torch.randint(0, 9, (1,), generator=g).item(),
                    )
                    for i in range(len(arr))
                ]
            )
            assert np.array_equal(arr, obs), (b, j, arr[:3], obs[:3])
    print(
        "Verified CPU flips/crop RNG against torch for all three seeds and four workers",
        flush=True,
    )


def epoch_order(g):
    b = torch.empty((), dtype=torch.int64).random_(generator=g).item()
    idx = torch.randperm(50000, generator=g)
    torch.randperm(50000, generator=g)
    v = np.stack([worker_draws(b + j).reshape(98, 128, 3) for j in range(4)], axis=1).reshape(
        -1, 3
    )[:50000]
    return idx.cuda(), torch.from_numpy(v).cuda()


class Inputs:
    def __init__(self):
        mean = torch.from_numpy(np.load(DATA / "cifar10_train_mean.npy")).cuda()

        def get(train):
            ds = CIFAR10(DATA, train=train)
            X = (
                (torch.as_tensor(ds.data, device="cuda").float() - mean)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            return X, torch.tensor(ds.targets, dtype=torch.long, device="cuda")

        self.train = get(True)
        self.test = get(False)
        self.padded = F.pad(self.train[0], (4, 4, 4, 4)).view(50000, 3, 1600)
        self.x = torch.arange(32, device="cuda").view(1, 1, 32)
        self.y = torch.arange(32, device="cuda").view(1, 32, 1)
        torch.cuda.synchronize()

    def batch(self, idx, draw):
        f, top, left = draw.unbind(1)
        i = top[:, None, None] + self.y
        j = left[:, None, None] + self.x
        pos = (i * 40 + torch.where(f[:, None, None].bool(), 39 - j, j)).view(-1, 1, 1024)
        out = self.padded.index_select(0, idx).gather(2, pos.expand(-1, 3, -1)).view(-1, 3, 32, 32)
        return out, self.train[1].index_select(0, idx)


class Runner:
    def __init__(self, s, m, ds):
        self.s = s
        self.m = m
        self.ds = ds
        self.g = torch.Generator().manual_seed(s)
        self.net = create_model(m, seed=s).cuda()
        self.opt = torch.optim.SGD(self.net.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        self.history = []
        self.step = 0
        self.cache = {}
        self.loss = torch.zeros((), device="cuda")
        self.wrong = torch.zeros((), device="cuda")
        self.stream = torch.cuda.Stream()

    def compute(self, x, y, train):
        if train:
            self.opt.zero_grad(set_to_none=True)
            pred = self.net(x)
            loss = F.cross_entropy(pred, y)
            loss.backward()
            self.opt.step()
            self.loss.add_(loss.detach() * y.numel())
        else:
            with torch.inference_mode():
                pred = self.net(x)
                self.loss.add_(F.cross_entropy(pred, y, reduction="sum"))
        self.wrong.add_((pred.detach().argmax(1) != y).sum())

    def forward(self, x, y, train):
        code = (train, len(y))
        if (train and len(y) != 128) or (not train and len(y) not in (128, 256)):
            self.compute(x, y, train)
            return
        if code not in self.cache:
            self.cache[code] = [0, None, None, None]
        slot = self.cache[code]
        if slot[0] < 3:
            self.compute(x, y, train)
            slot[0] += 1
            return
        if slot[1] is None:
            slot[1] = torch.cuda.CUDAGraph()
            slot[2] = torch.empty_like(x)
            slot[3] = torch.empty_like(y)
            with torch.cuda.graph(slot[1], stream=self.stream):
                self.compute(slot[2], slot[3], train)
        slot[2].copy_(x)
        slot[3].copy_(y)
        slot[1].replay()

    def begin(self):
        self.start = time.perf_counter()
        self.net.train()
        self.loss.zero_()
        self.wrong.zero_()
        self.idx, self.draw = epoch_order(self.g)
        self.n = 0

    def update(self, j):
        if self.step in (32000, 48000):
            self.cache.pop((True, 128), None)
        lr = 0.1 * (0.1 ** sum(self.step >= k for k in (32000, 48000)))
        self.opt.param_groups[0]["lr"] = lr
        self.lr = lr
        x, y = self.ds.batch(self.idx[j : j + 128], self.draw[j : j + 128])
        self.forward(x, y, True)
        self.n += len(y)
        self.step += 1

    def end_train(self):
        self.online = (self.wrong.clone(), self.loss.clone())
        self.net.eval()

    def begin_eval(self):
        self.loss.zero_()
        self.wrong.zero_()

    def eval_batch(self, j, batch, d):
        self.forward(d[0][j : j + batch], d[1][j : j + batch], False)

    def end_eval(self, kind):
        setattr(self, kind, (self.wrong.clone(), self.loss.clone()))

    def finish(self):
        row = dict(epoch=len(self.history) + 1, step=self.step, lr=self.lr)
        for pre, (w, l), n in [
            ("online_train", self.online, self.n),
            ("train", self.clean, 50000),
            ("test", self.test, 10000),
        ]:
            row[pre + "_error"] = w.item() * 100 / n
            row[pre + "_loss"] = l.item() / n
        row["seconds"] = time.perf_counter() - self.start
        assert all(math.isfinite(v) for v in row.values())
        self.history.append(row)
        return row


def epoch(rs, ds):
    for r in rs:
        with torch.cuda.stream(r.stream):
            r.begin()
    n = min(391, 64000 - rs[0].step)
    for k in range(n):
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.update(k * 128)
        if k % 48 == 47:
            for r in rs:
                r.stream.synchronize()
    for r in rs:
        with torch.cuda.stream(r.stream):
            r.end_train()
    for kind, d, bs in [("clean", ds.train, 256), ("test", ds.test, 128)]:
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.begin_eval()
        for j in range(0, len(d[1]), bs):
            for r in rs:
                with torch.cuda.stream(r.stream):
                    r.eval_batch(j, bs, d)
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.end_eval(kind)
    torch.cuda.synchronize()
    return [r.finish() for r in rs]


def metric_diffs(a, b):
    keys = [
        "step",
        "epoch",
        "lr",
        "train_error",
        "test_error",
        "train_loss",
        "test_loss",
        "online_train_error",
        "online_train_loss",
    ]
    return {k: [a[k], b[k]] for k in keys if a[k] != b[k]}


def status(**kw):
    kw["pid"] = os.getpid()
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write(logroot / "run_status.json", kw)
    print(json.dumps(kw), flush=True)


def paths(r):
    out = outroot / f"seed{r.s}" / r.m
    cp = cproot / f"seed{r.s}" / r.m / "last.pt"
    return out, cp


def prepare(r):
    out, cp = paths(r)
    out.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    orig = load(f"results/seed1/{r.m}/config.json")
    cfg = {
        k: v
        for k, v in orig.items()
        if k not in ["seed", "trainer_sha256", "workers", "commit", "pillow"]
    }
    cfg.update(
        data_dir=str(DATA.resolve()),
        seed=r.s,
        workers=0,
        worker_rng_streams=4,
        trainer_sha256=sha(__file__),
        reference_trainer_sha256=orig["trainer_sha256"],
        python=sys.version.split()[0],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        execution="GPU-resident inputs, four replicated CPU worker random sequences, paired CUDA streams and graph replay. Use the adjacent training source and its SHA-256 with this base commit. Durations and memory include both seeds.",
    )
    if cp.exists():
        prev = torch.load(cp, weights_only=True, map_location="cpu")
        assert prev["config"] == cfg, (cp, "config mismatch")
        r.net.load_state_dict(prev["model"])
        r.opt.load_state_dict(prev["optimizer"])
        r.g.set_state(prev["loader_rng"])
        r.history = prev["history"]
        r.step = prev["step"]
        assert r.step == r.history[-1]["step"]
        write(out / "history.json", r.history)
    else:
        assert not (out / "history.json").exists()
    r.config = cfg
    write(out / "config.json", cfg)


def save(r):
    out, cp = paths(r)
    state = dict(
        config=r.config,
        step=r.step,
        model=r.net.state_dict(),
        optimizer=r.opt.state_dict(),
        loader_rng=r.g.get_state(),
        history=r.history,
    )
    tmp = cp.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(cp)
    write(out / "history.json", r.history)
    if r.step == 64000:
        assert len(r.history) == 164
        write(out / "complete.json", dict(step=r.step, final=r.history[-1]))


def stats():
    finals = {}
    for s in [1, 2, 3]:
        root = Path("results/seed1") if s == 1 else outroot / f"seed{s}"
        finals[s] = {}
        for name in MODELS:
            p = root / name
            h = load(p / "history.json")
            c = load(p / "config.json")
            assert c["seed"] == s and c["model"] == name
            assert len(h) == 164 and [r["step"] for r in h] == [
                min(391 * i, 64000) for i in range(1, 165)
            ]
            assert load(p / "complete.json")["final"] == h[-1]
            finals[s][name] = h[-1]
    output = []
    for a, b in [(m, None) for m in MODELS] + [
        ("plain56", "plain20"),
        ("resnet56", "resnet20"),
        ("resnet20", "plain20"),
        ("resnet56", "plain56"),
    ]:
        for k in ["train_error", "test_error"]:
            vals = [round(entry[a][k] - (entry[b][k] if b else 0), 5) for entry in finals.values()]
            output.append(
                [
                    a + " minus " + b if b else a,
                    k,
                    *vals,
                    statistics.mean(vals),
                    statistics.stdev(vals),
                ]
            )
    with (outroot / "mean_and_sd.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["model_or_difference", "metric", "seed1", "seed2", "seed3", "mean", "sample_sd"]
        )
        w.writerows(output)
    write(outroot / "finals.json", finals)


def pair(name, ds):
    rs = [Runner(seed, name, ds) for seed in [2, 3]]
    for r in rs:
        prepare(r)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # The old serial checkpoints are never overwritten. Compare replay against the saved original trajectory.
    p = ROOT / "checkpoints" / "serial-prefix" / "plain20" / "history.json"
    reference = load(p) if name == "plain20" and p.exists() else []
    while min(r.step for r in rs) < 64000:
        step = min(r.step for r in rs)
        active = [r for r in rs if r.step == step]
        rows = epoch(active, ds)
        for r, row in zip(active, rows):
            row["shared_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            if r.s == 2 and row["epoch"] <= len(reference):
                bad = metric_diffs(row, reference[row["epoch"] - 1])
                if bad:
                    raise ValueError(("Reference mismatch", bad))
            save(r)
        status(
            status="running",
            model=name,
            epoch=rows[0]["epoch"],
            step=rows[0]["step"],
            elapsed=round(rows[0]["seconds"], 3),
            active=[r.s for r in active],
            test=[a["test_error"] for a in rows],
            verified_seed2_epochs=min(len(reference), rows[0]["epoch"]),
        )
    for r in rs:
        save(r)
        r.cache.clear()


def main():
    setup()
    check_rng()
    outroot.mkdir(parents=True, exist_ok=True)
    cproot.mkdir(parents=True, exist_ok=True)
    ds = Inputs()
    for name in MODELS:
        pair(name, ds)
        torch.cuda.empty_cache()
    stats()
    status(status="complete", models=MODELS, seeds=[1, 2, 3], steps=64000)


if __name__ == "__main__":
    import msvcrt

    outroot = ROOT / "checkpoints" / "paired5080-repeat"
    cproot = outroot / "weights"
    logroot = cproot
    logroot.mkdir(parents=True, exist_ok=True)
    with (logroot / "queue.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            status(status="initializing")
            main()
        except BaseException as exc:
            status(status="error", error=repr(exc))
            raise
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
