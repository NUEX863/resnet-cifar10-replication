"""Time-slice each pair of updates, yielding GPU time to foreground tasks. No changes to model math."""

import ctypes, msvcrt, os, time, subprocess
from pathlib import Path
from scripts import train_paired_5080 as t

torch = t.torch
t.outroot = t.ROOT / "checkpoints" / "paired5080-repeat"
t.cproot = t.outroot / "weights"
t.logroot = t.cproot


def target():
    try:
        desired = min(0.8, max(0.1, float((t.cproot / "duty.txt").read_text().strip())))
    except Exception:
        desired = 0.44
    try:
        temp = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=4,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ).splitlines()[0]
        )
        if temp >= 80:
            desired = min(0.20, desired)
        elif temp >= 76:
            desired = min(0.30, desired)
        elif temp >= 73:
            desired = min(0.37, desired)
    except Exception:
        temp = None
    return desired, temp


def paced_epoch(rs, ds):
    duty, temp = target()

    def pause(start):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        time.sleep(min(0.3, elapsed * (1 / duty - 1)))

    for r in rs:
        with torch.cuda.stream(r.stream):
            r.begin()
    n = min(391, 64000 - rs[0].step)
    for k in range(n):
        start = time.perf_counter()
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.update(k * 128)
        pause(start)
    for r in rs:
        with torch.cuda.stream(r.stream):
            r.end_train()
    for kind, d, bs in [("clean", ds.train, 256), ("test", ds.test, 128)]:
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.begin_eval()
        for j in range(0, len(d[1]), bs):
            start = time.perf_counter()
            for r in rs:
                with torch.cuda.stream(r.stream):
                    r.eval_batch(j, bs, d)
            pause(start)
        for r in rs:
            with torch.cuda.stream(r.stream):
                r.end_eval(kind)
    torch.cuda.synchronize()
    rows = [r.finish() for r in rs]
    for row in rows:
        row.update(target_duty=duty, initial_temp_c=temp)
    return rows


t.epoch = paced_epoch


def start():
    t.setup()
    t.check_rng()
    ds = t.Inputs()
    for name in t.MODELS:
        if all((t.outroot / f"seed{s}" / name / "complete.json").exists() for s in [2, 3]):
            continue
        t.pair(name, ds)
        torch.cuda.empty_cache()
    t.stats()
    t.status(status="complete", models=t.MODELS, seeds=[1, 2, 3], steps=64000)


if __name__ == "__main__":
    with (t.cproot / "queue.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            t.status(status="resuming", mode="paced")
            start()
        except BaseException as exc:
            t.status(status="error", error=repr(exc))
            raise
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
