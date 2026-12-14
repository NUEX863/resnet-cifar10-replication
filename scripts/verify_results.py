"""Recompute the report statistics from the 22 included histories with Python 3.10+."""

import json, csv, statistics as st, math
from pathlib import Path

base = Path(__file__).resolve().parents[1]
res = base / "results"
base = res / "paired5080"
if not __debug__:
    raise RuntimeError("Run verification without -O")


def read(f):
    return json.loads(f.read_bytes())


def get(directory, model, seed):
    folder = res / directory / model
    h = read(folder / "history.json")
    c = read(folder / "config.json")
    assert c.get("recipe", c)["seed"] == seed and len(h) == 164
    assert [r.get("step", r.get("updates")) for r in h] == [
        min(i * 391, 64000) for i in range(1, 165)
    ]
    for r in h:
        k = r.get("step", r.get("updates"))
        assert math.isclose(r["lr"], 0.1 if k <= 32000 else 0.01 if k <= 48000 else 0.001)
    if (folder / "complete.json").exists():
        assert read(folder / "complete.json")["final"] == h[-1]
    ret = h[-1]
    if "test_top1_error" in ret:
        assert abs(ret["test_top1_error"] * 100 - ret["test_top1_wrong"]) < 0.0001
        assert abs(ret["test_top5_error"] * 100 - ret["test_top5_wrong"]) < 0.0001
    return h


models = ["plain20", "plain56", "resnet20", "resnet56"]
byseed = {
    i: {m: get("seed1" if i == 1 else f"paired5080/seed{i}", m, i) for m in models}
    for i in [1, 2, 3]
}
other = {m: get("zhou_seed1_20261115", m, 1) for m in models}
audit = read(base / "audit" / "recheck.json")
assert len(audit) == 12
for r in audit:
    assert r["match"] and r["wrong"] == round(
        100 * byseed[r["seed"]][r["model"]][-1]["test_error"]
    )
with (res / "paired5080" / "mean_and_sd.csv").open() as f:
    checks = list(csv.DictReader(f))
assert len(checks) == 16
for row in checks:
    parts = row["model_or_difference"].split(" minus ")
    v = []
    for seed, h in byseed.items():
        a = h[parts[0]][-1][row["metric"]]
        if len(parts) > 1:
            a -= h[parts[1]][-1][row["metric"]]
        assert abs(a - float(row[f"seed{seed}"])) < 1e-9
        v.append(a)
    assert abs(st.mean(v) - float(row["mean"])) < 1e-9
    assert abs(st.stdev(v) - float(row["sample_sd"])) < 1e-9
    print(row["model_or_difference"], row["metric"], f"{st.mean(v):.5f} +/- {st.stdev(v):.5f}")
for i, h in byseed.items():
    gaps = [
        a["test_error"] - b["test_error"] for a, b in zip(h["resnet56"][122:], h["resnet20"][122:])
    ]
    pair = read(base / f"audit/seed{i}_pairs.json")
    assert round(100 * gaps[-1]) == pair["wrong_only_56"] - pair["wrong_only_20"]
    for model in models:
        assert sum(r[model] for r in pair["class_mistakes"]) == round(
            100 * h[model][-1]["test_error"]
        )
    print("Late test-error differences", i, round(min(gaps), 3), round(max(gaps), 3))
for m, paper in [("resnet20", 8.75), ("resnet56", 6.97)]:
    for src, v in [
        ("5080", st.mean(x[m][-1]["test_error"] for x in byseed.values())),
        ("3060", other[m][-1]["test_error"]),
    ]:
        print(
            "Paper comparison",
            m,
            src,
            round(abs(v - paper), 2),
            round(100 * (v - paper) / paper, 2),
        )
for m in "ABC":
    r = get("resnet34_abc_seed1", m, 1)[-1]
    print(m, r["test_top1_error"], r["test_top5_error"])
for m in ["wrn16_2", "wrn16_4", "wrn16_6"]:
    h = get("wrn_resnet_protocol_seed1", m, 1)
    print(
        m,
        h[-1]["test_error"],
        round(sum(r["train_seconds"] + r["evaluation_seconds"] for r in h) / 60, 2),
    )
print("Verified 22 histories, 12 RTX 5080 test counts and 16 statistical rows.")
