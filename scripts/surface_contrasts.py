"""A single family of sign tests across independent draws of smooth sensor and dynamics."""

import json

import numpy as np
from scipy.stats import binomtest, t

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.evidence_contrasts import pair, verified
from scripts.exposure_contrasts import rows
from scripts.signed_reference import METHODS
from scripts.sweep_summary import OUT
from study.run import file_hash

NAME = "surface_replication"
FOLLOWUP = "surface_midpoint"
TASK = "surfaces_random"
SEEDS = tuple(range(36001, 36097))


def contrasts(models):
    panel = {
        "pivot": (
            "scalar",
            "high",
            "fixed",
            "pivot_linear",
            "pivot_learn",
            "thirds",
            "rms",
            "mlp_pivot",
            "late_feedback",
        ),
        "fast_pivot": ("pivot", "scalar", "fast_rms", "fixed"),
        "rms": ("scalar", "high", "thirds", "rms_linear", "rms_learn", "fixed"),
        "fast_rms": ("rms", "scalar"),
        "mlp_pivot": ("mlp", "mlp_rms", "mlp_linear", "mlp_fixed"),
        "mlp_rms": ("mlp",),
        "late_feedback": ("late_liquid", "late_gru", "feedback"),
        "late_liquid": ("late_gru",),
        "feedback": ("liquid", "gru", "swiglu"),
        "liquid": ("gru", "swiglu"),
        "joint": (*models, "half", "weighted"),
        "weighted": ("plugin", "corrected", "local_half"),
    }
    return [(model, control) for model, controls in panel.items() for control in controls]


def statistics(diff, qualified):
    x = np.asarray(diff, dtype=float)
    require(x.shape == (len(SEEDS),) and np.isfinite(x).all(), "Incomplete or nonfinite comparison")
    n = len(x)
    wins = int((x > 0).sum())
    ties = int((x == 0).sum())
    pv = binomtest(wins, n - ties).pvalue if ties < n else 1.0
    h = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(
        n=n,
        qualified=qualified,
        wins=wins,
        ties=ties,
        benefit=x.mean(),
        low=x.mean() - h,
        high=x.mean() + h,
        raw_p=pv,
        p=pv if qualified == n else 1.0,
    )


def positive(r):
    return (
        r["wins"] > r["n"] / 2
        and r["qualified"] == r["n"]
        and r["low"] > 0
        and r["p_holm"] < 0.05
        and r["benefit"] >= 0.01
    )


def compute(models, data):
    panel = contrasts(models)
    require(len(panel) == len(set(panel)) == 64, "Wrong comparison roster")
    require(
        set(data) == {(TASK, m, s) for m in (*models, *METHODS) for s in SEEDS},
        "Unexpected observation set",
    )
    return paired(panel, data)


def paired(panel, data):
    tests, gains, pairs = [], [], []
    for a, b in panel:
        tags = dict(model=a, control=b)
        block = []
        for s in SEEDS:
            left, right = data[TASK, a, s], data[TASK, b, s]
            require(
                all(left[k] == right[k] for k in ("shape", "truth_power", "truth_rate")),
                "Different systems",
            )
            r = pair(left, right)
            block.append(tags | dict(seed=s, gain=r["benefit"] - r["id"]) | r)
        pairs.extend(block)
        count = sum(r["candidate_id"] and r["control_id"] and r["first"] for r in block)
        means = {
            k: np.mean([r[k] for r in block])
            for k in (
                "candidate",
                "baseline",
                "zero",
                "mild",
                "id",
                "long",
                "coarse",
                "uneven",
                "weak_sign_mse",
            )
        }
        tests.append(tags | means | statistics([r["benefit"] for r in block], count))
        gains.append(statistics([r["gain"] for r in block], count))
    holm(tests + gains)
    for row, gain in zip(tests, gains, strict=True):
        row["passes"] = bool(
            positive(row) and row["benefit"] >= 0.1 * row["baseline"] and row["mild"] >= 0
        )
        row["larger"] = bool(row["passes"] and positive(gain))
        row.update({"gain_" + k: v for k, v in gain.items()})
    return tests, pairs


def run():
    cfg, data = verified(NAME, 2304)
    require(tuple(cfg["seeds"]) == SEEDS and cfg["tasks"] == [TASK], "Different sample")
    folder = OUT / (NAME + "_scores")
    p = folder / "reference.csv"
    require(
        file_hash(p) == json.loads((folder / "manifest.json").read_text())["files"][p.name],
        "Changed controls",
    )
    for k, r in rows(p):
        require(k not in data, "Duplicate fitted model")
        data[k] = r
    tests, pairs = compute(cfg["models"], data)
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", pairs)
    print(len(tests), len(pairs), sum(r["passes"] for r in tests), sum(r["larger"] for r in tests))
    corrected, extra = verified(FOLLOWUP, 288)
    require(tuple(corrected["seeds"]) == SEEDS and corrected["tasks"] == [TASK], "Different retest")
    for k, r in extra.items():
        if k[1] == "pivot":
            require(all(r[f] == data[k][f] for f in r if f != "trial"), "Changed midpoint repeat")
        else:
            require(k not in data, "Unexpected duplicate control")
            data[k] = r
    panel = [
        (a, b)
        for mid, lower in (("mid_linear", "pivot_linear"), ("mid_learn", "pivot_learn"))
        for a, b in (("pivot", mid), (mid, lower), ("joint", mid))
    ]
    tests, pairs = paired(panel, data)
    write_csv(OUT / FOLLOWUP / "contrasts.csv", tests)
    write_csv(OUT / FOLLOWUP / "contrast_seeds.csv", pairs)
    print(len(tests), len(pairs), sum(r["passes"] for r in tests), sum(r["larger"] for r in tests))


if __name__ == "__main__":
    run()
