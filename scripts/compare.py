"""Build machine-readable paired estimates directly from the verified study ledgers."""

import csv
import itertools
import json
import lzma
from collections import defaultdict

import numpy as np
from scipy.stats import t

from scripts.study_audit import verify_sources
from src.pilot import ROOT
from study.data import PRIMARY
from study.run import groups

OUT = ROOT / "results/study"
D1 = {"register": "gap1", "pendulum": "k1", "switching": "dt1"}
BASELINES = ["swiglu", "gru"]


def load(name, directory=OUT):
    packed = json.loads(lzma.decompress((directory / f"{name}.json.xz").read_bytes()))
    cfg = ROOT / f"configs/{name}.json"
    verify_sources(packed["hashes"], cfg)
    expected = {
        (key, a): c for _, key, c, arms in groups(json.loads(cfg.read_text())) for a in arms
    }
    results = packed["runs"]
    assert len(results) == len(expected)
    for r in results:
        assert r["config"] == expected.pop((r["key"], r["arm"]))
    assert not expected
    return results


def write_csv(path, rows):
    if not rows:
        raise ValueError("No records")
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def effect(x):
    """Two-sided exact paired sign randomization under a symmetric difference null."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if not 2 <= n <= 16 or not np.isfinite(x).all():
        raise ValueError("Expected 2-16 finite seed differences")
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    critical = t.ppf(0.975, n - 1)
    null = np.asarray(list(itertools.product((-1, 1), repeat=n))) @ x
    pv = np.mean(np.abs(null) + 1e-12 >= abs(x.sum()))
    return dict(
        n=n,
        benefit=mean,
        low=mean - critical * se,
        high=mean + critical * se,
        wins=int((x > 0).sum()),
        ties=int((x == 0).sum()),
        p=pv,
    )


def holm(results):
    ordered = sorted(results, key=lambda r: r["p"])
    running = 0
    for i, r in enumerate(ordered):
        running = min(1, max(running, r["p"] * (len(ordered) - i)))
        r["p_holm"] = running


def stats(rows, fields):
    by = defaultdict(list)
    for r in rows:
        by[(r["variant"], r["task"], r["arm"])].append(r)
    out = []
    for (variant, task, arm), group in sorted(by.items()):
        st = dict(
            variant=variant,
            task=task,
            arm=arm,
            n=len(group),
            id_fail=sum(not r["ok"] for r in group),
        )
        for key in fields:
            if key not in group[0] or group[0][key] is None:
                continue
            x = np.array([r[key] for r in group])
            st[key] = x.mean()
            if key in ("id", "d1", "d2"):
                st[key + "_sd"] = x.std(ddof=1)
        out.append(st)
    return out


def row(r):
    cfg = r["config"]
    task = cfg["task"]
    m = r["metrics"]
    if task == "register":
        ok = m["id"]["final"] >= 0.95
        name = "final"
    else:
        ref = r["references"]["persistence"]
        ok = (
            m["id"]["one"] < 0.8 * ref["one_step_rmse"]
            and m["id"]["rollout"] < 0.8 * ref["rollout_rmse"]
        )
        name = "rollout"
    base = dict(
        variant=cfg["variant"],
        task=task,
        arm=r["arm"],
        seed=cfg["seed"],
        ok=ok,
        id=m["id"][name],
        d1=m[D1[task]][name],
        d2=m[PRIMARY[task]][name],
        id_ce=r["id_ce"],
        lr=cfg["learning_rate"],
        steps=cfg["steps"],
        width=cfg["width"],
        params=r["params"],
        tokens=r["tokens"],
        train_s=r["train_s"],
        ms=r["ms"],
        tok_s=r["tok_s"],
        peak_mib=r["peak_bytes"] / 2**20,
        clips=r["clips"],
        last_loss=r["last_loss"],
        shard=r["shard"],
    )
    return base | {f"{s}_{k}": v for s, scores in m.items() for k, v in scores.items()}


def pair(rows, task, a, b):
    def group(arm):
        return {r["seed"]: r for r in rows if r["arm"] == arm and r["task"] == task}

    x, y = group(a), group(b)
    assert x.keys() == y.keys()
    seeds = sorted(x)
    vals = {
        k: (np.array([x[i][k] for i in seeds]), np.array([y[i][k] for i in seeds]))
        for k in ("id", "d1", "d2")
    }
    ok = all(x[i]["ok"] and y[i]["ok"] for i in seeds)
    u, v = vals["d2"]
    higher = task == "register"
    diff = u - v if higher else v - u
    same_d1 = (
        vals["d1"][0].mean() >= vals["d1"][1].mean()
        if higher
        else vals["d1"][0].mean() <= vals["d1"][1].mean()
    )
    matched_id = (
        vals["id"][0].mean() >= vals["id"][1].mean() - 0.01
        if higher
        else vals["id"][0].mean() <= 1.1 * vals["id"][1].mean()
    )
    signal = diff.mean() >= 0.02 if higher else u.mean() <= 0.9 * v.mean()
    r = effect(diff)
    return dict(
        task=task,
        arm=a,
        control=b,
        arm_mean=u.mean(),
        control_mean=v.mean(),
        rel_gain=None if higher else 1 - u.mean() / v.mean(),
        all_id=ok,
        id_guard=matched_id,
        d1_guard=same_d1,
        d2_pass=signal,
        screen=ok and same_d1 and matched_id and signal,
        **r,
    )


def crossfit(rows):
    """Cross-fit the learning rate using ID only. Keep held seed scores out of rate choice."""
    groups_by_arm = defaultdict(dict)
    for r in rows:
        if r["variant"] in ("base", "lr1", "lr6"):
            groups_by_arm[(r["task"], r["arm"])][(r["variant"], r["seed"])] = r
    result = []
    for (task, arm), group in sorted(groups_by_arm.items()):
        seeds = {s for _, s in group}
        for seed in sorted(seeds):

            def key(v):
                dev = [group[v, s] for s in sorted(seeds) if s != seed]
                loss = np.mean([r["id"] for r in dev]) * (-1 if task == "register" else 1)
                ce = np.mean([r["id_ce"] or 0 for r in dev])
                return loss, ce, abs(dev[0]["lr"] - 0.003)

            winner = min(("base", "lr1", "lr6"), key=key)
            result.append(group[winner, seed] | {"variant": "crossfit", "chosen": winner})
    return result


def make():
    records = load("replication")
    base = [row(r) for r in records]
    extra = [
        "iid64_final",
        "len24_g8_final",
        "len64_g8_final",
        "len64_g24_final",
        "len64_g40_final",
        "paired_both",
        "paired_flip",
        "dwell2_rollout",
        "long_rollout",
        "dt2_one",
        "k2_one",
    ]
    fields = ["id", "d1", "d2", "params", "train_s", "ms", "tok_s", "peak_mib", "clips", *extra]
    write_csv(OUT / "replication.csv", base)
    write_csv(OUT / "replication_means.csv", stats(base, fields))
    primary = [pair(base, task, "cfc", b) for task in PRIMARY for b in BASELINES]
    holm(primary)
    others = []
    for task in PRIMARY:
        models = sorted({r["arm"] for r in base if r["task"] == task})
        others.extend(
            pair(base, task, a, b)
            for a in ("cfc", "liquid", "affine")
            for b in models
            if a != b and not (a == "cfc" and b in BASELINES)
        )
    write_csv(OUT / "replication_contrasts.csv", primary + others)
    if (OUT / "sensitivity.json.xz").exists():
        new = load("sensitivity")
        names = {r["arm"] for r in new}
        seeds = {r["config"]["seed"] for r in new}
        cells = [r for r in records if r["arm"] in names and r["config"]["seed"] in seeds]
        matching = {(r["config"]["task"], r["config"]["seed"]): r for r in cells}
        for r in new:
            ref = matching[(r["config"]["task"], r["config"]["seed"])]
            for k in r["data"]:
                if k != "train" or r["config"]["steps"] == ref["config"]["steps"]:
                    assert ref["data"][k] == r["data"][k]
        rows = [row(r) for r in (cells + new)]
        rows += crossfit(rows)
        write_csv(OUT / "sensitivity.csv", rows)
        write_csv(OUT / "sensitivity_means.csv", stats(rows, fields))
        controls = [r for r in rows if r["variant"] == "base" and r["arm"] == "swiglu"]
        by_variant = []
        for v in sorted({r["variant"] for r in rows}):
            subset = [r for r in rows if r["variant"] == v]
            if v in ("first", "both"):
                subset += controls
            for task in PRIMARY:
                for a, b in (
                    ("cfc", "swiglu"),
                    ("cfc", "gru"),
                    ("cfc", "delta"),
                    ("liquid", "affine"),
                    ("liquid", "swiglu"),
                    ("affine", "swiglu"),
                    ("affine", "gru"),
                ):
                    by_variant.append(dict(variant=v, **pair(subset, task, a, b)))
        write_csv(OUT / "sensitivity_contrasts.csv", by_variant)


if __name__ == "__main__":
    make()
