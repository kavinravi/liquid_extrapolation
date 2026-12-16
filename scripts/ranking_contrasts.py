"""Score the one-of-ten decision only after the prefix-only forecasts are sealed."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import re

import numpy as np

from harness.plan import digest
from harness.storage import require
from ranking import CLOCKS, NAMES, PREFIX, STUDIES, TEST
from scripts.compare import holm, write_csv
from scripts.learning_data import ARCHIVE, DATASETS, close, read
from scripts.learning_contrasts import comparison
from scripts.ranking_controls import CONTROL, SHAPE
from scripts.ranking_export import METHODS, SIZES, compact
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash

PANELS = ("pool", "pair", "close", "other")
GROUPS = PANELS + ("pool_flip", "pair_flip")
METRICS = ("error", "loss", "change")
ARMS = tuple(("" if c == "real" else "short_") + m for m, c in product(METHODS, CLOCKS))
SEEDS = tuple(s for v in STUDIES.values() for s in v)
PRIVATE = OUT / "private/ranking"
SCORES = OUT / "ranking_scores.csv"
CONTROLS_SHA = "08568d193f7353fab2291ee4261de2b7ea5ee06b5c5fb8b3c95ff0b0086ed01f"


def measures(target, held, chosen):
    """Integrate every forecast tie uniformly. A true tie for best has zero risk."""
    require(
        chosen.dtype == np.bool_ and target.shape == chosen.shape == held.shape,
        "Unaligned decisions",
    )
    counts = chosen.sum(-1)
    require(np.min(counts) > 0, "No candidate selected")
    regret = target.max(-1, keepdims=True) - target
    before = held == held.max(-1, keepdims=True)
    flip = ~np.any(before & (regret == 0), axis=-1)
    return flip, dict(
        error=((regret > 0) & chosen).sum(-1) / counts,
        loss=(regret * chosen).sum(-1) / counts,
        change=(~before & chosen).sum(-1) / counts,
    )


def totals(goal, prefix, chosen):
    result = {}
    for mask, size, base in zip(chosen, SIZES, ("pool", "pair"), strict=True):
        shape = (len(goal), -1, size)
        y = goal.reshape(shape)
        incumbent = prefix[..., 1].reshape(shape)
        flip, risk = measures(y, incumbent, mask.reshape(shape))
        groups = {base: np.ones_like(flip), base + "_flip": flip}
        if size == 2:
            h = prefix.reshape(*shape, 2)
            group = close(h[:, :, 0] - h[:, :, 1])
            groups.update(close=group, other=~group)
        for g, use in groups.items():
            result[g + "_n"] = use.sum(1)
            for m, a in risk.items():
                result[g + "_" + m] = (a * use).sum(1)
    return result


def check(study):
    report = OUT / study / "report"
    stat = index(report)
    require(
        stat["complete"]
        == stat["planned"]
        == stat["attempts"]
        == stat["replayed"]
        == 640
        and stat["max_abs"] == 0,
        "Incomplete replay",
    )
    meta = json.loads((OUT / study / "plan.json").read_text())
    require(
        meta.pop("identity") == digest(meta) == stat["id"]
        and tuple(meta["config"]["models"]) == METHODS
        and tuple(meta["config"]["seeds"]) == tuple(STUDIES[study])
        and tuple(meta["config"]["tasks"]) == NAMES,
        "Unexpected training study",
    )
    entries = {}
    with (report / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            key = f"{r['task']}/{r['seed']}/{r['model']}"
            require(
                key not in entries
                and r["study_id"] == stat["id"]
                and r["status"] == "ok"
                and r["attempt"] == "1"
                and r["id_ok"] in ("True", "False"),
                "Unexpected attempt",
            )
            entries[key] = (r["trial"], int(r["id_ok"] == "True"))
    require(
        set(entries)
        == {f"{t}/{s}/{m}" for t, s, m in product(NAMES, STUDIES[study], METHODS)},
        "Missing fits",
    )
    return stat["id"], entries


def eligible(checks):
    return {
        (s, m): min(entries[f"{t}/{s}/{m.removeprefix('short_')}"][1] for t in NAMES)
        for name, (_, entries) in checks.items()
        for s, m in product(STUDIES[name], ARMS)
    }


def forecasts(names, target, checks):
    f = PRIVATE / "controls.npz"
    require(file_hash(f.with_suffix(".json")) == CONTROLS_SHA, "Unknown controls")
    receipt = json.loads(f.with_suffix(".json").read_text())
    require(
        receipt["prefix"] == PREFIX
        and receipt["source"] == file_hash(ROOT / "scripts/ranking_controls.py")
        and receipt["forecasts"] == file_hash(f),
        "Changed forecasts",
    )
    with np.load(f, allow_pickle=False) as controls:
        require(tuple(controls) == CONTROL, "Missing controls")
        for m, x in controls.items():
            require(x.shape == SHAPE, "Wrong controls")
            z = compact(x, target)
            yield m, 0, z["winner"], z["mse"]
    for study, seeds in STUDIES.items():
        q = PRIVATE / (study + ".npz")
        d = json.loads(q.with_suffix(".json").read_text())
        uid, entries = checks[study]
        require(
            d["identity"] == uid
            and d["file"] == file_hash(q)
            and d["prefix"] == PREFIX
            and d["names"] == names
            and d["archive"] == ARCHIVE
            and d["targets"] == sha256(target.tobytes()).hexdigest()
            and d["source"] == file_hash(ROOT / "scripts/ranking_export.py")
            and d["trials"].keys() == entries.keys(),
            "Changed outcomes or receipt",
        )
        for k, (trial, h) in d["trials"].items():
            require(
                trial == entries[k][0] and re.fullmatch("[0-9a-f]{64}", h),
                "Wrong predictions",
            )
        with np.load(q, allow_pickle=False) as data:
            w, mse = data["winner"], data["mse"]
            require(
                w.shape == (2, 16, 20, 2, DATASETS, 125)
                and w.dtype == np.uint8
                and mse.shape == w.shape[1:-1],
                "Wrong forecast shape",
            )
            for i, s in enumerate(seeds):
                for j, m in enumerate(ARMS):
                    a, c = divmod(j, 2)
                    yield m, s, w[:, i, a, c], mse[i, a, c]


def score(checks):
    names, a = read(Path(os.environ["LCBENCH_FILE"]), (10, 20, 50))
    prefix = a[:, TEST, :2]
    target = a[:, TEST, 2]
    for m, s, w, mse in forecasts(names, target, checks):
        choices = np.unpackbits(w, axis=-1).astype(bool)
        terms = totals(target, prefix, choices)
        for i, t in enumerate(names):
            yield dict(
                model=m,
                seed=s,
                dataset=t,
                mse=mse[i],
                **{k: v[i] for k, v in terms.items()},
            )


def unpack(rows, ok):
    panel = {}
    counts = {}
    names = set()
    for r in rows:
        key = m, s, t = r["model"], int(r["seed"]), r["dataset"]
        require(
            key not in panel and ((s == 0 and m in CONTROL) or (s, m) in ok),
            "Unknown or repeated result",
        )
        names.add(t)
        d = {"mse": float(r["mse"])}
        require(0 <= d["mse"] < np.inf, "Invalid MSE")
        for g in GROUPS:
            n = int(r[g + "_n"])
            require(counts.setdefault((g, t), n) == n and 0 <= n <= 500, "Wrong counts")
            for metric in METRICS:
                k = g + "_" + metric
                v = float(r[k])
                require(
                    0 <= v <= n * (100 if metric == "loss" else 1), "Invalid metric"
                )
                d[k] = v
        require(
            counts["pool", t] == 100
            and counts["pair", t] == 500 == counts["close", t] + counts["other", t]
            and counts["pool_flip", t] <= 100,
            "Wrong groups",
        )
        for k in METRICS:
            np.testing.assert_allclose(
                d["pair_" + k], d["close_" + k] + d["other_" + k], atol=1e-9, rtol=0
            )
        panel[key] = d
    require(
        len(names) == DATASETS and len(panel) == DATASETS * (len(ok) + len(CONTROL)),
        "Incomplete results",
    )
    return panel, counts, sorted(names)


def verdict(r):
    if r["datasets"] < 30 or r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    margin = 0.05 if r["metric"] == "loss" else 0.02
    if r["panel"] != "interaction":
        margin = max(margin, 0.05 * max(r["target"], r["reference"]))
    if abs(r["benefit"]) < margin:
        return 0
    if r["benefit"] > 0:
        return int(
            r["wins"] > 16
            and min(r["loo_min"], r["low"]) > 0
            and 3 * r["better"] >= 2 * r["datasets"]
        )
    return -int(
        r["wins"] + r["ties"] < 16
        and max(r["loo_max"], r["high"]) < 0
        and 3 * r["worse"] >= 2 * r["datasets"]
    )


def summarize(panel, counts, names, ok):
    means, per_task, tests = [], [], []
    models = (*CONTROL, *ARMS)
    present = {g: np.array([counts[g, t] for t in names]) for g in GROUPS}
    values = {}
    for m in models:
        seeds = (0,) if m in CONTROL else SEEDS
        fits = (
            np.ones(len(SEEDS), bool)
            if m in CONTROL
            else np.array([ok[s, m] for s in SEEDS], bool)
        )
        raw = [[panel[m, s, t] for t in names] for s in seeds]
        mse = np.array([[r["mse"] for r in row] for row in raw])
        for g in GROUPS:
            n = present[g]
            valid = n > 0
            stats = {}
            for k in METRICS:
                arr = np.array([[r[g + "_" + k] for r in row] for row in raw])
                stats[k] = arr / np.maximum(n, 1)
            values[m, g] = stats | dict(passed=fits)
            means.append(
                dict(
                    panel=g,
                    model=m,
                    passed=int(fits.sum()),
                    datasets=int(valid.sum()),
                    cases=n.sum(),
                    rmse=np.sqrt(mse.mean(axis=1)).mean(),
                    **{
                        k: x[:, valid].mean() if valid.any() else ""
                        for k, x in stats.items()
                    },
                )
            )
            for j, t in enumerate(names):
                per_task.append(
                    dict(
                        panel=g,
                        model=m,
                        dataset=t,
                        cases=n[j],
                        rmse=np.sqrt(mse[:, j]).mean(),
                        **{
                            k: x[:, j].mean() if valid[j] else ""
                            for k, x in stats.items()
                        },
                    )
                )
    for g in PANELS:
        valid = present[g] > 0
        for a, b in combinations(models, 2):
            if b in CONTROL:
                continue
            x, y = values[a, g], values[b, g]
            for k in ("error", "loss"):
                tests.append(
                    comparison(
                        g,
                        a,
                        b,
                        k,
                        x[k][:, valid],
                        y[k][:, valid],
                        x["passed"] & y["passed"],
                    )
                )
    valid = (present["close"] > 0) & (present["other"] > 0)
    for m, k in product(ARMS, ("error", "loss")):
        gap = [
            (values[m, g][k] - values["hold", g][k])[:, valid]
            for g in ("close", "other")
        ]
        tests.append(
            comparison("interaction", m, "hold", k, *gap, values[m, "close"]["passed"])
        )
    require(len(tests) == 9520, "Wrong test grid")
    holm(tests)
    for r in tests:
        r["direction"] = verdict(r)
    return means, per_task, tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arg = p.add_mutually_exclusive_group()
    arg.add_argument("--record", action="store_true")
    arg.add_argument("--compact", action="store_true")
    args = p.parse_args()
    checks = {n: check(n) for n in STUDIES}
    ok = eligible(checks)
    if args.record:
        require(not SCORES.exists(), "Refusing to replace scores")
        rows = list(score(checks))
        unpack(rows, ok)
        write_csv(SCORES, rows)
        print("Recorded", len(rows), file_hash(SCORES))
        return
    with SCORES.open() as f:
        rows = list(csv.DictReader(f))
    if args.compact:
        reference = json.loads((OUT / "ranking_references.json").read_text())
        require(
            reference["public"]["results/sweeps/ranking_scores.csv"]
            == file_hash(SCORES),
            "Score mismatch",
        )
    else:
        for r, a in zip(rows, score(checks), strict=True):
            require(r == {k: str(v) for k, v in a.items()}, "Changed outcome")
    means, per_task, tests = summarize(*unpack(rows, ok), ok)
    for k, records in zip(
        ("means", "tasks", "contrasts"), (means, per_task, tests), strict=True
    ):
        write_csv(OUT / ("ranking_" + k + ".csv"), records)
    print(len(tests), "tests", sum(abs(r["direction"]) for r in tests), "decisions")


if __name__ == "__main__":
    main()
