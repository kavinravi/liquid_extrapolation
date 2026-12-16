"""The matched radius ablation, using the same frozen parameters and paired tests."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from harness.storage import require
from scripts import impact_reduction as base
from scripts import impact_reduction_summary as report
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash

NAME = "impact_radius"
p = base.p
LEVELS = base.i.m.AMPLITUDES


def normalize(w):
    heads, src = p.project(w)
    require(
        torch.equal(src, torch.arange(4) // 2) and torch.equal(heads["circle"], w),
        "Invalid tied table",
    )
    pair = w.view(4, 2, 2, 2, 2)[torch.arange(4), 1 - src, 0, :, src]
    angle = torch.atan2(pair[:, 0], pair[:, 1])
    check = p.table(src, torch.stack((angle.cos(), angle.sin()), -1))
    torch.testing.assert_close(check, heads["unit"], rtol=0, atol=1e-15)
    return heads["unit"]


def load(seed, meta, stem):
    key = "raw/" + stem + ".npz"
    path = LOCAL / base.FULL / str(seed) / key
    require(meta["files"][key] == file_hash(path), "Changed parent artifact")
    return np.load(path)


def measure(replay):
    archive = Archive(NAME, replay)
    rows, sources = (
        [],
        [
            Path(__file__),
            Path(p.__file__),
            Path(base.__file__),
            Path(report.__file__),
            ROOT / f"notes/{NAME}.md",
            OUT / base.FULL / "means.csv",
        ],
    )
    for seed in base.SEEDS:
        path = OUT / base.FULL / str(seed) / "manifest.json"
        sources.append(path)
        meta = json.loads(path.read_text())
        bank = {}
        for a in LEVELS:
            with load(seed, meta, a) as payload:
                bank[a] = torch.from_numpy(payload["x"]), torch.from_numpy(payload["y"])
        for a, d in report.PANELS:
            stem = f"{a}_{d}_tied"
            with load(seed, meta, stem) as payload:
                w = torch.from_numpy(payload["w_native"])
            unit = normalize(w)
            goal = p.true_table(base.i.m.phases(seed))
            removed = 1 - p.distance(unit, goal) / p.distance(w, goal)
            arrays = {"unit": unit.numpy()}
            for test, (x, y) in bank.items():
                pred = p.predictor(x, unit)
                gap = np.abs(pred.numpy() - base.wide(x, unit))
                require(gap.max() < 1e-4, "Check sensitivity")
                arrays[test] = pred.numpy()
                arrays[test + "_gap"] = gap
                for row in p.scores(pred, y):
                    rows.append(
                        dict(
                            seed=seed,
                            panel=a,
                            design=d,
                            test=test,
                            **row,
                            zero=float(y[:, row["t"] - 1].square().mean().sqrt()),
                            gap=gap[:, row["t"] - 1].max(),
                            removed=removed,
                        )
                    )
            archive.save(f"{seed}_{stem}", **arrays)
        print(seed, len(rows), flush=True)
    require(len(rows) == 1536, "Missing projections")
    env = (
        environment("cpu") | dict(precision="float64", check_mantissa=np.finfo(np.longdouble).nmant)
        if not replay
        else json.loads((OUT / NAME / "manifest.json").read_text())["environment"]
    )
    archive.finish(dict(scores=rows), sources, environment=env, study=meta["study"])


def summary():
    path = OUT / NAME
    meta = json.loads((path / "manifest.json").read_text())
    data, prior = {}, {}
    for r in report.tables(path, meta, "scores"):
        key = r["panel"], r["design"], r["test"], int(r["t"]), int(r["seed"])
        data[key] = {k: float(r[k]) for k in ("rmse", "response", "zero", "removed", "gap")}
    for s in base.SEEDS:
        root = OUT / base.FULL / str(s)
        parent = root / "manifest.json"
        info = json.loads(parent.read_text())
        require(
            info["study"] == meta["study"]
            and file_hash(parent) == meta["sources"][str(parent.relative_to(ROOT))],
            "Changed comparison",
        )
        for r in report.tables(root, info, "scores"):
            k = r["model"]
            if r["head"] == ("native" if k == "tied" else "unit"):
                prior[r["panel"], r["design"], r["test"], int(r["t"]), s, k] = {
                    f: float(r[f]) for f in ("rmse", "response")
                }
    require(len(data) == 1536 and len(prior) == 9216, "Incomplete panel")
    # Every parent and every original unit forecast already passed both short checks.
    with (OUT / base.FULL / "means.csv").open() as f:
        statuses = [int(r["qualified"]) for r in csv.DictReader(f)]
    require(statuses == [32] * 1584, "Recompute eligibility if parent decisions change")
    means, tests, draws = [], [], []
    for (a, d), b in product(report.PANELS, LEVELS):
        tag = dict(panel=a, design=d, test=b)
        good = {}
        for s in base.SEEDS:
            z = data[a, d, a, 4, s]
            good[s] = z["rmse"] < 0.5 * z["zero"] and z["response"] >= 0.1
        for t in p.TIMES:
            vals = [data[a, d, b, t, s] for s in base.SEEDS]
            means.append(
                tag
                | dict(t=t, qualified=sum(good.values()), gap=max(v["gap"] for v in vals))
                | {k: fmean(v[k] for v in vals) for k in ("rmse", "response", "removed")}
            )
        for k, (m, t) in product(
            p.PARENTS, (("rmse", 4), ("rmse", 16), ("rmse", 32), ("response", 16))
        ):
            key = tag | dict(control=k, metric=m, t=t)
            group = []
            for s in base.SEEDS:
                left, right = data[a, d, b, t, s][m], prior[a, d, b, t, s, k][m]
                group.append(
                    key
                    | dict(
                        seed=s,
                        candidate=left,
                        baseline=right,
                        diff=(left - right if m == "response" else right - left),
                        qualified=good[s] or (t == 4 and a == b),
                    )
                )
            draws.extend(group)
            tests.append(
                key
                | {f: fmean(v[f] for v in group) for f in ("candidate", "baseline")}
                | report.statistics([v["diff"] for v in group], sum(v["qualified"] for v in group))
            )
    require(len(tests) == 288, "Wrong family")
    report.holm(tests)
    for r in tests:
        r["direction"] = report.parent.decision(
            r | dict(metric="response_mixed" if r["metric"] == "response" else "mixed")
        )
    for key, values in (("means", means), ("contrasts", tests), ("contrast_seeds", draws)):
        report.write_csv(path / (key + ".csv"), values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    if args.measure or args.replay:
        measure(args.replay)
    else:
        summary()
