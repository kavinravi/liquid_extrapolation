"""Score sealed drive forecasts on new times and compare interpolation orders."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from ced import read, RECORDS, SHA
from scripts.balancing import error
from scripts.compare import effect, holm, write_csv
from scripts.drive_forecast import DEST, EVIDENCE
from src.pilot import ROOT
from study.run import file_hash, write_json


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def targets(values):
    """Index zero here is sample 400, the unscored left boundary."""
    if values.shape != (5, 100) or not np.isfinite(values).all():
        raise ValueError("Unexpected drive record")
    groups = values.reshape(5, 20, 5)
    return dict(interior=groups[:, :, 1:], earlier=groups[:, :, :4], coarse=groups[:, 1:, 0])


def scores(info, pred, truth):
    for rule, v in pred.items():
        if rule == "probes":
            continue
        for shift in ["coarse"] if rule == "coarse" else ["interior", "earlier"]:
            y = truth[shift]
            if v.shape != y.shape:
                raise ValueError("Wrong prediction length")
            for group, take in (
                ("uniform", slice(3, 5)),
                ("binary", slice(0, 3)),
                *zip(RECORDS, range(5), strict=True),
            ):
                err = v[take] - y[take]
                yield dict(
                    **info,
                    rule=rule,
                    group=group,
                    shift=shift,
                    n=err.size,
                    rmse=error(err),
                    zero=error(y[take]),
                )


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["model"], r["rule"], r["group"], r["shift"]].append(r)
    for (model, rule, group, shift), g in by.items():
        values = [r["rmse"] for r in g if r["rmse"] is not None]
        yield dict(
            model=model,
            rule=rule,
            group=group,
            shift=shift,
            n=g[0]["n"],
            models=len(g),
            finite=len(values),
            qualified=sum(r["qualified"] == "True" for r in g),
            rmse=fmean(values) if len(values) == len(g) else None,
            worst=max(values) if len(values) == len(g) else None,
            zero=g[0]["zero"],
        )


def contrasts(rows, seeds):
    table = {(r["model"], int(r["seed"]), r["rule"], r["group"], r["shift"]): r for r in rows}
    if len(seeds) != len(set(seeds)) or len(seeds) != 12 or len(table) != len(rows):
        raise ValueError("Unexpected seed or output inventory")
    results, pairs = [], []
    for family, tests in [
        (
            "sensor",
            [("measured_linear", "signed_linear"), ("measured_quadratic", "signed_quadratic")],
        ),
        ("order", [("signed_linear", "signed_quadratic"), ("signed_centered", "signed_quadratic")]),
    ]:
        part = []
        for model in ("gru_odd", "liquid_odd", "point_gru", "point_liquid"):
            for base, candidate in tests:
                spec = dict(family=family, model=model, baseline=base, rule=candidate)
                group = []
                for seed in seeds:
                    row = dict(**spec, seed=seed, qualified=True, finite=True)
                    for endpoint, g, s in [
                        ("main", "uniform", "interior"),
                        ("binary", "binary", "interior"),
                        ("earlier", "uniform", "earlier"),
                    ]:
                        a, b = (table.get((model, seed, r, g, s), {}) for r in (base, candidate))
                        row["qualified"] &= a.get("qualified") == b.get("qualified") == "True"
                        x, y = a.get("rmse"), b.get("rmse")
                        row["finite"] &= x is not None and y is not None
                        row[endpoint] = x - y if x is not None and y is not None else None
                        if endpoint == "main":
                            row.update(control=x, candidate=y)
                    group.append(row)
                pairs.extend(group)
                test = dict(
                    **spec,
                    qualified=sum(r["qualified"] for r in group),
                    finite=sum(r["finite"] for r in group),
                    p=1.0,
                )
                if test["finite"] == 12:
                    test.update(effect([r["main"] for r in group]))
                    for k in ("control", "candidate", "binary", "earlier"):
                        test[k] = fmean(r[k] for r in group)
                part.append(test)
        holm(part)
        for r in part:
            r["passes"] = bool(
                r["finite"] == r["qualified"] == 12
                and r["low"] > 0
                and r["benefit"] >= 0.1 * r["control"]
                and r["p_holm"] < 0.05
                and min(r["binary"], r["earlier"]) >= 0
            )
        results.extend(part)
    return results, pairs


def run():
    manifest = DEST / "manifest.json"
    meta = json.loads(manifest.read_text())
    if meta["dataset"] != SHA or meta["replay"] != file_hash(EVIDENCE):
        raise ValueError("Changed dataset or evidence")
    for root, entries in ((DEST, meta["files"]), (ROOT, meta["sources"])):
        for name, digest in entries.items():
            if not (root / name).resolve().is_relative_to(root) or file_hash(root / name) != digest:
                raise ValueError(f"Changed prediction, fit or source {name}")
    inventory = table(DEST / "inventory.csv")
    seeds = sorted({int(r["seed"]) for r in inventory if int(r["seed"])})
    if (
        len(inventory) != len({r["file"] for r in inventory})
        or len(inventory) != 136
        or len(seeds) != 12
    ):
        raise ValueError("Missing or duplicate forecasts")
    out = DEST.parent / "drive_scores"
    out.mkdir(exist_ok=False)
    write_json(
        out / "started.json", dict(forecasts=file_hash(manifest), source=file_hash(Path(__file__)))
    )
    u, y = read(350, 500, np.arange(400, 500))
    with np.load(DEST / "raw/inputs.npz") as data:
        np.testing.assert_array_equal(data["voltage"], u.numpy())
    truth = targets(y.numpy())
    np.savez_compressed(out / "measurements.npz", y=y.numpy(), **truth)
    rows = []
    for info in inventory:
        with np.load(DEST / "raw" / (info["file"] + ".npz")) as pred:
            rows.extend(scores(info, pred, truth))
    tests, pairs = contrasts(rows, seeds)
    if len(tests) != 16 or len(pairs) != 192 or len(rows) != 136 * (10 * 2 + 1) * 7 + 14:
        raise ArithmeticError("Incomplete forecast comparison")
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", list(summarize(rows)))
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "contrasts.csv", tests)
    write_json(
        out / "manifest.json",
        dict(
            forecasts=file_hash(manifest),
            sources={"scripts/drive_scores.py": file_hash(Path(__file__))},
            files={p.name: file_hash(p) for p in out.iterdir() if p.is_file()},
        ),
    )
    print(len(rows), "scores,", sum(t["passes"] for t in tests), "of 16 comparisons passed")


if __name__ == "__main__":
    run()
