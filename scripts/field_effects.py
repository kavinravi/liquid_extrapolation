"""Test the fixed feedback comparison across materials without assuming independent rows."""

import csv
from itertools import product
from statistics import fmean

import numpy as np

import argparse
from flux import NAMES, assess
from scripts.flux_controls import CONTROLS, GRIDS
from scripts.flux_summary import PRIVATE, errors, outcomes
from scripts.sweep_audit import load, sources
from scripts.field_summary import separate, group_errors
from study.run import file_hash
from harness.storage import require
from scripts.compare import write_csv
from scripts.field_controls import TIMES, BENDS, PENALTIES
from scripts.sweep_summary import OUT

MATERIALS = tuple(m for band, m in NAMES.values() if m != "3C92" and band == "dense")


def effect(positive, other):
    a, b = map(np.asarray, (positive, other))
    require(
        a.shape == b.shape == (4,)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and (a >= 0).all()
        and (b > 0).all(),
        "Invalid error panel",
    )
    return 1 - a / b


def claim(gains):
    x = np.asarray(gains)
    require(
        x.shape == (4,) and np.isfinite(x).all(), "Expected four material contrasts"
    )
    keep = (x.sum() - x) / 3
    return dict(
        mean=fmean(x),
        worst=float(x.min()),
        min_omit=float(keep.min()),
        pass_effect=int((x > 0).all() and x.mean() >= 0.10 and keep.min() >= 0.10),
    )


def collect():
    with (OUT / "flux_profiles.csv").open() as f:
        data = list(csv.DictReader(f))
    entries = {}
    for r in data:
        band, material = NAMES[r["task"]]
        key = band, material, int(r["ticks"]), r["feedback"], float(r["penalty"])
        require(key not in entries, "Duplicate row")
        entries[key] = {
            k: float(r[k])
            for k in (
                "passed",
                "coarse_rmse",
                "separate_rmse",
                "sign_error",
                "balanced",
                "terminal_am",
                "separate_terminal",
                "separate_wrong",
            )
        }
    require(
        set(entries)
        == set(product(("dense", "fast"), MATERIALS, TIMES, BENDS, PENALTIES)),
        "Missing fixed comparator",
    )
    with (OUT / "flux_control_decisions.csv").open() as f:
        controls = list(csv.DictReader(f))
    for r in controls:
        if r["model"] != "bank":
            continue
        band, m = NAMES[r["task"]]
        key = band, m, 32, "bank", 0.0001
        require(key not in entries, "Duplicate Bank")
        entries[key] = {
            k: float(r[k])
            for k in (
                "passed",
                "coarse_rmse",
                "separate_rmse",
                "sign_error",
                "balanced",
                "terminal_am",
                "separate_terminal",
                "separate_wrong",
            )
        }
    require(len(entries) == 296, "Missing Bank reference")
    return entries


def controls(prefix):
    receipt = load(OUT / (prefix + "_controls.json"))
    sources(receipt["inputs"])
    with (OUT / (prefix + "_controls.csv")).open() as f:
        ref = {(r["task"], r["grid"], r["model"]): r for r in csv.DictReader(f)}
    for item in receipt["trials"]:
        task = item["task"]
        path = PRIVATE / (task + "_controls.npz")
        require(file_hash(path) == item["sha256"], "Wrong numerical archive")
        pair = separate(NAMES[task][1])
        with np.load(path, allow_pickle=False) as data:
            truth, direction, fixed = outcomes(data["loop_input"], data["loop_target"])
            y = data["coarse_target"][:, :, 0].astype(float)
            for name, v in fixed.items():
                for sign, tag in ((1, ""), (-1, "reverse_")):
                    yield dict(
                        task=task,
                        model=tag + name,
                        **errors(sign * v, truth, direction),
                    )
            for name in CONTROLS:
                s = float(ref[task, "id", name]["scale"])
                pred = data["loop_" + name][:, -1]
                q = data["coarse_" + name]
                mse = np.mean((q - y) ** 2, axis=1)
                d = dict(
                    task=task, model=name, scale=s, **errors(pred, truth, direction)
                )
                for grid in GRIDS:
                    stride = 4 if grid.endswith(("_linear", "_measured")) else 1
                    forecast = data[grid + "_" + name][:, stride - 1 :: stride, None]
                    actual = data[grid + "_target"][:, stride - 1 :: stride]
                    metrics = assess(forecast, actual)
                    r = ref[task, grid, name]
                    require(
                        all(value == float(r[k]) for k, value in metrics.items()),
                        "Wrong saved metrics",
                    )
                    d[grid + "_rmse"] = metrics["rmse"]
                    d[grid + "_am"] = metrics["rmse"] * s
                    if grid == "id":
                        d["passed"] = int(metrics["rmse"] < 0.5 * metrics["zero"])
                    elif grid == "loop":
                        d["terminal_am"] = metrics["terminal"] * s
                        d["loop_terminal"] = metrics["terminal"]
                if pair:
                    d.update(group_errors(pair, mse, pred, truth))
                yield d


def compare(rows, ticks, penalty, other, metric):
    effects = {}
    gates = {}
    for band in ("fast", "dense"):

        def get(method):
            return [rows[band, m, ticks, method, penalty] for m in MATERIALS]

        positive, base = get("positive"), get(other)
        effects[band] = effect(*[[r[metric] for r in v] for v in (positive, base)])
        gates[band] = int(all(r["passed"] == 1 for r in positive + base))
    effects["difference"] = effects["fast"] - effects["dense"]
    gates["difference"] = gates["fast"] * gates["dense"]
    for band, x in effects.items():
        score = claim(x)
        yield dict(
            ticks=ticks,
            penalty=penalty,
            control=other,
            metric=metric,
            band=band,
            eligible=gates[band],
            **dict(zip(MATERIALS, x, strict=True)),
            **score,
            passes=score["pass_effect"] * gates[band],
        )


def main(compact):
    if not compact:
        rows = list(controls("flux"))
        require(len(rows) == 168, "Unexpected number of references")
        write_csv(OUT / "flux_control_decisions.csv", rows)
    data = collect()
    out = []
    for t, p, k in product(TIMES, PENALTIES, ("coarse_rmse", "separate_rmse")):
        for name in ("linear", "opposed"):
            out.extend(compare(data, t, p, name, k))
        if t == 32 and p == 0.0001:
            out.extend(compare(data, t, p, "bank", k))
    require(len(out) == 150, "Incomplete sensitivity analysis")
    write_csv(OUT / "flux_profile_effects.csv", out)
    print(len(out), "fixed contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compact", action="store_true")
    main(p.parse_args().compact)
