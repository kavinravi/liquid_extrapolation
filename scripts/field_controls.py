"""Isolate feedback with a fixed physical basis and a convex fit on the same data."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from fieldpath import flow
from flux import NAMES, assess
from flux.data import META, PAST
from harness.storage import require
from scripts.compare import write_csv
from scripts.field_summary import separate, group_errors
from scripts.flux_controls import design, RADIUS, LAGS
from scripts.flux_summary import OUT, PRIVATE, outcomes, errors
from study.run import file_hash

TIMES = (8, 32, 128, 0)
BENDS = dict(positive=0.85, linear=0.0, opposed=-0.85)
PENALTIES = (0.0001, 0.001, 0.01)
GRIDS = ("id", "coarse", "loop", "coarse_linear", "coarse_measured")


def bases(x):
    x = x.astype(float)
    fixed, maps, _, _ = design(x)
    a = maps["bank"]
    before = 6 + 2 * len(RADIUS)
    base = np.concatenate((a[..., :6], a[..., before : before + len(LAGS)]), -1)
    b = np.column_stack((x[:, 0, : PAST + 1], x[:, :, META + 3]))
    move = torch.from_numpy(np.diff(b, axis=1, prepend=b[:, :1])[..., None] / RADIUS)
    h = np.column_stack(
        (
            np.broadcast_to(x[:, 0, META : META + 1], (len(x), PAST + 1)),
            x[:, :, META + 4],
        )
    )
    dt = torch.from_numpy(h[..., None])
    for ticks, (name, rho) in product(TIMES, BENDS.items()):
        v = flow(move, dt / ticks if ticks else dt * 0, rho).numpy()
        r = v[:, PAST + 1 :] - v[:, PAST : PAST + 1]
        f = np.concatenate((base, r), -1)
        yield (
            (ticks, name),
            np.concatenate((f, f * x[..., META + 1 : META + 2]), -1),
            fixed["slope"],
        )


def fit(x, y):
    gram = {}
    rhs = {}
    for i in range(0, len(x), 1024):
        s = slice(i, i + 1024)
        for key, f, base in bases(x[s]):
            a = f.reshape(-1, f.shape[-1])
            target = y[s, :, 0] - base
            gram[key] = gram.get(key, 0) + a.T @ a
            rhs[key] = rhs.get(key, 0) + a.T @ target.ravel()
    params = {}
    for k, g in gram.items():
        penalty = np.diag(np.maximum(np.diag(g), 1e-12))
        params[k] = np.column_stack(
            [np.linalg.solve(g + v * penalty, rhs[k]) for v in PENALTIES]
        )
        require(
            params[k].shape == (52, 3) and np.isfinite(params[k]).all(), "Invalid fit"
        )
    return params


def score(task, source, scale, record):
    path = PRIVATE / (task + "_controls.npz")
    require(file_hash(path) == source, "Wrong training series")
    groups = separate(NAMES[task][1])
    with np.load(path, allow_pickle=False) as a:
        start = time.perf_counter()
        params = fit(a["train_input"], a["train_target"])
        elapsed = time.perf_counter() - start
        goal, direction, _ = outcomes(a["loop_input"], a["loop_target"])
        arrays = {f"ticks{t}_{k}": v for (t, k), v in params.items()}
        scores = {}
        mse = {}
        for grid in GRIDS:
            x, y = a[grid + "_input"], a[grid + "_target"]
            stride = 4 if grid.startswith("coarse_") else 1
            truth = y[:, stride - 1 :: stride]
            for (ticks, kind), f, base in bases(x):
                pred = (f @ params[ticks, kind]) + base[..., None]
                require(np.isfinite(pred).all(), "Missing forecast")
                arrays[f"{grid}_{ticks}_{kind}"] = pred
                forecast = pred[:, stride - 1 :: stride]
                for j, l2 in enumerate(PENALTIES):
                    key = (ticks, kind, l2)
                    r = scores.setdefault(
                        key,
                        dict(
                            task=task,
                            ticks=ticks,
                            feedback=kind,
                            penalty=l2,
                            scale=scale,
                        ),
                    )
                    p = forecast[:, :, j]
                    stats = assess(p[..., None], truth)
                    r[grid + "_rmse"] = stats["rmse"]
                    r[grid + "_am"] = stats["rmse"] * scale
                    if grid == "coarse":
                        mse[key] = np.mean((p - truth[:, :, 0]) ** 2, axis=1)
                    elif grid == "id":
                        r["passed"] = int(stats["rmse"] < stats["zero"] * 0.5)
                    elif grid == "loop":
                        r["terminal_am"] = stats["terminal"] * scale
                        r.update(errors(p[:, -1], goal, direction))
                        if groups:
                            r.update(group_errors(groups, mse[key], p[:, -1], goal))
    require(len(scores) == len(BENDS) * len(TIMES) * len(PENALTIES), "Missing variants")
    target = PRIVATE / (task + "_profiles.npz")
    if record:
        with target.open("xb") as fp:
            np.savez(fp, **arrays)
    with np.load(target, allow_pickle=False) as stored:
        require(tuple(stored) == tuple(arrays), "Unmatched variants")
        for k, q in arrays.items():
            np.testing.assert_array_equal(q, stored[k], strict=True)
    return list(scores.values()), dict(
        task=task, seconds=elapsed, source=source, answers=file_hash(target)
    )


def main(pilot, record):
    prefix = "flux_pilot" if pilot else "flux"
    receipt = OUT / (prefix + "_profiles.json")
    table = OUT / (prefix + "_profiles.csv")
    original = OUT / (prefix + "_controls.json")
    src = {d["task"]: d["sha256"] for d in json.loads(original.read_text())["trials"]}
    with original.with_suffix(".csv").open() as f:
        scale = {r["task"]: float(r["scale"]) for r in csv.DictReader(f)}
    expected = [k for k, (_, m) in NAMES.items() if (m == "3C92") == pilot]
    require(
        list(src) == expected and scale.keys() == src.keys(),
        "Unexpected reference panel",
    )
    if record:
        require(not receipt.exists() and not table.exists(), "Study already recorded")
    else:
        require(receipt.is_file() and table.is_file(), "No recorded panel")
    records = []
    results = []
    for t in src:
        rows, entry = score(t, src[t], scale[t], record)
        results.extend(rows)
        records.append(entry)
        print(t, len(rows), entry["seconds"], flush=True)
    checks = {
        f: file_hash(Path(f))
        for f in (
            "scripts/field_controls.py",
            "scripts/field_summary.py",
            "fieldpath/__init__.py",
            str(original),
        )
    }
    if record:
        with receipt.open("x") as f:
            json.dump(dict(trials=records, inputs=checks), f, indent=2)
            f.write("\n")
        write_csv(table, results)
    info = json.loads(receipt.read_text())
    require(info["inputs"] == checks, "Different analysis sources")
    for r, d in zip(records, info["trials"], strict=True):
        require(
            d["seconds"] > 0 and r | dict(seconds=d["seconds"]) == d,
            "Different output hashes",
        )
    with table.open() as f:
        for a, b in zip(results, csv.DictReader(f), strict=True):
            require({k: str(v) for k, v in a.items()} == b, "Revised metrics")
    print(file_hash(table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("pilot", "confirmation"))
    parser.add_argument("--record", action="store_true")
    a = parser.parse_args()
    main(a.group == "pilot", a.record)
