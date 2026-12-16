"""Worst excess squared error over continuous families of calibrated readouts."""

import argparse
from itertools import product
import math

import numpy as np

from blends import installed, READOUTS
from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.blend_contrasts import BLOCKS, SEEDS, TASKS as NAMES
from scripts.compare import write_csv, holm
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import OUT, LOCAL, load, sources
from scripts.wiring_export import PARTS, signal, error
from study.run import file_hash
from pathlib import Path

RULES = ("common", "variable", "double")
PHYSICAL = ("filters", "moments")
FLOORS = ("floor", "quarter")
FILE = OUT / "wiring_grams.npz"


def quadratic(d, a, b):
    return d[..., 0] * a * a + 2 * d[..., 1] * a * b + d[..., 2] * b * b


def minimum(d):
    """Check the closed form using a unit vector attaining it."""
    a, b, c = np.moveaxis(d, -1, 0)
    angle = 0.5 * np.arctan2(2 * b, a - c)
    values = (a + c - np.hypot(a - c, 2 * b)) / 2
    witness = quadratic(d, -np.sin(angle), np.cos(angle))
    require(
        np.allclose(witness, values, rtol=1e-12, atol=1e-14),
        "Wrong principal direction",
    )
    return values


def margins(model, reference):
    require(
        model.shape == reference.shape and model.ndim == 3 and model.shape[-1] == 3,
        "Expected paired error matrices",
    )
    d = reference - model
    scale = (reference[..., 0] + reference[..., 2]).mean(1) / 2
    require((scale > 0).all(), "No reference energy")
    common = minimum(d.mean(1))
    small = minimum(d)
    lower = np.minimum(small, 0).mean(1)
    upper = np.maximum(small, 0).mean(1)
    variable = upper + lower
    double = upper + 4 * lower
    require(
        (common + 1e-13 >= variable).all()
        and (variable >= double).all()
        and np.allclose(
            double, (small * np.where(small < 0, 4, 1)).mean(1), rtol=1e-12, atol=1e-14
        ),
        "Incorrect worst-case order",
    )
    # Zero denotes failure at unit gain, infinity means no finite threshold.
    cap = np.where(
        variable > 0,
        np.sqrt(
            np.divide(upper, -lower, out=np.full_like(lower, np.inf), where=lower < 0)
        ),
        0.0,
    )
    return dict(
        common=common / scale,
        variable=variable / scale,
        double=double / scale,
        cap=cap,
        vulnerable=(small <= 0).mean(1),
        scale=scale,
    )


def export(name, methods):
    folder = OUT / "private/wiring_export"
    meta = load(folder / (name + ".json"))
    p = folder / (name + ".npy")
    root = OUT / name
    plan = load(root / "plan.json")
    ids = {
        f"{t}/{s}/{m}": r["trial"]
        for (t, m, s), r in rows(root / "report/trials.csv")
        if m in methods
    }
    require(
        file_hash(p) == meta["file"]
        and meta["source"] == file_hash(Path(__file__).with_name("wiring_export.py"))
        and meta["study"] == plan["identity"]
        and list(methods) == meta["models"]
        and plan["config"]["tasks"] == list(NAMES)
        and plan["config"]["seeds"] == list(BLOCKS[name])
        and digest(ids) == meta["trials"]
        and len(ids) == 640,
        "Unexpected trial panel",
    )
    a = np.load(p, allow_pickle=False)
    require(a.shape == (640, 256, 3) and a.dtype == np.float64, "Wrong matrix shape")
    return a.reshape(len(NAMES), len(BLOCKS[name]), len(methods), 256, 3)


def rebuild(neural):
    out = {
        m: np.empty((len(NAMES), len(SEEDS), 256, 3))
        for m in (*neural, *PHYSICAL, *FLOORS)
    }
    for name in BLOCKS:
        sources(load(OUT / (name + "_references.json"))["private"])
    saved = np.concatenate([export(n, neural) for n in BLOCKS], axis=1)
    for m, v in zip(neural, saved.transpose(2, 0, 1, 3, 4), strict=True):
        out[m] = v
    with installed():
        for i, t in enumerate(NAMES):
            for j, s in enumerate(SEEDS):
                (name,) = [n for n in BLOCKS if s in BLOCKS[n]]
                bank = TASKS[t].batches(s, 512)
                y = {k: bank[k][1].numpy() for k in PARTS}
                target, floor = signal(y)
                out["floor"][i, j] = floor
                out["quarter"][i, j] = target * 0.25
                for m in PHYSICAL:
                    file = LOCAL / (name + "_controls") / f"{t}_{s}_{m}.npz"
                    with np.load(file, allow_pickle=False) as f:
                        out[m][i, j] = error({k: f[k] for k in PARTS}, y)
    return out


def verify(grams, table, models):
    for m, g in grams.items():
        require(
            g.shape == (4, 32, 256, 3)
            and np.isfinite(g).all()
            and (minimum(g) >= -1e-13).all(),
            "Non-PSD matrix",
        )
        metric = {"quarter": "zero", "floor": "floor"}.get(m, "rmse")
        avg = g.mean(2) * (4 if m == "quarter" else 1)
        for k, (a, b) in (
            {"longer": (1.0, 0.0), "second": (0.0, 1.0)} | READOUTS
        ).items():
            est = np.sqrt(np.maximum(quadratic(avg, a, b), 0))
            for (i, t), (j, s) in product(enumerate(NAMES), enumerate(SEEDS)):
                r = table[t, m if m in models else models[0], s]
                slack = 1e-11
                if k in READOUTS:
                    slack = 5e-7
                    if metric == "rmse":
                        require(float(r[k + "_max_defect"]) < 0.0005, "Lost linearity")
                        slack += float(r[k + "_defect"])
                require(
                    abs(float(r[k + "_" + metric]) - est[i, j]) <= slack,
                    "Changed score",
                )


def decision(r):
    if r["qualified"] != 32 or r["p_holm"] > 0.05 or abs(r["benefit"]) < 0.1:
        return 0
    if r["wins"] > 16 and r["low"] > 0:
        return 1
    if 32 - r["wins"] - r["ties"] > 16 and r["high"] < 0:
        return -1
    return 0


def analyze(grams, table, models):
    cases = []
    tests = []
    for (i, t), m, b in product(enumerate(NAMES), models, grams):
        if m == b:
            continue
        stats = margins(grams[m][i], grams[b][i])
        n = 0
        for j, s in enumerate(SEEDS):
            ok = int(table[t, m, s]["passed"]) and (
                1 if b in FLOORS else int(table[t, b, s]["passed"])
            )
            n += ok
            cap = stats["cap"][j]
            require(
                (cap > 1) == (stats["variable"][j] > 0)
                and (
                    (cap > 2) == (stats["double"][j] > 0)
                    or abs(stats["double"][j]) < 1e-13
                ),
                "Bad gain limit",
            )
            cases.append(
                dict(
                    task=t,
                    model=m,
                    control=b,
                    seed=s,
                    qualified=ok,
                    **{k: v[j] for k, v in stats.items() if k != "cap"},
                    threshold="unbounded" if math.isinf(cap) else cap,
                )
            )
        for k in RULES:
            values = stats[k]
            tests.append(
                dict(
                    task=t,
                    model=m,
                    control=b,
                    metric=k,
                    worst=min(values),
                    best=max(values),
                    vulnerable=stats["vulnerable"].mean(),
                    **statistics(values, n),
                )
            )
    require(len(tests) == 1872 and len(cases) == 19968, "Incomplete comparisons")
    holm(tests)
    for r in tests:
        r["direction"] = decision(r)
        r["uniform"] = int(r["direction"] == 1 and r["worst"] > 0)
    return cases, tests


def main(record=False, compact=False):
    table = dict(rows(OUT / "blend_fits.csv"))
    neural = tuple(
        m
        for m in load(OUT / "blend_a/plan.json")["config"]["models"]
        if m.startswith("ridge_")
    )
    models = neural + PHYSICAL
    require(len(neural) == 10, "Missing encoders")
    if not compact:
        source = rebuild(neural)
        verify(source, table, models)
        if record:
            with FILE.open("xb") as stream:
                np.savez_compressed(stream, **source)
    with np.load(FILE, allow_pickle=False) as f:
        require(tuple(f) == (*models, *FLOORS), "Unexpected methods")
        grams = {k: f[k] for k in f}
    if not compact:
        for k, v in grams.items():
            np.testing.assert_array_equal(v, source[k], strict=True)
    verify(grams, table, models)
    seeds, tests = analyze(grams, table, models)
    write_csv(OUT / "wiring_fits.csv", seeds)
    write_csv(OUT / "wiring_contrasts.csv", tests)
    print(
        file_hash(FILE),
        len(tests),
        "tests",
        sum(r["uniform"] for r in tests),
        "all-draw improvements",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_mutually_exclusive_group()
    q.add_argument("--record", action="store_true")
    q.add_argument("--compact", action="store_true")
    args = p.parse_args()
    main(args.record, args.compact)
