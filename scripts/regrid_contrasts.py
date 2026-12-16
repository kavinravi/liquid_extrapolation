"""Within-window timing interaction, aggregate errors and paired reliability."""

import csv
from itertools import combinations, product

import numpy as np

from harness.storage import require
from regrid import GRIDS
from scripts.compare import holm, write_csv
from scripts.held_summary import read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.voltage_contrasts import CELLS, decide, robust

NAME = "regrid_pulse"
SEEDS = list(range(134524, 134548))
BASE = (*GRIDS, "novel")
SHIFT = tuple(GRIDS)[1:]
MEASURED = BASE + tuple(k + "_drift" for k in SHIFT)
NOVEL = MEASURED.index("novel")
REFERENCES = ("jump", "refit")
METRICS = BASE + (
    "same",
    "moved",
    "interaction",
    "penalty",
    "same_drift",
    "moved_drift",
)


def outcomes(x):
    """Each side of the interaction averages both split positions and both merge positions."""
    require(
        x.shape == (24, 10, 24) and np.isfinite(x).all() and (x >= 0).all(),
        "Invalid grid values",
    )
    d = dict(zip(MEASURED, np.moveaxis(x, 1, 0), strict=True))

    def avg(a, b):
        return (d[a] + d[b]) / 2

    for tag in ("", "_drift"):
        d["same" + tag] = avg("early_early" + tag, "late_late" + tag)
        d["moved" + tag] = avg("early_late" + tag, "late_early" + tag)
    d["interaction"] = d["moved"] - d["same"]
    d["penalty"] = d["moved"] - d["uniform"]
    return {m: d[m] for m in METRICS}


def contrasts(values, passed, scale):
    require(
        set(values) == set(passed)
        and len(values) == 22
        and set(REFERENCES) <= set(values)
        and scale.shape == (10, 24)
        and (scale > 0).all()
        and np.isfinite(scale).all()
        and (np.delete(scale, NOVEL, axis=0) == scale[0]).all(),
        "Missing or unmatched comparisons",
    )
    d = {k: outcomes(x) for k, x in values.items()}
    out = []

    def compare(a, b, label, left, right):
        qualified = int((passed[a] & passed[b]).sum())
        if a in REFERENCES and b in REFERENCES:
            qualified = 0
        ref = right.mean(1)
        target = left.mean(1)
        gains = (right - left).mean(0)
        out.append(
            dict(
                model=a,
                control=b,
                metric=label,
                target=target.mean(),
                reference=ref.mean(),
                **statistics(ref - target, qualified),
                normalized=(gains / scale[NOVEL if label == "novel" else 0]).mean(),
                **robust(gains),
            )
        )

    for a, b in combinations(d, 2):
        for k in METRICS:
            compare(a, b, k, d[a][k], d[b][k])
    for a in d:
        if a not in REFERENCES:
            compare(a, a, "within", d[a]["same"], d[a]["moved"])
    require(len(out) == 2792, "Wrong comparison family")
    holm(out)
    for r in out:
        r["direction"] = decide(r)
    return out


def fields():
    mapping = {}
    for k in ("id", *BASE):
        for tag in ["", "drift_"] if k in SHIFT else [""]:
            prefix = k + ("_drift" if tag else "")
            mapping[k, tag + "rmse"] = prefix
            for c in CELLS[: 12 if k == "id" else 24]:
                mapping[k, tag + c] = prefix + "_" + c
        for key in ("zero", "pooled", "persistence", "terminal"):
            mapping[k, key] = k + "_" + key
    return mapping


def controls():
    with (OUT / "regrid_controls.csv").open() as f:
        raw = list(csv.DictReader(f))
    by = {(r["model"], r["grid"]): r for r in raw}
    require(
        len(raw) == 18 and set(by) == set(product(("persist", *REFERENCES), BASE)),
        "Missing reference",
    )

    def vector(model, key):
        grid = key.removesuffix("_drift")
        tag = "" if grid == key else "drift_"
        r = by[model, grid]
        v = np.array([float(r[tag + c]) for c in CELLS])
        require(
            np.isclose(v.mean(), float(r[tag + "rmse"]), atol=1e-10, rtol=0),
            "Invalid control weighting",
        )
        return v

    scale = np.stack([vector("persist", k.removesuffix("_drift")) for k in MEASURED])
    refs = {
        k: np.broadcast_to(np.stack([vector(k, t) for t in MEASURED]), (24, 10, 24))
        for k in REFERENCES
    }
    return scale, refs


def main():
    cfg, rows = read(NAME, fields())
    require(
        cfg["tasks"] == [NAME] and cfg["seeds"] == SEEDS and len(cfg["models"]) == 20,
        "Wrong cohort",
    )
    require(
        cfg["training"]["learning_rate"] == 0.003 and cfg["training"]["steps"] == 1536,
        "Changed fitting rule",
    )
    scale, refs = controls()
    values, passed = {}, {}
    for m in cfg["models"]:
        block = [rows[NAME, m, s] for s in SEEDS]
        passed[m] = np.array([r["passed"] for r in block], bool)
        x = values[m] = np.array(
            [[[r[k + "_" + c] for c in CELLS] for k in MEASURED] for r in block]
        )
        np.testing.assert_allclose(
            x.mean(-1), [[r[k] for k in MEASURED] for r in block], rtol=1e-12
        )
        for i, r in enumerate(block):
            require(
                (r["id"] < 0.5 * r["id_zero"]) == passed[m][i], "Wrong ordinary gate"
            )
            np.testing.assert_allclose(
                [r[k + "_zero"] for k in BASE], scale[: len(BASE)].mean(-1), rtol=1e-12
            )
        for k, v in outcomes(x).items():
            for r, z in zip(block, v.mean(-1), strict=True):
                r[k] = z
    for a, b in (("history_flat", "aligned_flat"), ("fixed_swiglu", "aligned_swiglu")):
        # On uniform histories interpolation is the identity.
        np.testing.assert_allclose(
            values[a][:, [0, NOVEL]], values[b][:, [0, NOVEL]], rtol=1e-6, atol=1.0e-5
        )
    save(NAME, cfg, rows)
    table = contrasts(
        values | refs, passed | {m: np.ones(24, bool) for m in refs}, scale
    )
    write_csv(OUT / "regrid_contrasts.csv", table)
    print(len(table), "comparisons,", sum(abs(r["direction"]) for r in table), "passed")


if __name__ == "__main__":
    main()
