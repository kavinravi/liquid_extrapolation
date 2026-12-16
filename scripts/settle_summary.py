"""Audit the limiting-response study, including the independent zero-input probes."""

import csv
from itertools import product
import math
import sys

from harness.storage import require
from scripts.context_summary import METRICS, measures
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.retro_summary import ALL, FIELDS
from scripts.sweep_summary import OUT

GRIDS = (*ALL, "eight_second", "eight_gain", "eight_difference")
CHECKS = {**FIELDS}
CHECKS.update({(g, k): g + "_" + k for g, k in product(GRIDS[-3:], METRICS)})
CHECKS.update(
    {
        (g, k): g + "_" + k
        for g, k in product(
            ("difference", "gain", "eight_difference", "eight_gain"),
            ("known_rmse", "max_residual"),
        )
    }
)
CHECKS.update({(g + "_blank", "rms"): g + "_offset" for g in ("longer", "eight")})


def validate(r, unit):
    measures(r, False, GRIDS)
    require(r["mean_max_defect"] < 5e-4, "Lost affinity at unit gain")
    for g, p in (("longer", ""), ("eight", "eight_")):
        if not unit:
            require(r[g + "_offset"] == 0, "Unexpected intercept")
        for m in ("gain", "difference"):
            k = p + m
            require(r[k + "_max_residual"] < 5e-4, "Wrong affine correction")
            r[k + "_extra"] = r[k + "_rmse"] - r[k + "_known_rmse"]
        require(
            math.isclose(
                r[p + "gain_known_rmse"], 3 * r[g + "_rmse"], rel_tol=3e-5, abs_tol=1e-5
            ),
            "Wrong known gain",
        )
        r[g + "_growth"] = r[g + "_rmse"] - r["id_rmse"]
    require(
        math.isclose(
            r["difference_known_rmse"] ** 2 + r["mean_rmse"] ** 2,
            0.5 * (r["longer_rmse"] ** 2 + r["second_rmse"] ** 2),
            rel_tol=3e-5,
            abs_tol=1e-7,
        ),
        "Lost parallelogram identity",
    )
    r["four_growth"] = r["four_rmse"] - r["id_rmse"]


def process(name):
    cfg, values = read(name, CHECKS)
    levels = {}
    for key, meta in rows(OUT / name / "report/trials.csv"):
        task, m, s = key
        spec = cfg["models"][m]
        r = values[key]
        validate(r, spec["kwargs"].get("unit", False))
        require(
            int(meta["updates"]) == 2048
            and int(meta["tokens"]) == 2048 * 32 * 12
            and r["train_s"] > 0
            and r["ms"] > 0,
            "Training or timing mismatch",
        )
        r["eval_s"] = float(meta["eval_s"])
        r["peak_mib"] = int(meta["peak_bytes"]) / 2**20
        for g, k in product(GRIDS, ("floor", "zero")):
            v = r[g + "_" + k]
            require(levels.setdefault((task, g, k), v) == v, "Unequal targets")
    if name == "settle_pilot":
        with (OUT / "hold_filters_pilot.csv").open() as f:
            panel = list(csv.DictReader(f))
        require(len(panel) == 32, "Missing filter controls")
        for raw in panel:
            t = raw["task"].replace("blend_", "settle_")
            for g, k in product(
                ("id", "mild", "longer", "four", "eight", "rates"), ("floor", "zero")
            ):
                require(
                    levels[t, g, k] == float(raw[g + "_" + k]),
                    "Wrong filter comparison panel",
                )
    save(name, cfg, values)
    print(name, len(values), "ID qualified", sum(r["passed"] for r in values.values()))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["settle_pilot"]:
        process(name)
