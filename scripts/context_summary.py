"""Verify the exact matched-pair bound and compare neural and explicit identification."""

import json
import math
import sys
from itertools import product
from statistics import fmean

from contexts import KINDS
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import PLANT_GRIDS, read
from scripts.sweep_summary import OUT

METRICS = ("rmse", "floor", "zero", "difference", "common", "swapped", "terminal")
CONTROLS = ("dictionary", "informed")


def measures(r, blind=False, grids=PLANT_GRIDS):
    for split in grids:
        s = split + "_"
        err, lower, scale, delta, shared, swap, last = (r[s + k] for k in METRICS)
        require(
            0 < lower <= scale
            and all(0 <= x < math.inf for x in (err, delta, shared, swap, last, scale)),
            "Missing or invalid signal",
        )
        require(
            math.isclose(err**2, delta**2 + shared**2, rel_tol=1e-9, abs_tol=1e-14),
            "Error decomposition changed",
        )
        if blind:
            require(
                err >= lower - 1e-7
                and abs(swap - err) < 1e-7
                and abs(delta - lower) < 1e-7,
                "Blind predictions distinguished twins",
            )
        for k in ("floor", "zero"):
            if split in ("equal", "uneven"):
                require(
                    math.isclose(r[s + k], r["longer_" + k], rel_tol=2e-6),
                    "Unmatched commands",
                )
        r[s + "ratio"] = err / lower
        r[s + "advantage"] = lower - err
        r[s + "beats_bound"] = int(err < lower - 1e-7)
        r[s + "swap_cost"] = swap - err
    require((r["id_rmse"] < r["id_zero"] / 2) == bool(r["passed"]), "Wrong ID gate")
    r["margin"] = r["longer_rmse"] - r["id_rmse"]
    r["grid"] = r["uneven_rmse"] - r["equal_rmse"]


def same_inputs(first, second, name="context_basis"):
    a, b = first["config"], second["config"]
    tasks, training = a["tasks"], a["training"]
    if name == "course_pilot":
        from curricula import NAMES

        tasks = list(NAMES)
    if name == "context_time":
        from dwell import NAMES

        tasks = NAMES
    if name == "context_long":
        training = training | {"steps": 4 * training["steps"]}
    if name in ("context_long", "course_pilot"):
        require(
            all(a["models"][m] == v for m, v in b["models"].items()),
            "Changed prompt architecture",
        )
    require(tasks == b["tasks"] and training == b["training"], "Changed design")
    for k in ("case_seed", "seeds", "eval_size"):
        require(a[k] == b[k], "Changed calibration design")
    for src in ("contexts/__init__.py", "plants/__init__.py"):
        require(first["sources"][src] == second["sources"][src], "Changed simulator")
    require(first["numpy"] == second["numpy"], "Different data generator environment")


def panel(name):
    fields = {(s, m): s + "_" + m for s, m in product(PLANT_GRIDS, METRICS)}
    drift = {}
    if name == "context_time":
        drift = {
            (s, k): s + "_" + k
            for s, k in product(("equal", "uneven"), ("move_rms", "move_max"))
        }
    cfg, data = read(name, fields | drift)
    if name not in ("course_pilot", "context_time"):
        require(cfg["tasks"] == ["context_" + k for k in KINDS], "Changed tasks")
    control_name = "context_pilot"
    if name != control_name:
        same_inputs(
            *(
                json.loads((OUT / n / "plan.json").read_text())
                for n in (control_name, name)
            ),
            name=name,
        )
    control_rows = list(rows(OUT / f"{control_name}_controls.csv"))
    controls = dict(control_rows)
    require(
        len(control_rows)
        == len(controls)
        == len(KINDS) * len(CONTROLS) * len(cfg["seeds"]),
        "Invalid controls",
    )
    for key in product(cfg["tasks"], CONTROLS, cfg["seeds"]):
        t, m, seed = key
        row = controls["context_" + t.split("_")[1], m, seed]
        v = {k: float(row[k]) for k in fields.values()}
        data[key] = dict(
            task=t, model=m, seed=seed, passed=int(v["id_rmse"] < v["id_zero"] / 2), **v
        )
    targets = {}
    for (t, m, s), r in data.items():
        for split, k in product(PLANT_GRIDS, ("zero", "floor")):
            v = r[split + "_" + k]
            require(
                targets.setdefault((t, s, split, k), v) == v, "Paired outputs disagree"
            )
        measures(r, m.startswith("blind_"))
    return cfg, data


def summarize(name):
    cfg, data = panel(name)
    models = list(cfg["models"]) + list(CONTROLS)
    table = []
    for t, m in product(cfg["tasks"], models):
        block = [data[t, m, s] for s in cfg["seeds"]]
        avg = {}
        for k in block[0]:
            if k in ("task", "model", "seed"):
                continue
            func = sum if k == "passed" or k.endswith("_beats_bound") else fmean
            if k.endswith("_move_max"):
                func = max
            avg[k] = func(x[k] for x in block)
        table.append(dict(task=t, model=m, n=len(block), **avg))
    write_csv(OUT / name / "fits.csv", list(data.values()))
    write_csv(OUT / name / "means.csv", table)
    return table


if __name__ == "__main__":
    for name in sys.argv[1:] or [
        "context_pilot",
        "context_basis",
        "context_time",
        "context_long",
        "course_pilot",
    ]:
        print(name, len(summarize(name)))
