"""Pair the original trials with the new adaptation and control reports."""

from itertools import product
import json
import math
from pathlib import Path
import sys

from blends import GRIDS, READOUTS
from contexts import COUNT
from harness.plan import digest, load_config
from harness.storage import require
from retrofits import EXTRA, installed
from scripts.blend_contrasts import verify
from scripts.context_summary import METRICS, measures
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.retro_verify import BASE, STABLE
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

LONG = ("longer", *EXTRA)
ALL = (*GRIDS, *EXTRA, *("repeat_" + g for g in EXTRA))
FIELDS = {(g, k): g + "_" + k for g, k in product(ALL, METRICS)}
FIELDS.update(
    {(g, k): g + "_" + k for g, k in product(READOUTS, ("defect", "max_defect"))}
)
FIELDS.update({(g, "discrepancy"): g + "_discrepancy" for g in LONG})


def validate(name, receipt):
    with installed():
        cfg = load_config(ROOT / "configs" / (name + ".json"))
    parent = {
        v["kwargs"]["parent"] for v in cfg["models"].values() if "checkpoint" not in v
    }
    require(
        len(parent) == 1 and parent <= {"blend_a", "blend_b"},
        "Unexpected original study",
    )
    src = parent.pop()
    fold = json.loads((OUT / ("fold_" + src[-1]) / "plan.json").read_text())
    old = json.loads((OUT / "fold_weights.json").read_text())[src[-1]]
    require(
        receipt["checker"] == file_hash(Path(__file__).with_name("retro_verify.py"))
        and old["study"] == receipt["source"]
        and old["evaluation"] == fold["identity"],
        "Wrong original evaluator",
    )
    originals = {}
    for (t, m, s), r in rows(OUT / src / "report/trials.csv"):
        if m == BASE and s in cfg["seeds"] and t in cfg["tasks"]:
            key = f"{t}/{s}/{m}"
            require(
                key not in originals
                and r["study_id"] == old["study"]
                and r["attempt"] == "1"
                and r["status"] == "ok",
                "Wrong original trial",
            )
            originals[key] = [r["trial"], fold["checkpoints"][key]]
    require(
        len(originals) == receipt["originals"] == len(cfg["tasks"]) * len(cfg["seeds"])
        and digest(originals) == receipt["digest"],
        "Parent model mismatch",
    )
    if "identity" not in receipt:
        return
    plan = json.loads((OUT / name / "plan.json").read_text())
    files = {
        f"{t}/{s}/{m}": fold["checkpoints"][
            f"{t}/{s}/{m if m.startswith('ridge_') else BASE}"
        ]
        for t, s, m in product(cfg["tasks"], cfg["seeds"], cfg["models"])
        if "checkpoint" in cfg["models"][m]
    }
    n = len(originals)
    count = sum(v["factory"] == "retrofits:Graft" for v in cfg["models"].values())
    require(
        plan["identity"] == receipt["identity"]
        and plan["checkpoints"] == files
        and len(files) == receipt["loaded"]
        and receipt["adapted"] == n * len(cfg["models"]) - len(files)
        and set(receipt["maxima"]) == set(STABLE)
        and all(0 <= v < 0.0001 for v in receipt["maxima"].values())
        and receipt["checked"]
        == count * n * cfg["eval_size"] * COUNT * (3 + sum(EXTRA.values())),
        "Incomplete or changed verification",
    )


def process(name):
    proof = json.loads((OUT / (name + "_check.json")).read_text())
    validate(name, proof)
    cfg, values = read(name, FIELDS)
    trials = {}
    levels = {}
    for key, r in rows(OUT / name / "report/trials.csv"):
        t, m, s = key
        v = values[key]
        trials[f"{t}/{s}/{m}"] = r["trial"]
        v["adapted"] = int("checkpoint" not in cfg["models"][m])
        v["new_parameters"] = int(r["trainable"]) * v["adapted"]
        if v["adapted"]:
            require(
                v["params"] - v["new_parameters"] == 48496
                and v["train_s"] > 0
                and int(r["updates"]) == cfg["training"]["steps"],
                "Changed adaptation",
            )
        verify(v, "ridge_" + m)
        measures(v, False, ALL)
        for g, k in product(ALL, ("zero", "floor")):
            raw = v[g + "_" + k]
            require(
                levels.setdefault((t, g, k), raw) == raw, "Mismatched evaluation panel"
            )
        for g in EXTRA:
            for k in ("zero", "floor"):
                require(
                    math.isclose(
                        v["repeat_" + g + "_" + k], v[g + "_" + k], rel_tol=2e-6
                    ),
                    "Inconsistent reference",
                )
    require(
        len(trials) == len(values) and digest(trials) == proof["trials"],
        "Trial receipt changed",
    )
    save(name, cfg, values)
    print(name, len(values), sum(v["passed"] for v in values.values()))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["retro_pilot"]:
        process(name)
