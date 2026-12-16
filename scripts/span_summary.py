"""Check the irregular duration study and pair costs with the unedited weights."""

import json
import math
from itertools import product
from pathlib import Path
import sys

from contexts import COUNT
from harness.plan import digest, load_config
from harness.storage import require
from spans import EDGES, installed
from scripts.context_summary import METRICS
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.span_verify import RAW, parent
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash


def validate(name, receipt):
    with installed():
        cfg = load_config(ROOT / f"configs/{name}.json")
    src = Path(cfg["models"][RAW[0]]["checkpoint"]).parts[2]
    tag = src[-1]
    fold = json.loads((OUT / f"fold_{tag}/plan.json").read_text())
    old = json.loads((OUT / "fold_weights.json").read_text())[tag]
    require(
        old["study"] == receipt["source"]
        and old["evaluation"] == fold["identity"]
        and receipt["timing_checker"]
        == file_hash(Path(__file__).with_name("span_verify.py"))
        and receipt["checker"] == file_hash(Path(__file__).with_name("hold_verify.py")),
        "Wrong source or checker",
    )
    originals = {}
    for (t, m, s), r in rows(OUT / src / "report/trials.csv"):
        if m in RAW and s in cfg["seeds"] and t in cfg["tasks"]:
            key = f"{t}/{s}/{m}"
            require(
                key not in originals
                and r["study_id"] == old["study"]
                and r["attempt"] == "1"
                and r["status"] == "ok",
                "Unmatched parent",
            )
            originals[key] = [r["trial"], fold["checkpoints"][key]]
    inputs = {
        f"{t}/{s}/{m}": originals[f"{t}/{s}/{parent(m, spec)}"][1]
        for t, s, (m, spec) in product(
            cfg["tasks"], cfg["seeds"], cfg["models"].items()
        )
    }
    n = len(cfg["tasks"]) * len(cfg["seeds"])
    require(
        len(originals) == receipt["originals"] == n * len(RAW)
        and digest(originals) == receipt["digest"]
        and digest(inputs) == receipt["inputs"],
        "Changed source trial or input weight",
    )
    if "identity" not in receipt:
        return
    plan = json.loads((OUT / name / "plan.json").read_text())
    require(
        receipt["identity"] == plan["identity"]
        and inputs == plan["checkpoints"]
        and set(receipt["maxima"]) == {"id"}
        and all(0 <= v < 0.0001 for v in receipt["maxima"].values())
        and receipt["checked"]
        == (len(inputs) - len(originals)) * cfg["eval_size"] * COUNT
        and receipt["samples"] == 25 * (len(inputs) + len(originals)),
        "Missing or changed ordinary forecasts",
    )


GRIDS = (
    "id",
    "longer",
    "four",
    "eight",
    "spread",
    "uniform",
    "alternate",
    *(f"{p}{k}" for k in EDGES for p in ("above", "below")),
)
FIELDS = {(g, m): g + "_" + m for g in GRIDS for m in METRICS}
FIELDS.update(
    {
        (g, m): g + "_" + m
        for g in GRIDS
        if g.startswith("above")
        for m in ("change", "true_change")
    }
)


def verify_scores(v, levels):
    for g in GRIDS:
        rmse, floor, zero, error, common, _, _ = (v[g + "_" + k] for k in METRICS)
        require(
            0 < floor <= zero
            and math.isclose(
                rmse**2, error**2 + common**2, rel_tol=1e-9, abs_tol=1e-14
            ),
            "Broken pair scores",
        )
        v[g + "_beats_bound"] = int(rmse < floor - 1e-7)
        for k in (
            ("zero", "floor", "true_change")
            if g.startswith("above")
            else ("zero", "floor")
        ):
            name = g + "_" + k
            require(
                levels.setdefault(name, v[name]) == v[name], "Mismatched device panel"
            )
    require(v["passed"] == int(v["id_rmse"] < v["id_zero"] / 2), "Changed gate")
    v["growth"] = v["spread_rmse"] - v["id_rmse"]


def process(name):
    proof = json.loads((OUT / f"{name}_check.json").read_text())
    validate(name, proof)
    cfg, values = read(name, FIELDS)
    trials = {}
    costs = dict(rows(OUT / name / "report/trials.csv"))
    levels = {t: {} for t in cfg["tasks"]}
    for key, r in costs.items():
        task, model, seed = key
        v = values[key]
        source = parent(model, cfg["models"][model])
        ref = costs[task, source, seed]
        require(
            v["params"] == values[task, source, seed]["params"]
            and v["train_s"] == 0
            and v["ms"] > 0,
            "Unexpected input cost",
        )
        for k in ("ms", "flops"):
            long, fine = "long_" + k, "fine_" + k
            require(bool(r[fine]) == (source == model), "Timing scope changed")
            v[long], v[fine] = float(r[long]), float(ref[fine])
            require(all(0 < v[j] < math.inf for j in (long, fine)), "Invalid cost")
        v["speedup"] = v["fine_ms"] / v["long_ms"]
        v["flop_ratio"] = v["fine_flops"] / v["long_flops"]
        verify_scores(v, levels[task])
        trials[f"{task}/{seed}/{model}"] = r["trial"]
    require(
        len(values) == len(trials) and digest(trials) == proof["trials"],
        "Mismatched reports",
    )
    save(name, cfg, values)
    print(name, len(values), sum(v["passed"] for v in values.values()))


if __name__ == "__main__":
    for study in sys.argv[1:] or ["span_pilot"]:
        process(study)
