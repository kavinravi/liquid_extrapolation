"""Check each source and the re-evaluated controls for the clock interventions."""

import json
from itertools import product
from pathlib import Path
import sys

from contexts import COUNT
from harness.plan import digest, load_config
from harness.storage import require
from retrofits import EXTRA, installed
from scripts.blend_contrasts import verify
from scripts.context_summary import measures
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.hold_verify import RAW, parent
from scripts.retro_summary import ALL, FIELDS
from scripts.retro_verify import STABLE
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
        and set(receipt["maxima"]) == set(STABLE)
        and all(0 <= v < 0.0001 for v in receipt["maxima"].values())
        and receipt["checked"]
        == (len(inputs) - len(originals))
        * cfg["eval_size"]
        * COUNT
        * (3 + sum(EXTRA.values())),
        "Missing or changed ordinary forecasts",
    )


def process(name):
    proof = json.loads((OUT / f"{name}_check.json").read_text())
    validate(name, proof)
    cfg, values = read(name, FIELDS)
    old = name.replace("hold_", "retro_")
    earlier = {k: v for k, v in rows(OUT / old / "fits.csv") if k[1] in (*RAW, "end")}
    levels = {}
    trials = {}
    drift = 0
    for key, r in rows(OUT / name / "report/trials.csv"):
        task, model, seed = key
        v = values[key]
        src = parent(model, cfg["models"][model])
        trials[f"{task}/{seed}/{model}"] = r["trial"]
        require(
            v["params"] == values[task, src, seed]["params"]
            and v["train_s"] == 0
            and v["ms"] > 0
            and float(r["eval_s"]) > 0
            and int(r["peak_bytes"]) > 0,
            "Unexpected parameter or evaluation cost",
        )
        v["eval_s"] = float(r["eval_s"])
        v["peak_bytes"] = int(r["peak_bytes"])
        verify(v, "ridge_" + model)
        measures(v, False, ALL)
        for g, k in product(ALL, ("zero", "floor")):
            level = v[g + "_" + k]
            require(levels.setdefault((task, g, k), level) == level, "Mismatched panel")
        if model in (*RAW, "end"):
            ref = earlier.pop(key)
            drift = max(drift, max(abs(v[k] - float(ref[k])) for k in FIELDS.values()))
    require(
        not earlier and drift < 1e-6,
        "Controls differ from earlier pilot or confirmation",
    )
    require(
        len(trials) == len(values) and digest(trials) == proof["trials"],
        "Changed evaluation trials",
    )
    save(name, cfg, values)
    print(
        name,
        len(values),
        sum(v["passed"] for v in values.values()),
        "control drift",
        drift,
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["hold_pilot"]:
        process(name)
