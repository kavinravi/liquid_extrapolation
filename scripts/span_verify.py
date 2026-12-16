"""Verify all assignments, unchanged short outputs and timing samples on ML2."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
from unittest.mock import patch

from harness.plan import load_config
from harness.storage import require
from scripts import hold_verify
from scripts.retro_verify import record
from spans import SOURCES, installed, treatments
from study.run import file_hash

RAW = tuple("ridge_" + m for m in SOURCES)


def parent(model, spec):
    if model in RAW:
        return model
    x = spec["kwargs"]
    settings = x["source"], x["clock"], x["method"]
    require(
        spec["factory"] == "spans:Span"
        and settings in treatments()
        and model == "_".join(settings),
        "Unexpected variant",
    )
    return "ridge_" + x["source"]


def verify(cfg, folder):
    for model, spec in cfg["models"].items():
        original = parent(model, spec)
        if original != model:
            require(
                spec["kwargs"]["spec"] == cfg["models"][original]["kwargs"]["spec"],
                "Mismatched original encoder",
            )
    with patch.multiple(hold_verify, STABLE=("id",), parent=parent):
        result = hold_verify.verify(cfg, folder)
    result["timing_checker"] = file_hash(Path(__file__))
    if folder is None:
        return result
    samples = 0
    for t in cfg["tasks"]:
        for s in cfg["seeds"]:
            for m in cfg["models"]:
                r, _ = record(folder, result["identity"], f"{t}/{s}/{m}")
                modes = ["long", "fine"] if m in RAW else ["long"]
                for phase in modes:
                    xs = r[phase + "_timings"]
                    require(
                        len(xs) == 25
                        and all(isfinite(x) and x > 0 for x in xs)
                        and r[phase + "_ms"] == median(xs)
                        and r[phase + "_flops"] > 0,
                        "Missing long input timing",
                    )
                    samples += len(xs)
    return result | {"samples": samples}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("study")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    with installed():
        plan = load_config("configs/" + args.study + ".json")
        print(
            json.dumps(
                verify(plan, Path("../sweeps") / args.study if args.verify else None)
            )
        )
