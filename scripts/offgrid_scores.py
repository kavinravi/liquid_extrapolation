"""Compare alternate hidden states for the internal calls of 240 frozen checkpoints."""

import csv
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fractional import installed
from harness import build_model
from harness.storage import open_bank
from offgrid import RULES, Intervals
from scripts import fractional_contrasts as test
from scripts.alias_scores import rms
from scripts.compare import write_csv
from scripts.fractional_scores import summarize
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

PARENT = "fractional_replication"
DEST = OUT / "offgrid"
MODELS = ("gru", "liquid", "point_gru", "point_liquid", "affine")


def comparisons():
    for model in ("gru", "liquid"):
        for a, b in (("newton2", "staged2"), ("newton4", "staged4"), ("staged2", "staged4")):
            yield "internal", (model, a), (model, b)


def analyze():
    config = json.loads((OUT / PARENT / "report/study.json").read_text())["config"]
    with (
        (DEST / "scores.csv").open() as f,
        patch.object(test, "comparisons", comparisons),
        patch.object(test, "TWO_STEPS", RULES),
    ):
        rows = test.decode(csv.DictReader(f))
        if len(rows) != 240 * len(RULES) * len(test.SPLITS):
            raise ValueError("Incomplete grid")
        contrasts, pairs = test.contrasts(rows, config["tasks"], config["seeds"], set())
    assert len(contrasts) == 24 and len(pairs) == 288
    write_csv(DEST / "contrasts.csv", contrasts)
    write_csv(DEST / "pairs.csv", pairs)
    print(len(rows), "scores,", sum(r["passes"] for r in contrasts), "of 24 pass")


def score(net, data, size, original, prior):
    unit = net.cell
    for rule in RULES:
        net.cell = Intervals(unit, rule).eval()
        for split, (x, y) in data.items():
            net.cell.calls = 0
            start = time.perf_counter()
            pred = torch.cat([net(z) for z in x.split(size)]).numpy()
            elapsed = time.perf_counter() - start
            if split == "id":
                np.testing.assert_array_equal(pred, original[split])
            if rule == "newton2":
                np.testing.assert_array_equal(pred, prior["quadratic_" + split])
            error = pred - y.double().numpy()
            finite = bool(np.isfinite(error).all())
            repeated = (
                rms(pred.astype(float) - prior["repeated"][:, 1::2])
                if split == "double" and finite
                else None
            )
            yield (
                rule,
                split,
                pred,
                dict(
                    id_change=0.0,
                    finite=finite,
                    rmse=rms(error) if finite else None,
                    peak=float(np.abs(pred).max()) if finite else None,
                    terminal=rms(error[:, -1]) if finite else None,
                    double_diff=repeated,
                    calls=net.cell.calls,
                    commands=x.shape[0] * x.shape[1],
                    seconds=elapsed,
                ),
            )
    net.cell = unit


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed(PARENT)
    prior_manifest = OUT / (PARENT + "_scores") / "manifest.json"
    prior = json.loads(prior_manifest.read_text())
    if previous or prior["study"] != meta["identity"]:
        raise ValueError("Study or attempt changed")
    cfg = meta["config"]
    raw = ROOT / "results/local/offgrid/raw"
    raw.mkdir(parents=True, exist_ok=False)
    DEST.mkdir(exist_ok=True)
    rows = []
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            rec = records[f"{task}/{seed}/gru"]
            data = open_bank(root, {k: v for k, v in rec["data"].items() if k != "train"})
            for model in MODELS:
                key = f"{task}/{seed}/{model}"
                record = records[key]
                fit = root / "trials" / key / "attempt-001"
                name = f"{task}-{seed}-{model}.npz"
                baseline = root.parent / (PARENT + "_scores") / "raw" / name
                if file_hash(baseline) != prior["files"]["raw/" + name]:
                    raise ValueError("Changed comparison input")
                net = build_model(task, cfg["models"][model], cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
                )
                pred = {}
                with np.load(fit / "predictions.npz") as original, np.load(baseline) as cached:
                    for rule, split, result, scores in score(
                        net, data, cfg["eval_batch"], original, cached
                    ):
                        pred[rule + "_" + split] = result
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                model=model,
                                rule=rule,
                                split=split,
                                qualified=record["id_ok"],
                                **scores,
                            )
                        )
                np.savez_compressed(raw / name, **pred)
            print(task, seed, flush=True)
    write_csv(DEST / "scores.csv", rows)
    write_csv(DEST / "summary.csv", summarize(rows))
    analyze()
    paths = [
        Path(__file__),
        ROOT / "notes/offgrid_protocol.md",
        prior_manifest,
        *(ROOT / "offgrid").glob("*.py"),
        *(
            ROOT / f"scripts/{n}.py"
            for n in ("fractional_contrasts", "fractional_scores", "resumed_study", "alias_scores")
        ),
    ]
    write_json(
        DEST / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(OUT / PARENT / "replay.json"),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            files={p.name: file_hash(p) for p in DEST.glob("*.csv")}
            | {"raw/" + p.name: file_hash(p) for p in raw.glob("*.npz")},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
