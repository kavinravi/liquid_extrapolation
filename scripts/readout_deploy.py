"""Replay the unchanged physical cell with the estimated coefficients, and mix whole paths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import readouts as r
from harness import TASKS
from harness.storage import require
from scripts import readout_paths as paths
from scripts import readout_study as study
from scripts.readout_replication import NAME, PARENT, SEEDS
from scripts.readout_scores import SPLITS, decompose
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

TITLE = "readout_paths"
CELLS = ("double", "shear2", "shear1", "euler", "held")


def score(p, y):
    errors = {k: np.sqrt(np.mean((p[k] - y[k]) ** 2)) for k in SPLITS}
    require(all(np.isfinite(v) for v in errors.values()), "Nonfinite prediction")
    return errors | dict(
        consistency=np.sqrt(np.mean((p["mixed"] - p["fine"]) ** 2)),
        id_ok=bool(errors["id"] < 0.5 * np.sqrt(np.mean(y["id"] ** 2))),
    )


@torch.inference_mode()
def predict(task, x, theta, alpha, saved):
    for name in CELLS:
        double = name == "double"
        dtype = torch.float64 if double else torch.float32
        cell = paths.insert(TASKS[task], theta, alpha, "shear2" if double else name, dtype)
        trace = {k: v.numpy() for k, v in cell.state_dict().items()}
        out = {}
        for k in SPLITS:
            pred = cell(torch.as_tensor(x[k], dtype=dtype)).numpy()
            require(not pred[:, :-1].any(), "Invalid mask")
            trace[k] = pred[:, -1, 0]
            out[k] = trace[k].astype(float)
            if double:
                np.testing.assert_allclose(out[k], saved[k], rtol=0, atol=2e-10)
        yield name, out, trace


def alternatives(x, theta, alpha):
    out, raw = {}, {}
    for k in SPLITS:
        values, components = paths.forecasts(x[k], theta, alpha)
        for name, v in values.items():
            out.setdefault(name, {})[k] = v
        raw.update({f"{k}_{n}": v for n, v in (values | components).items()})
    for n in (8, 24):
        raw[f"speeds_{n}"], raw[f"weights_{n}"] = paths.rule(n)
    return out, raw


def run(seed, replay):
    prior = OUT / NAME / str(seed)
    source = prior / "manifest.json"
    meta = json.loads(source.read_text())
    with r.installed():
        identity, keys, x, y = study.observations(PARENT, seed)
    require(
        identity == meta["study"]
        and keys == meta["keys"]
        and seed == meta["seed"]
        and file_hash(prior / "scores.csv") == meta["files"]["scores.csv"],
        "Wrong records",
    )
    with (prior / "scores.csv").open() as f:
        data = [
            row for row in csv.DictReader(f) if row["method"] == "project" and row["step"] == "3"
        ]
    arch = study.Archive(f"{TITLE}/{seed}", replay)
    scores, cases, targets, diagnostics = [], [], [], []
    with r.installed():
        for j, (task, row) in enumerate(zip(keys, data, strict=True)):
            require(
                row["task"] == task
                and row["train_key"] == keys[task]["train"]
                and json.loads(row["axes"]) == [[1, 0], [0, 1]],
                "Unexpected estimation family",
            )
            local = study.LOCAL / NAME / str(seed) / "raw" / (task + "_project_3.npz")
            require(file_hash(local) == meta["files"]["raw/" + local.name], "Changed weights")
            truth = {k: y[k][:, j] for k in SPLITS}
            unseen = (int(row["rank_a"]), int(row["rank_b"])) == (1, 6)
            require(unseen or (int(row["rank_a"]), int(row["rank_b"])) == (6, 6), "Unstudied rank")
            fitted = {}
            with np.load(local) as save:
                theta = save["theta"]
                alpha = save["sensor"]
                np.testing.assert_array_equal(theta, json.loads(row["theta"]))
                np.testing.assert_array_equal(alpha, json.loads(row["coef"]))
                for name, p, trace in predict(task, x, theta, alpha, save):
                    arch.save(task + "_" + name, **trace)
                    fitted[name] = p
                    scores.append(
                        dict(seed=seed, task=task, method=name, train_key=row["train_key"])
                        | score(p, truth)
                    )
            if unseen:
                if not cases:
                    mixture, trace = alternatives(x, theta, alpha)
                    arch.save("uncertainty", **trace)
                    for k in SPLITS:
                        error = mixture["prior_8"][k] - mixture["prior_24"][k]
                        diagnostics.append(
                            dict(
                                seed=seed,
                                split=k,
                                peak=np.abs(error).max(),
                                rms=np.sqrt(np.mean(error**2)),
                            )
                        )
                    coefficients = theta, alpha
                np.testing.assert_array_equal(theta, coefficients[0], strict=True)
                np.testing.assert_array_equal(alpha, coefficients[1], strict=True)
                cases.append(fitted | mixture)
                targets.append(truth)
    require(len(cases) == 2 and len(scores) == 50, "Unexpected number of blind worlds or models")
    risks = []
    for method in cases[0]:
        consistency = score(cases[0][method], targets[0])["consistency"]
        for k in SPLITS:
            actual = np.stack([t[k] for t in targets])
            forecast = np.stack([p[method][k] for p in cases])
            mse, floor, excess = decompose(actual, forecast, True)
            risks.append(
                dict(
                    seed=seed,
                    method=method,
                    split=k,
                    mse=mse,
                    floor=floor,
                    excess=excess,
                    consistency=consistency,
                )
            )
    arch.finish(
        dict(scores=scores, risks=risks, quadrature=diagnostics),
        [
            Path(__file__),
            Path(paths.__file__),
            Path(r.models.__file__),
            Path(r.__file__),
            Path(study.__file__),
            source,
            ROOT / "scripts/readout_scores.py",
            ROOT / "notes/readout_paths.md",
        ],
        study=identity,
        seed=seed,
    )
    print(seed, len(scores), len(risks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    opts = parser.parse_args()
    configure()
    for seed in SEEDS:
        run(seed, opts.replay)
