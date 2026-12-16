"""Apply physical candidate models to each combined calibration record in isolation."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np

from blends import GRIDS, READOUTS, installed, summary
from contexts import COUNT, META, NOISE, KINDS
from harness import TASKS
from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.context_controls import candidates
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

CONTROL = ("dictionary", "filters", "moments")
SINGLE = ("id", "mild", "longer", "equal", "uneven")


def weights(table, measured, method, total=1.0):
    """Columns of table.T are response functions on the calibration path."""
    if method == "dictionary":
        rms = ((table - measured[:, None, :]) ** 2).mean(2)
        return np.eye(table.shape[1])[rms.argmin(1)]
    require(method in ("moments", "filters"), "Invalid control")
    prior = method == "moments"
    if prior:
        center = table.mean(1, keepdims=True)
        table = table - center
        measured = measured - total * center[:, 0]
    size = table.shape[1]
    gram = table.transpose(0, 2, 1) @ table / size
    diag = NOISE**2 if prior else 0.001
    solve = np.linalg.solve(gram + diag * np.eye(table.shape[-1]), measured[..., None])
    coef = (table @ solve)[..., 0]
    if prior:
        # The output table will be uncentered.
        coef = coef - coef.mean(1, keepdims=True) + total
    return coef / size


def forecasts(kind, inputs, method):
    family = kind if method == "moments" else "dictionary"
    history = inputs["id"][:, 0, :META].reshape(-1, COUNT, 4).astype(float)
    table = candidates(family, history[..., [0, 1, 3]])
    pred, fit = {}, {}
    for grid in GRIDS:
        c = inputs[grid][:, 0, :META].reshape(-1, COUNT, 4).astype(float)
        require(
            np.array_equal(history[..., [0, 1, 3]], c[..., [0, 1, 3]]),
            "Changed calibration commands",
        )
        label = "id" if grid in SINGLE else grid
        if label not in fit:
            total = sum(READOUTS.get(grid, (1, 0)))
            fit[label] = weights(table, c[..., 2], method, total)
        else:
            require(np.array_equal(history, c), "Changed calibration on a shared grid")
        u = inputs[grid][..., META:]
        if grid in SINGLE:
            query = candidates(family, u)
            if grid == "longer":
                longer = query
        else:
            require(np.array_equal(u, inputs["longer"][..., META:]), "Changed commands")
            query = longer
        pred[grid] = np.einsum("nk,nkt->nt", fit[label], query)[..., None]
    for k in ("equal", "uneven"):
        np.testing.assert_allclose(
            pred[k][:, 1::2], pred["longer"], rtol=3e-6, atol=4e-7
        )
    require(all(np.isfinite(p).all() for p in pred.values()), "Nonfinite forecast")
    return pred | {"weights_" + k: w for k, w in fit.items()}


def run(cfg, dest):
    require(
        cfg["case_seed"] is None and cfg["tasks"] == ["blend_" + k for k in KINDS],
        "Wrong calibration bank",
    )
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            data = TASKS[task].batches(seed, cfg["eval_size"])
            inputs = {k: x.numpy() for k, (x, _) in data.items()}
            targets = {k: y.numpy() for k, (_, y) in data.items()}
            for method in CONTROL:
                start = time.perf_counter()
                result = forecasts(task.split("_")[1], inputs, method)
                elapsed = time.perf_counter() - start
                if dest:
                    with (dest / f"{task}_{seed}_{method}.npz").open("xb") as f:
                        np.savez(f, **result, seconds=elapsed)
                h = hashlib.sha256()
                for v in result.values():
                    h.update(v.tobytes())
                stats = summary(result, targets)
                record = dict(task=task, seed=seed, model=method, sha256=h.hexdigest())
                for k, metrics in stats.items():
                    record.update({f"{k}_{field}": v for field, v in metrics.items()})
                yield record
        print(task, time.strftime("%H:%M:%S", time.gmtime()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    key = args.config.stem + "_controls"
    out = OUT / (key + ".csv")
    dest = ROOT / "results/local" / key if args.record else None
    if dest:
        require(not out.exists(), "Keep original controls")
        dest.mkdir()
    with installed():
        rows = list(run(load_config(args.config), dest))
    if dest:
        write_csv(out, rows)
    else:
        with out.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in rows],
                "Changed physical predictors",
            )
    print(key, len(rows), file_hash(out))


if __name__ == "__main__":
    main()
