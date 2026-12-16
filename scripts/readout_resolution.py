"""Check convergence of averaging persistent speeds on the longest blind trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

import readouts as r
from harness.storage import require
from scripts import readout_fit as f, readout_paths as paths
from scripts.endpoint_study import Archive
from scripts.readout_deploy import NAME, SEEDS, SPLITS, TITLE, study
from scripts.readout_scores import decompose
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

ORDERS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)


def reference(x, theta, alpha, speeds):
    fixed = theta.copy()
    fixed[0, 2:] = 0
    results = []
    for v in speeds:
        fixed[0, 1] = v
        results.append(f.forecast(x, fixed, np.eye(2), alpha[:2], "one")[1])
    return np.stack(results, axis=1)


def run(replay):
    arch = Archive("readout_resolution", replay)
    sources = [
        Path(__file__),
        Path(paths.__file__),
        Path(f.__file__),
        Path(r.__file__),
        ROOT / "notes/readout_resolution.md",
        ROOT / "scripts/readout_deploy.py",
    ]
    rows = []
    for seed in SEEDS:

        def load(parent, stem):
            folder = Path(parent) / str(seed)
            p = OUT / folder / "manifest.json"
            sources.append(p)
            path = study.LOCAL / folder / "raw" / (stem + ".npz")
            meta = json.loads(p.read_text())
            require(
                meta["seed"] == seed and file_hash(path) == meta["files"]["raw/" + path.name],
                "Changed predictions",
            )
            return np.load(path)

        with load(NAME, "readouts_blindp_project_3") as f0, load(TITLE, "uncertainty") as prior:
            theta, alpha = f0["theta"], f0["sensor"]
            for k in SPLITS:
                x = r.generate(seed, k, 256)
                actual = np.stack(
                    [
                        r.simulate(x, r.system(seed, "blind" + sign))[1].astype("f").astype(float)
                        for sign in ("p", "m")
                    ]
                )
                trace, predictions = {}, {}
                for n in ORDERS:
                    v, w = paths.rule(n)
                    forecast = paths.paths(x, theta, alpha, v)
                    pred = forecast @ w
                    trace[f"components_{n}"] = forecast
                    trace[f"average_{n}"] = pred
                    predictions[n] = pred
                    if n in (8, 24):
                        np.testing.assert_array_equal(pred, prior[f"{k}_prior_{n}"], strict=True)
                        np.testing.assert_array_equal(
                            forecast, prior[f"{k}_values_{n}"], strict=True
                        )
                    if n == 48:
                        check = reference(x, theta, alpha, v)
                        np.testing.assert_allclose(forecast, check, atol=2e-12, rtol=0)
                        trace["reference"] = check
                trace["truth"] = actual
                for n, pred in predictions.items():
                    delta = pred - predictions[ORDERS[-1]]
                    mse, floor, excess = decompose(actual, np.stack([pred, pred]), True)
                    rows.append(
                        dict(
                            seed=seed,
                            split=k,
                            order=n,
                            peak=np.max(abs(delta)),
                            error=np.mean(delta**2),
                            mse=mse,
                            floor=floor,
                            excess=excess,
                        )
                    )
                arch.save(f"{seed}_{k}", **trace)
        print(seed, len(rows), flush=True)
    require(len(rows) == len(SEEDS) * len(SPLITS) * len(ORDERS), "Missing outputs")
    arch.finish(dict(scores=rows), sources, orders=list(ORDERS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
