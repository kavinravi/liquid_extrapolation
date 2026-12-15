"""Two deterministic finite impulse response controls and split audit on the real data."""

import argparse
import os
import numpy as np
import torch
from pathlib import Path
from extension.measured import (
    NAMES,
    SHA,
    features,
    load_arrays,
    reference_fit,
    regressors,
    split_windows,
    summarize,
)
from study.run import write_json, file_hash


def measure(archive, out):
    torch.set_num_threads(1)
    a = load_arrays(archive)
    batches = split_windows(a, 0, 1, 992)
    y = {k: batches[k][1].numpy() for k in NAMES}
    u = a[:, :, 512:, 0].double()
    u = u - u.mean(-1, keepdim=True)
    u = u / u.norm(dim=-1, keepdim=True)
    correlations = (u[:3, :16].reshape(48, -1) @ u[:, 16:].reshape(20, -1).T).abs()
    report = {"source": SHA, "max_abs_train_test_correlation": float(correlations.max())}
    if correlations.max() > 0.99:
        raise RuntimeError("Check for a duplicated phase")
    out.mkdir(exist_ok=False, parents=True)
    arrays = {}
    for degree in (1, 3):
        w = reference_fit(a, degree)
        predictions = {}
        arrays[f"weights_{degree}"] = w.numpy()
        for name in NAMES:
            x, target = regressors(batches[name])
            prediction = (features(x, degree) @ w).numpy().reshape(-1, 32, 1)
            arrays[f"tail_{name}_{degree}"] = prediction
            score = np.sqrt(((prediction.reshape(-1, 1) - target.numpy()) ** 2).mean())
            scores = summarize(
                {name: np.pad(prediction, ((0, 0), (32, 0), (0, 0)))}, {name: y[name]}
            )[name]
            np.testing.assert_allclose(score, scores["rmse"])
            del scores["full"]
            predictions[name] = scores
        report[f"degree_{degree}"] = predictions
    np.savez(out / "reference.npz", **arrays)
    report["predictions_sha256"] = file_hash(out / "reference.npz")
    write_json(out / "reference.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    measure(os.environ["PARWH_ZIP"], args.out)
