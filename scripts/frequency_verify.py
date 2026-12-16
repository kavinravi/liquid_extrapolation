"""Cross-check saved measurements, terminal scores and a trajectory per cell in log odds."""

import csv
import json

import numpy as np

from harness.storage import require
from scripts.frequency_replication import NAME, OUT, ROOT, SEEDS, file_hash, fp


def verify(data, n, rows):
    sign, key, mu, target, pred, curves = (
        data[f"{k}_{n}"] for k in ("sign", "key", "mu", "target", "pred", "curves")
    )
    # CSV order is law, design, model. Saved tensors start with design, law.
    pred = pred.swapaxes(0, 1)
    truth, design, model = np.indices(pred.shape[:-1]).reshape(3, -1)
    choice = data["picks"][design, truth, model]
    require(len(rows) == len(truth) and all(int(row["n"]) == n for row in rows), "Length mismatch")
    for k, x in (("law", truth), ("choice", choice)):
        np.testing.assert_array_equal([int(r[k]) for r in rows], x)
    for k, x in (("design", np.array(fp.DESIGNS)[design]), ("model", np.array(fp.MODELS)[model])):
        np.testing.assert_array_equal([r[k] for r in rows], x)
    for k, labels in (("mse", target), ("sign_mse", np.broadcast_to(sign[:, -1], target.shape))):
        error = (pred.reshape(len(rows), -1) - labels[truth]) ** 2
        np.testing.assert_allclose(error.mean(1), [float(r[k]) for r in rows], rtol=1e-13)

    x = data[f"draw_{n}"][1, 0]
    grid = np.linspace(0, 1, curves.shape[-1])
    fitted = curves[design, truth, choice]
    evidence = np.array([np.interp(abs(x), grid, v) * np.sign(x) for v in fitted])
    exact = np.concatenate([key[truth, 0] * evidence, key[:, 0] * mu[:, 0]])
    rates = np.r_[np.full(len(rows), data["rate"]), np.full(len(fp.LAWS), data["law"][-1])]
    memory = np.exp(-rates / n)
    state = 0.0
    for update in np.arctanh(exact).T:
        state = np.tanh(np.arctanh(memory * state) + update)
    saved = np.r_[pred[..., 0].ravel(), target[:, 0]]
    gap = max(abs(state - saved))
    require(gap < 1e-10, "Log odds discrepancy")
    return gap


def run():
    out = OUT / NAME
    files = json.loads((out / "manifest.json").read_text())["files"]
    require(file_hash(out / "scores.csv") == files["scores.csv"], "Changed scores")
    gap = 0
    count = len(fp.DESIGNS) * len(fp.LAWS) * len(fp.MODELS)
    with (out / "scores.csv").open() as f:
        table = csv.DictReader(f)
        for seed in SEEDS:
            path = ROOT / "results/local" / NAME / "raw" / f"{seed}.npz"
            require(file_hash(path) == files["raw/" + path.name], "Changed inputs")
            with np.load(path, allow_pickle=False) as data:
                for n in fp.LENGTHS:
                    rows = [next(table) for _ in range(count)]
                    require(all(int(r["seed"]) == seed for r in rows), "Missing seed")
                    gap = max(gap, verify(data, n, rows))
            print(seed, gap, flush=True)
        require(next(table, None) is None, "Unexpected score")


if __name__ == "__main__":
    run()
