"""Direct response-curve regression using only the initial vector and the two settings."""

import argparse
import json
import numpy as np
from scipy.spatial.distance import cdist

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from transients import records


def kernel(x, v, kind):
    if kind == "quadratic":
        i, j = np.triu_indices(x.shape[1])
        x = np.column_stack([x, x[:, i] * x[:, j]])
        v = np.column_stack([v, v[:, i] * v[:, j]])
    if kind == "radial":
        d = cdist(x, x, "sqeuclidean")
        h = np.median(d[d > 0])
        a, b = np.exp(-d / h), np.exp(-cdist(v, x, "sqeuclidean") / h)
    else:
        require(kind in ("linear", "quadratic"), "Unknown regression")
        a, b = x @ x.T, v @ x.T
    s = np.diag(a).mean()
    center = a.mean(0)
    a = (a - center) / s
    b = (b - center) / s
    return a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)


def responses(x, truth, initial):
    n = len(truth)
    y = (truth - initial[:n, None, :]).reshape(n, -1)
    base = initial[n:, None, :]
    yield "persist", 0.0, np.zeros(1), np.broadcast_to(base, (len(base), 6, 16))
    mean = y.mean(0)
    yield "mean", 0.0, mean, base + mean.reshape(6, 16)
    std = x[:n].std(0)
    z = (x - x[:n].mean(0)) / np.where(std > 0, std, 1)
    for kind in ("linear", "quadratic", "radial"):
        a, b = kernel(z[:n], z[n:], kind)
        for factor in (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0):
            w = np.linalg.solve(a + n * factor * np.eye(n), y - mean)
            yield kind, factor, w, base + (b @ w + mean).reshape(-1, 6, 16)


def compare(mix, counts, data, test=False):
    n, v, m = counts
    end = n + v + m if test else n + v
    y, u, _ = data
    y = y[:end].astype(float)
    initial = y[:, 0]
    x = np.column_stack([initial, u[:end].reshape(end, -1)])
    truth = y[:, 36::12]
    table = []
    arrays = {}
    for i, (kind, factor, w, pred) in enumerate(responses(x, truth[:n], initial)):
        arrays[f"w_{i}"] = w
        arrays[f"p_{i}"] = pred
        err = float(np.sqrt(np.mean((pred[:v] - truth[n : n + v]) ** 2)))
        require(np.isfinite(err), "Invalid forecast")
        table.append(
            dict(mix=mix, index=i, model=kind, ridge=factor, validation=err, selected=0)
        )
    require(len(table) == 20, "Wrong response grid")
    chosen = min(table, key=lambda r: r["validation"])
    chosen["selected"] = 1
    if test:
        for i in dict.fromkeys([0, chosen["index"]]):
            mse = np.mean((arrays[f"p_{i}"][v:] - truth[n + v :]) ** 2, axis=(1, 2))
            table[i]["test"] = float(mse.mean() ** 0.5)
            for j, g in enumerate(np.array_split(mse, 8)):
                table[i][f"group{j}"] = float(g.mean() ** 0.5)
    return table, arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    label = "test" if args.test else "validation"
    output = OUT / f"array_response_{label}.csv"
    root = ROOT / "results/local" / ("response_" + label)
    val = ROOT / "results/local/response_validation/choice.json"
    root.mkdir()
    table = []
    for mix in ("co", "methane"):
        rows, arrays = compare(mix, *records(mix), test=args.test)
        with (root / (mix + ".npz")).open("xb") as f:
            np.savez(f, **arrays)
        table += rows
    winners = {r["mix"]: r["index"] for r in table if r["selected"]}
    if args.test:
        require(json.loads(val.read_text()) == winners, "Changed baseline selection")
    else:
        val.write_text(json.dumps(winners, indent=2) + "\n")
    write_csv(output, table)
    print(winners)
