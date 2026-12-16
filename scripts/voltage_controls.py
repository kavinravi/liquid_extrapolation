"""Ridge and short-history update controls for the held-out cell experiment."""

import argparse
import csv

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from voltages import COUNT, META, PART, encode, examples, records, scores
from voltages.response import FEATURES, TIMES, changes

PENALTIES = (1e-7, 1e-5, 1e-3, 1e-2, 0.1)
LOCAL = (0.01, 0.1, 1.0, 10.0)


def slope(u, v):
    return (u * v).sum(1) / (0.1 + (u**2).sum(1))


def design(x):
    x = x.double()
    h = x[:, 0, :META].reshape(-1, COUNT, 4)
    f = changes(h, x[..., META:], x.new_tensor(TIMES)).numpy()
    u, level, v, _ = h.numpy().transpose(2, 0, 1)
    b = level[:, -1]
    jump = slope(np.diff(u), np.diff(v))
    shift = slope(u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True))
    z = np.stack(
        (np.ones_like(b), b, b * b, jump, shift, v.std(1), v[:, -1] - v[:, 0]), 1
    )
    a = (z[:, None, :, None] * f[:, :, None, :]).reshape(*f.shape[:2], -1)
    return f, a, jump


def fit(templates, data):
    _, code, v = data
    gram = rhs = 0
    for t in range(12, 105, 4):
        ends = np.broadcast_to(t + 4 * np.arange(5), (len(code), 5))
        x, y = encode(templates, v, code, ends)
        _, a, _ = design(x)
        a = a.reshape(-1, a.shape[2])
        gram += a.T @ a
        rhs += a.T @ y.numpy().ravel()
    n = len(code) * 24 * 4
    require(gram.shape == (7 * FEATURES,) * 2, "Invalid response design")
    return {
        (k, p): np.linalg.solve(gram[:k, :k] + n * p * np.eye(k), rhs[:k])
        for k in (FEATURES, len(gram))
        for p in PENALTIES
    }


def forecasts(x, weights):
    f, a, jump = design(x)
    yield "persist", 0.0, 0.0, np.zeros(f.shape[:2])
    yield "jump", 0.0, 0.0, f[..., 0] * jump[:, None]
    h = x[:, 0, :META].double().reshape(-1, COUNT, 4)
    r = changes(h[:, :1].expand_as(h), h[:, 1:, [0, 1, 3]], h.new_tensor(TIMES)).numpy()
    y = (h[:, 1:, 2:3] - h[:, :1, 2:3]).numpy()
    gram = r.transpose(0, 2, 1) @ r
    rhs = r.transpose(0, 2, 1) @ y
    for p in PENALTIES:
        w = weights[FEATURES, p]
        yield "shared", p, 0.0, f @ w
        for q in LOCAL:
            updated = np.linalg.solve(gram + q * np.eye(FEATURES), rhs + q * w[:, None])
            yield "refit", p, q, (f @ updated)[..., 0]
        yield "interactions", p, 0.0, a @ weights[a.shape[-1], p]


def compare(key, templates, groups, weights):
    data = groups[PART[key]]
    x, y = examples(templates, data, key)
    arrays = {"targets": y.numpy()}
    cells = arrays["cell"] = np.repeat(data[0], 4)
    rows = []
    for i, (name, p, q, pred) in enumerate(forecasts(x, weights)):
        require(np.isfinite(pred).all(), "Invalid forecast")
        arrays[f"prediction_{i}"] = pred
        stats = scores(pred[..., None], y.numpy(), cells)
        rows.append(dict(grid=key, model=name, ridge=p, local=q, index=i, **stats))
    require(len(rows) == 32, "Unexpected control count")
    return rows, arrays


def selected(rows):
    return min(rows, key=lambda r: float(r["rmse"]))["index"]


def main(test, record):
    label = "test" if test else "validation"
    out = OUT / f"voltage_controls_{label}.csv"
    folder = ROOT / "results/local" / ("voltage_controls_" + label)
    templates, groups = records()
    weights = fit(templates, groups["train"])
    if test:
        with (OUT / "voltage_controls_validation.csv").open() as f:
            validation = list(csv.DictReader(f))
        winner = int(selected(validation))
        require(
            len(validation) == 32
            and [i for i, r in enumerate(validation) if r["chosen"] == "1"] == [winner],
            "Invalid validation selection",
        )
    if record:
        require(not out.exists(), "Keep earlier results")
        folder.mkdir()
    output = []
    for key in list(PART)[1:] if test else ["id"]:
        rows, arrays = compare(key, templates, groups, weights)
        if not test:
            winner = selected(rows)
        for row in rows:
            row["chosen"] = int(row["index"] == winner)
        output.extend(rows)
        print(
            key,
            winner,
            rows[winner]["model"],
            round(rows[winner]["rmse"], 5),
            flush=True,
        )
        arrays.update({f"weight_{k}_{p}": w for (k, p), w in weights.items()})
        path = folder / (key + ".npz")
        if record:
            with path.open("xb") as f:
                np.savez(f, **arrays)
        else:
            with np.load(path, allow_pickle=False) as archive:
                require(set(arrays) == set(archive), "Missing predictions")
                for k, a in arrays.items():
                    np.testing.assert_array_equal(a, archive[k])
    if test:
        for i in (0, 64):
            for a, b in zip(output[i : i + 32], output[i + 32 : i + 64], strict=True):
                require(abs(a["rmse"] - b["rmse"]) < 1e-8, "Dependence on subdivision")
    if record:
        write_csv(out, output)
    else:
        with out.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in output],
                "Changed scores",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--record", action="store_true")
    main(**vars(parser.parse_args()))
