"""Forecast individual and differential measurements with the identical sensor history."""

import argparse
import csv

import numpy as np

from differentials import GRIDS, installed, summary
from harness import TASKS
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from scripts.voltage_controls import PENALTIES, slope
from src.pilot import ROOT
from voltages import COUNT, META, encode, records
from voltages.response import FEATURES, TIMES, changes

RIDGES = (1e-5, 1e-3, 0.01, 0.1, 1, 10)


def features(x):
    x = x.double()
    h = x[:, 0, :META].reshape(-1, COUNT, 4)
    times = h.new_tensor(TIMES)
    b = changes(h, x[..., META:], times).numpy()
    a = changes(h[:, :1].expand_as(h), h[:, 1:, [0, 1, 3]], times).numpy()
    y = h[..., 2:3].numpy()
    r = y[:, 1:] - y[:, :1]
    return a, b, r


def centered(a, r):
    def center(x):
        z = np.concatenate((np.zeros_like(x[:, :1]), x), 1)
        return z - z.mean(1, keepdims=True)

    c, d = center(a), center(r)
    return c.transpose(0, 2, 1) @ c, c.transpose(0, 2, 1) @ d


def design(b, rhs):
    return (b[..., None] * rhs[:, None, None, :, 0]).reshape(len(b), b.shape[1], -1)


def fit(u, data):
    _, code, v = data
    gram = rhs = 0
    for t in range(12, 105, 4):
        times = np.broadcast_to(t + 4 * np.arange(5), (len(v), 5))
        x, y = encode(u, v, code, times)
        a, b, r = features(x)
        z = design(b, centered(a, r)[1])
        design_all = np.concatenate((b, z), -1).reshape(-1, FEATURES + FEATURES**2)
        gram += design_all.T @ design_all
        rhs += design_all.T @ y.numpy().ravel()
    n = len(v) * 24 * 4

    def solve(g, h, p):
        return np.linalg.solve(g + n * p * np.eye(len(g)), h)

    weights = {"shared": solve(gram[:FEATURES, :FEATURES], rhs[:FEATURES], 0.001)}
    for p in PENALTIES:
        weights[f"bilinear_{p}"] = solve(gram[FEATURES:, FEATURES:], rhs[FEATURES:], p)
    return weights


def predict(x, weights, rapid=False):
    a, b, r = features(x)
    w = weights["shared"]
    h = x[:, 0, :META].double().numpy().reshape(-1, COUNT, 4)
    jump = slope(np.diff(h[..., 0]), np.diff(h[..., 2]))
    p = a @ w
    beta = (p * r[..., 0]).sum(1) / (0.001 + (p * p).sum(1))
    adapt = w[:, None] * beta[:, None, None]
    result = {"jump": b[..., 0:1] * jump[:, None, None], "amplitude": b @ adapt}
    gram, rhs = centered(a, r)
    for label, prior in (("local", 0), ("scale", adapt)):
        for q in RIDGES:
            est = np.linalg.solve(gram + q * np.eye(FEATURES), rhs + q * prior)
            result[f"{label}_{q}"] = b @ est
    z = design(b, rhs)
    for p in PENALTIES:
        k = f"bilinear_{p}"
        result[k] = (z @ weights[k])[..., None]
    at = a.transpose(0, 2, 1)
    result["refit"] = b @ np.linalg.solve(
        at @ a + 0.1 * np.eye(FEATURES), at @ r + 0.1 * w[:, None]
    )
    result["persist"] = np.zeros_like(result["jump"])
    if rapid:
        result["mirror"] = h[:, 0:1, 2:3] - h[:, [2, 5, 7, 11], 2:3]
    require(
        len(result) == 21 + rapid
        and all(np.isfinite(v).all() for v in result.values()),
        "Invalid controls",
    )
    return result


def choose(rows):
    candidates = [r for r in rows if r["model"] not in ("persist", "refit")]
    require(
        len(candidates) == len(set(r["model"] for r in candidates)) == 19
        and all(r["grid"] == "id" for r in rows),
        "Invalid validation table",
    )
    return min(candidates, key=lambda r: float(r["rmse"]))["model"]


def run(test, record):
    label = "test" if test else "validation"
    dest = OUT / f"gap_controls_{label}.csv"
    folder = ROOT / f"results/local/gap_controls_{label}"
    if record:
        require(not dest.exists(), "Previous scores exist")
        folder.mkdir()
    if test:
        with (OUT / "gap_controls_validation.csv").open() as f:
            valid = list(csv.DictReader(f))
        selected = choose(valid)
        require(
            [r["model"] for r in valid if int(r["chosen"])] == [selected],
            "Wrong linear control",
        )
    u, groups = records()
    weights = fit(u, groups["train"])
    with installed():
        bank = TASKS["gap_transfer" if test else "gap_cal"].batches(0, 20760)
    truth = {k: y.numpy() for k, (_, y) in bank.items()}
    results = []
    for key in GRIDS if test else ("id",):
        grids = (key, "gap_" + key) if test else ("id",)
        raw = {k: predict(bank[k][0], weights, key == "rapid") for k in grids}
        arrays = weights | {f"truth_{k}": truth[k] for k in grids}
        for m in raw[key]:
            values = {k: raw[k][m] for k in grids}
            arrays.update({f"{m}_{k}": v for k, v in values.items()})
            if test:
                # The task summary always includes the validation grid.
                values["id"] = np.zeros_like(truth["id"])
            scores = summary(values, {k: truth[k] for k in values})
            for k in grids:
                if k.startswith("gap_") and m != "refit":
                    require(
                        scores[k]["discrepancy"] < 0.001,
                        "Inconsistent linear forecasts",
                    )
                results.append(dict(grid=k, model=m, **scores[k]))
        path = folder / f"{key}.npz"
        if record:
            with path.open("xb") as f:
                np.savez(f, **arrays)
        else:
            with np.load(path, allow_pickle=False) as old:
                require(set(old) == set(arrays), "Changed predictors")
                for k, v in arrays.items():
                    np.testing.assert_array_equal(v, old[k])
    if not test:
        selected = choose(results)
    fields = dict.fromkeys((k for r in results for k in r), "")
    rows = [fields | r | {"chosen": int(r["model"] == selected)} for r in results]
    if record:
        write_csv(dest, rows)
    else:
        with dest.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in rows],
                "Score mismatch",
            )
    print(
        label,
        selected,
        len(rows),
        [(r["grid"], r["rmse"]) for r in rows if r["chosen"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--record", action="store_true")
    run(**vars(parser.parse_args()))
