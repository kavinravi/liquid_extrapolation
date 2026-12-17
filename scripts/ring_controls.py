"""Causal physical and tree controls for the sinusoid-to-modulation pilot."""

import argparse
from importlib.metadata import version
from time import perf_counter

import numpy as np

from harness.storage import require
from rings.data import N, SAMPLES, groups, metrics, records, testing, traces
from scripts.compare import write_csv
from scripts.flux_controls import operators
from scripts.sweep_summary import OUT
from src.pilot import ROOT

RIDGE = ("static", "slope", "stop", "dahl", "lag", "bank")
TREES = "boost"
SCORES = ("rmse", "floor", "zero", "mae", "work", "dense", "sampling", "negative")


def features(b, dt):
    """Use T and s. Each column is available when its corresponding sample arrives."""
    b, dt = [np.tile(v, (1, 2)) for v in (b, dt)]
    db = np.diff(b, axis=1, prepend=b[:, :1])[:, N:]
    # Rescale the MagNet operators to radii .005–1.6 T and lags 20–2,560 microseconds.
    memory = operators(0.1 * b, 50000 * dt)[:, N:]
    stop, dahl, lag = np.split(memory, [12, 24], axis=2)
    q = b[:, N:, None]
    step = dt[:, N:, None]
    velocity = db[..., None] / (step * 500)
    static = (q / 1.4) ** np.arange(1, 18, 2)
    sign = np.sign(velocity)
    dynamic = np.concatenate((sign, sign * np.sqrt(abs(velocity)), velocity), axis=2)
    slope = np.concatenate([static, dynamic, dynamic * q**2, dynamic * q**4], axis=2)

    def extended(x):
        return np.concatenate((x, x * q**2), axis=2)

    parts = {"stop": extended(stop), "dahl": extended(dahl), "lag": extended(lag)}
    bank = np.concatenate((slope, *parts.values()), axis=2)
    return {
        "static": static,
        "slope": slope,
        **{k: np.concatenate((slope, v), axis=2) for k, v in parts.items()},
        "bank": bank,
        TREES: np.concatenate((bank, db[..., None], step), axis=2),
    }


def fit(data, ids):
    from sklearn.ensemble import HistGradientBoostingRegressor

    require(
        version("scikit-learn") == "1.7.1",
        "Use scikit-learn 1.7.1 for the tree replication",
    )
    gram = {k: 0 for k in RIDGE}
    rhs = gram.copy()
    points = []
    goals = []
    for i in ids:
        b, h, dt = traces(data, np.full(SAMPLES, i), np.arange(SAMPLES))
        design = features(b, dt)
        for k in RIDGE:
            a = design[k].reshape(h.size, -1)
            gram[k] += a.T @ a
            rhs[k] += a.T @ h.ravel()
        points.append(design[TREES][:, ::8].reshape(-1, design[TREES].shape[-1]))
        goals.append(h[:, ::8].ravel())
    weights = {}
    for k, g in gram.items():
        weights[k] = np.linalg.solve(
            g + 1e-3 * np.diag(np.maximum(np.diag(g), 1e-12)), rhs[k]
        )
    tree = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=159003,
    )
    a, y = np.vstack(points), np.concatenate(goals)
    tree.fit(a, y)
    weights["boost_mse"] = np.array(
        [np.mean((v - y) ** 2) for v in tree.staged_predict(a)]
    )
    return weights, tree


def predict(b, dt, weights, tree):
    maps = features(b, dt)
    x = maps.pop(TREES)
    result = {k: v @ weights[k] for k, v in maps.items()}
    result[TREES] = tree.predict(x.reshape(b.size, -1)).reshape(b.shape)
    return result


def evaluate(data, partition, record):
    started = perf_counter()
    weights, tree = fit(data, partition["train"])
    elapsed = perf_counter() - started
    arrays = dict(weights)
    means = []
    cases = []
    for key, g in partition.items():
        if key == "train":
            continue
        ids, phase = testing(g, len(g))
        b, h, dt = traces(data, ids, phase)
        start = perf_counter()
        predictions = predict(b, dt, weights, tree)
        elapsed_pred = perf_counter() - start
        arrays["target_" + key] = h
        arrays["ids_" + key] = ids
        for k, p in predictions.items():
            arrays[k + "_" + key] = p
            score = metrics(b, h, p, data["area"][ids])
            means.append(
                dict(model=k, split=key, n=len(g), **{j: score[j] for j in SCORES})
            )
            for j, i in enumerate(g):
                cases.append(
                    dict(
                        model=k,
                        split=key,
                        index=j,
                        name=data["names"][i],
                        **{s: score[f"{s}_{j}"] for s in ("rmse", "work", "dense")},
                    )
                )
        arrays[key + "_seconds"] = np.array(elapsed_pred)
    arrays["train_seconds"] = np.array(elapsed)
    passed = {
        r["model"]: int(r["rmse"] < 0.5 * r["zero"])
        for r in means
        if r["split"] == "id"
    }
    for r in means:
        r["passed"] = passed[r["model"]]
        r["cross"] = int(r["passed"] and r["floor"] - r["rmse"] >= 1e-5)
    require(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite control")
    if record:
        with record.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    return means, cases, arrays


def run(record):
    archive = ROOT / "results/local/ring_pilot_controls.npz"
    means, cases, arrays = evaluate(records(), groups(), archive if record else None)
    with np.load(archive, allow_pickle=False) as saved:
        require(set(arrays) == set(saved.files), "Unmatched controls")
        for k, v in arrays.items():
            if k.endswith("_seconds"):
                require(float(saved[k]) > 0, "Missing control time")
            else:
                np.testing.assert_array_equal(v, saved[k])
    write_csv(OUT / "ring_controls.csv", means)
    write_csv(OUT / "ring_control_cases.csv", cases)
    print(len(means), len(cases), len(arrays))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--record", action="store_true")
    run(cli.parse_args().record)
