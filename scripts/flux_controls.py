"""History-only controls and causal hysteresis regressions on identical MagNet windows."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from flux import NAMES, assess, installed
from flux.data import META, PAST, RATIO, scales, read
from harness import TASKS
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash

RADIUS = np.geomspace(0.0005, 0.16, 12)
LAGS = np.geomspace(1, 128, 8)
GRIDS = (
    "id",
    "coarse",
    "loop",
    "coarse_linear",
    "loop_linear",
    "coarse_measured",
    "loop_measured",
)
FIXED = ("persist", "slope", "tangent")
FITS = ("point", "stop", "dahl", "bank")
TREES = "boost"
CONTROLS = (*FIXED, *FITS, "adapt", TREES)
PILOT_SEED = 131167


def operators(b, dt):
    """Parallel clipped displacement, smooth reversal and filtered speed states."""
    q = z = np.zeros((len(b), len(RADIUS)))
    v = np.zeros((len(b), len(LAGS)))
    result = []
    for change, step in zip(np.diff(b, axis=1, prepend=b[:, :1]).T, dt.T, strict=True):
        move = change[:, None] / RADIUS
        q = np.clip(q + move, -1, 1)
        z = z - np.expm1(-abs(move)) * (np.sign(move) - z)
        v = v - np.expm1(-step[:, None] / LAGS) * (
            change[:, None] / step[:, None] / 0.001 - v
        )
        result.append(np.concatenate((q, z, v), 1))
    return np.stack(result, 1)


def design(x):
    """Build every regressor before providing any targets."""
    x = x.astype(float)
    known, h = np.split(x[:, 0, :META], 2, axis=1)
    lag, temp, slope, path, d, _ = x[..., META:].transpose(2, 0, 1)
    b = np.concatenate((known, path), 1)
    dt = np.concatenate((np.broadcast_to(lag[:, :1], known.shape), d), 1)
    v = np.diff(b, axis=1, prepend=b[:, :1]) / dt / 0.001
    history = h - h[:, -1:]
    db = known - known[:, -1:]
    weight = 0.005**2
    tangent = ((db * history).sum(1, keepdims=True) + weight * slope[:, :1]) / (
        (db * db).sum(1, keepdims=True) + weight
    )
    c = path - known[:, -1:]
    baseline = dict(persist=np.zeros_like(c), slope=c * slope, tangent=c * tangent)
    basis = np.stack(
        (b / 0.1, (b / 0.1) ** 2, (b / 0.1) ** 3, v, np.sign(v), abs(v) * v), -1
    )
    pre = PAST + 1
    current = v[:, pre:]
    point = np.stack(
        np.broadcast_arrays(
            np.ones_like(path),
            path,
            path**2,
            path**3,
            known[:, -1:],
            h[:, -1:],
            temp,
            c,
            c**2,
            c**3,
            c * h[:, -1:],
            c * temp,
            current,
            v[:, PAST:pre],
            current - v[:, PAST:pre],
            current * path,
            current * temp,
            np.sign(current),
            np.sign(v[:, PAST:pre]),
            np.log(d),
            np.log(d) * c,
        ),
        -1,
    )
    phi = operators(b, dt)
    full = np.concatenate((basis, phi), -1)
    full -= full[:, PAST:pre].copy()
    k = len(RADIUS)
    stop, dahl = np.split(
        phi[:, pre:, : 2 * k] - phi[:, PAST:pre, : 2 * k], [k], axis=2
    )
    basic = full[:, pre:, :3]
    maps = dict(
        point=point,
        stop=np.concatenate((basic, stop), -1),
        dahl=np.concatenate((basic, dahl), -1),
        bank=np.concatenate((full[:, pre:], temp[..., None] * full[:, pre:]), -1),
    )
    past = np.concatenate((full[:, :PAST], temp[:, :1, None] * full[:, :PAST]), -1)
    return baseline, maps, past, history[:, :PAST]


def tree_features(baseline, maps):
    y = maps["bank"]
    return np.concatenate(
        (
            maps["point"],
            baseline["tangent"][..., None],
            y[..., 6:30:3],
            y[..., 30:38:2],
        ),
        -1,
    )


def fit(x, y):
    from sklearn.ensemble import HistGradientBoostingRegressor

    gram = {k: 0 for k in FITS}
    rhs = gram.copy()
    points = []
    goals = []
    rng = np.random.default_rng(300127)
    for i in range(0, len(x), 1024):
        sl = slice(i, i + 1024)
        baseline, maps, _, _ = design(x[sl])
        residual = y[sl, :, 0].astype(float) - baseline["slope"]
        for name, f in maps.items():
            a = f.reshape(-1, f.shape[-1])
            gram[name] += a.T @ a
            rhs[name] += a.T @ residual.ravel()
        ix = np.arange(len(residual)), rng.integers(0, residual.shape[1], len(residual))
        points.append(tree_features(baseline, maps)[ix])
        goals.append(residual[ix])
    params = {}
    for name, g in gram.items():
        norms = np.maximum(np.diag(g), 1e-12)
        params[name] = np.linalg.solve(g + 1e-3 * np.diag(norms), rhs[name])
    params["variance"] = np.maximum(np.diag(gram["bank"]) / y.size, 1e-10)
    tree = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=300128,
    )
    a, b = np.vstack(points), np.concatenate(goals)
    tree.fit(a, b)
    params["boost_target"] = b
    params["boost_loss"] = np.array(
        [np.mean((value - b) ** 2) for value in tree.staged_predict(a)]
    )
    return params, tree


def predict(x, params, tree):
    pred, maps, past, history = design(x)
    for name, f in maps.items():
        pred[name] = pred["slope"] + f @ params[name]
    # Refit the regression on the eight known changes, keeping the training fit as prior.
    prior = params["bank"]
    b = x[:, 0, : PAST + 1].astype(float)
    residual = (
        history
        - x[:, 0, META + 2 : META + 3] * (b[:, :PAST] - b[:, -1:])
        - past @ prior
    )
    scaled = past.transpose(0, 2, 1) / params["variance"][None, :, None]
    dual = np.linalg.solve(
        past @ scaled + len(prior) * 0.10 * np.eye(PAST), residual[..., None]
    )
    pred["adapt"] = pred["bank"] + (maps["bank"] @ (scaled @ dual))[..., 0]
    a = tree_features(pred, maps)
    pred[TREES] = pred["slope"] + tree.predict(a.reshape(-1, a.shape[-1])).reshape(
        a.shape[:2]
    )
    require(
        tuple(pred) == CONTROLS and all(np.isfinite(v).all() for v in pred.values()),
        "Invalid forecasts",
    )
    return pred


def run(name, record):
    band, material = NAMES[name]
    with installed():
        bank = TASKS[name].batches(PILOT_SEED, 256, 65536)
    scale, _ = scales(read(material), band)
    x, y = bank.pop("train")
    start = time.perf_counter()
    params, tree = fit(x.numpy(), y.numpy())
    duration = time.perf_counter() - start
    arrays = {**params, "train_input": x.numpy(), "train_target": y.numpy()}
    rows = []
    for grid in GRIDS:
        inputs, truth = (v.numpy() for v in bank[grid])
        stride = RATIO if grid.endswith(("_linear", "_measured")) else 1
        y = truth[:, stride - 1 :: stride]
        require(
            np.array_equal(y, bank[grid.split("_")[0]][1].numpy()), "Wrong endpoints"
        )
        arrays[grid + "_input"] = inputs
        arrays[grid + "_target"] = truth
        for model, p in predict(inputs, params, tree).items():
            arrays[f"{grid}_{model}"] = p
            s = assess(p[:, stride - 1 :: stride, None], y)
            rows.append(dict(task=name, grid=grid, model=model, scale=scale, **s))
    out = OUT / "private" / (name + "_controls.npz")
    if record:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            np.savez(stream, **arrays)
    with np.load(out, allow_pickle=False) as saved:
        require(tuple(saved) == tuple(arrays), "Control panel differs")
        for key, a in arrays.items():
            np.testing.assert_array_equal(saved[key], a, strict=True)
    return rows, dict(task=name, seconds=duration, sha256=file_hash(out))


def main(pilot, record):
    rows = []
    trials = []
    for name, (_, material) in NAMES.items():
        if (material == "3C92") != pilot:
            continue
        data, timing = run(name, record)
        rows.extend(data)
        trials.append(timing)
        print(timing, flush=True)
    out = OUT / ("flux_pilot_controls" if pilot else "flux_controls")
    meta = out.with_suffix(".json")
    hashes = {
        p: file_hash(Path(p))
        for p in (
            "flux/data.py",
            "flux/__init__.py",
            "scripts/flux_controls.py",
            "results/sweeps/flux_split.csv",
        )
    }
    receipt = dict(
        inputs=hashes,
        trials=trials,
        versions={k: version(k) for k in ("numpy", "scikit-learn", "duckdb")},
    )
    if record:
        with meta.open("x") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
    saved = json.loads(meta.read_text())
    for orig, check in zip(saved["trials"], trials, strict=True):
        require(orig["seconds"] > 0, "Missing control timer")
        check["seconds"] = orig["seconds"]
    require(receipt == saved, "Control receipt mismatch")
    write_csv(out.with_suffix(".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "confirmation"))
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    main(a.group == "pilot", a.record)
