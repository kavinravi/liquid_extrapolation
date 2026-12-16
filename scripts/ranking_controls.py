"""Reference forecasts from prefix-only LCBench data. No terminal outcomes here."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from harness.storage import require
from ranking import FOLDS, PREFIX, TRAIN, TEST, checkpoints, read_prefix
from scripts.learning_data import DATASETS
from study.run import file_hash

CONTROL = (
    "hold",
    "peak",
    "last_two",
    "mean",
    "line",
    "logtime",
    "inverse",
    "least_squares",
    "nearest",
    "histogram",
)
SHAPE = (DATASETS, len(TEST))


def fixed(x):
    """Extrapolate from four grid points to the tenth in the same units."""
    yield x[:, -1]
    yield x.max(-1)
    yield x[:, -2:].mean(-1)
    yield x.mean(-1)
    t = np.array([1, 2, 3, 4, 10], float)
    for u in (t, np.log(t), 1 / t):
        c = u[:-1].mean()
        z = u[:-1] - c
        yield x.mean(-1) + ((x - x[:, :1]) @ z) * (u[-1] - c) / (z @ z)


def features(x):
    return np.column_stack((x, np.diff(x, axis=1)))


def fit(a, k):
    from sklearn.ensemble import HistGradientBoostingRegressor

    train = a[np.ix_(FOLDS[k], TRAIN)].reshape(-1, 20)
    design = [checkpoints(train, d) for d in (1, 2)]
    x, y = (np.concatenate(p) for p in zip(*design, strict=True))
    gain = y[:, -1] - x[:, -1]
    q, _ = checkpoints(a[np.ix_(FOLDS[1 - k], TEST)].reshape(-1, 20), 5)

    # With an intercept, differences already lie in the span of the four levels.
    def intercept(z):
        return np.column_stack((np.ones(len(z)), z))

    coef = np.linalg.lstsq(intercept(x), gain, rcond=None)[0]
    yield q[:, -1] + intercept(q) @ coef
    u, v = features(x), features(q)
    _, ix = cKDTree(u).query(v, k=64, workers=1)
    yield q[:, -1] + gain[ix].mean(1)
    reg = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=967503,
    )
    yield q[:, -1] + reg.fit(u, gain).predict(v)


def predictions(a):
    x, _ = checkpoints(a[:, TEST].reshape(-1, 20), 5)
    out = {m: v.reshape(SHAPE) for m, v in zip(CONTROL[:7], fixed(x), strict=True)}
    for k in range(2):
        for m, v in zip(CONTROL[7:], fit(a, k), strict=True):
            if k == 0:
                out[m] = np.full(SHAPE, np.nan)
            out[m][FOLDS[1 - k]] = v.reshape(-1, len(TEST))
    require(
        tuple(out) == CONTROL and all(np.isfinite(y).all() for y in out.values()),
        "Incomplete forecasts",
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    out = predictions(read_prefix(args.prefix))
    f = args.directory / "controls.npz"
    receipt = f.with_suffix(".json")
    if args.record:
        args.directory.mkdir()
        with f.open("xb") as stream:
            np.savez(stream, **out)
    meta = dict(
        prefix=PREFIX,
        source=file_hash(Path(__file__)),
        forecasts=file_hash(f),
        packages={p: version(p) for p in ("numpy", "scipy", "scikit-learn")},
    )
    if args.record:
        with receipt.open("x") as stream:
            json.dump(meta, stream, indent=2)
            stream.write("\n")
    require(json.loads(receipt.read_text()) == meta, "Changed controls")
    with np.load(f, allow_pickle=False) as saved:
        require(tuple(saved) == CONTROL, "Bad control panel")
        for m, y in out.items():
            np.testing.assert_array_equal(saved[m], y, strict=True)
    print(len(out), SHAPE, file_hash(receipt))


if __name__ == "__main__":
    main()
