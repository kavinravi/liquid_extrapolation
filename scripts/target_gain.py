"""Estimate a changed sensor gain from unlabelled histories preceding a new query."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import expit

from harness.storage import require
from scripts import clock_experiment as ce
from scripts import clock_holdout as hold
from scripts import signed_reference as ref
from scripts.compare import write_csv
from scripts.feature_scores import grid
from scripts.sweep_summary import OUT
from signed import G
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from surfaces import field, readings, system

COUNTS = (1, 4, 8, 16, 64, 256)
SEEDS = hold.SEEDS[:96]
LEVELS = np.linspace(-1, 1, 17)
ENDS = ("base", "minus", "plus")
ESTIMATES = ("blocks", "pairs", "likelihood")
CONTROLS = ("half", "joint", "two", "given")
N = 16384


def moments(z, r):
    n = z.shape[-1]
    k = n // 3
    require(k > 0 and r >= 0, "Invalid timing")
    d = np.exp(-r / n)
    c = (d ** np.arange(k)).mean() * (d ** np.arange(1, k + 1)).mean()
    blocks = z[..., :k].mean(-1) * z[..., k : 2 * k].mean(-1) * n / c
    lag = np.arange(1, n)
    norm = (n - lag) @ (d ** (2 * lag))
    hist = lfilter([d], [1, -d], z[..., :-1], axis=-1)
    pairs = (z[..., 1:] * hist).sum(-1) * (n / norm)
    return blocks, pairs


def invert(value, q, mass, n):
    def diff(b):
        return ((mass * q) @ np.tanh(q * np.exp(b) / np.sqrt(n))) ** 2 * n - value

    if diff(-1) >= 0:
        return -1.0
    if diff(1) <= 0:
        return 1.0
    return brentq(diff, -1, 1)


def profile(z, gains, r):
    # Conditions by independent records by time. Use the same grid in every condition.
    n = z.shape[-1]
    scale = np.exp(gains)[None, :, None] / np.sqrt(n)
    stream = ((v[:, None] * scale).reshape(-1, v.shape[-1]) for v in z.transpose(2, 0, 1))
    _, log = ce.forward(stream, np.full(z.shape[0] * len(gains), r), n, True)
    return log.reshape(z.shape[0], len(gains), z.shape[1])


def peak(likelihood):
    j = np.argmax(likelihood)
    if 0 < j < len(LEVELS) - 1:
        a, b, c = likelihood[j - 1 : j + 2]
        if (delta := a + c - 2 * b) < 0:
            return LEVELS[j] + (LEVELS[j + 1] - LEVELS[j]) * np.clip(
                (a - c) / (2 * delta), -0.5, 0.5
            )
    return LEVELS[j]


def measure(x, w):
    return np.stack([ref.field(pair.T, w) for pair in x.transpose(1, 0, 2)])


def lower_bound(old, raw):
    # Under either true endpoint, update equal prior odds, then add the query evidence.
    ll = raw["true_profile"]
    incoming = ll[:, 1] - ll[:, 0]
    log = old["density"][1:].reshape(2, 2, -1)
    post = old["posterior"][1:].reshape(2, 2, -1)
    delta = post[:, 1] - post[:, 0]
    shifts = np.stack([incoming[:, :m].sum(1) for m in (0, *COUNTS)])
    odds = shifts[..., None] + log[:, 1] - log[:, 0]
    raw["prob"] = expit(odds)
    raw["bayes"] = expit(-abs(odds)) * expit(abs(odds)) * delta**2
    np.testing.assert_allclose(raw["bayes"][0], old["bayes"], atol=5e-14)
    return raw["bayes"].mean((1, 2))


def experiment(seed, old, previous):
    shape, rate, p = system(seed)
    np.testing.assert_array_equal(shape, old["shape"])
    np.testing.assert_array_equal([rate, p], [old["rate"], old["power"]])
    truth = ce.gains(p, ce.L)[:3]
    key, labels = old["training"]
    r = ce.rate_fit(labels)
    w = old["weights"]
    np.testing.assert_array_equal(w, old["fit"][-1, 2:-2])
    x = old["base"][1:3].reshape(2, -1).T
    w0, _, _ = ref.likelihood([(ref.basis(x), (key * labels).ravel())], 0, True)
    np.testing.assert_allclose(w, w0, atol=2e-12, rtol=2e-12)
    d = np.random.default_rng([39041, seed]).random((4, max(COUNTS), N))
    d[1:3] = 2 * d[1:3] - 1
    phi = G * field(shape, *d[1:3])
    data = [readings(1 / N, rate, d[0], d[3], np.exp(b) * phi / np.sqrt(N)) for b in truth]
    keys = np.stack([k for k, _ in data])
    for _, s in data:
        np.testing.assert_array_equal(s, data[0][1])
    raw = dict(draws=d, keys=keys, sign=data[0][1])
    raw["true_profile"] = profile(keys[1:] * phi, truth[1:], rate)
    bound = lower_bound(old, raw)
    floor = [dict(seed=seed, m=m, risk=b) for m, b in zip((0, *COUNTS), bound, strict=True)]

    z = keys * measure(d[1:3], w)
    raw["blocks"], raw["pairs"] = moments(z, r)
    raw["likelihood"] = profile(z, LEVELS, r)
    nodes, mass, _ = grid("wave", 64)
    q = ref.field(nodes.numpy(), w)
    forecast = []
    for j, world in enumerate(ENDS):
        for m in COUNTS:
            for name in ESTIMATES:
                if name == "likelihood":
                    v = peak(raw[name][j, :, :m].sum(-1))
                else:
                    v = invert(raw[name][j, :m].mean(), q, mass, N)
                forecast.append((j, name, m, v))
        forecast.append((j, "half", 0, 0.0))
    raw["plans"] = np.array([[j, m, b] for j, _, m, b in forecast])
    z = old["test_keys"] * measure(old["test"][1:3], w)
    ix = raw["plans"][:, 0].astype(int)
    scales = np.exp(raw["plans"][:, 2:]) / np.sqrt(N)
    stream = (v[ix] * scales for v in z.transpose(2, 0, 1))
    raw["predictions"], _ = ce.forward(stream, np.full(len(ix), r), N)
    targets = old["posterior"][[0, 1, 4]]
    terminal = old["test_sign"][:, -1]
    rows = []

    def record(j, name, m, b, y):
        rows.append(
            dict(
                seed=seed,
                world=ENDS[j],
                m=m,
                model=name,
                truth=truth[j],
                estimate=np.mean(b),
                gain_mse=np.mean((np.asarray(b) - truth[j]) ** 2),
                boundary=np.mean(np.abs(b) >= 1),
                mse=np.mean((y - targets[j]) ** 2),
                sign_mse=np.mean((y - terminal) ** 2),
            )
        )

    for plan, y in zip(forecast, raw["predictions"], strict=True):
        record(*plan, y)
    for j in range(3):
        for name in CONTROLS[1:]:
            ids = [
                i
                for i, row in enumerate(previous)
                if row["model"] == name and int(row["target"]) == j
            ]
            pred = old["predictions"][ids]
            b = [float(previous[i]["estimate"]) for i in ids]
            require(len(ids) == (1 if j == 0 else 2), "Incomplete controls")
            if name != "two":
                np.testing.assert_array_equal(pred[0], pred[-1])
            record(j, name, 0, b, pred)
            np.testing.assert_allclose(
                rows[-1]["mse"],
                np.mean([float(previous[i]["mse"]) for i in ids]),
                atol=2e-14,
                rtol=2e-14,
            )
    require(
        len(rows) == 66 and np.isfinite([r["mse"] for r in rows]).all(),
        "Nonfinite or missing record",
    )
    return rows, floor, raw


def summarize(rows, floors):
    index = {(r["model"], r["m"], r["world"], r["seed"]): r for r in rows}
    values = {(r["m"], r["seed"]): r["risk"] for r in floors}
    require(
        len(index) == len(rows) == len(SEEDS) * 66 and len(values) == len(floors) == len(SEEDS) * 7,
        "Missing or repeated results",
    )
    out = []
    for m in (0, *COUNTS):
        out.append(
            dict(
                m=m,
                world="opposite",
                model="floor",
                control="",
                **ce.interval([values[m, s] for s in SEEDS]),
            )
        )
    for m in COUNTS:
        for label, worlds in [*((w, [w]) for w in ENDS), ("opposite", ENDS[1:]), ("all", ENDS)]:
            data = {}
            for name in (*ESTIMATES, *CONTROLS):
                dat = np.array(
                    [
                        [
                            [
                                index[name, m if name in ESTIMATES else 0, w, s][k]
                                for k in ("mse", "sign_mse", "gain_mse", "boundary")
                            ]
                            for s in SEEDS
                        ]
                        for w in worlds
                    ]
                ).mean(0)
                data[name] = dat[:, 0]
                if name in ESTIMATES or m == COUNTS[0]:
                    out.append(
                        dict(
                            m=m if name in ESTIMATES else 0,
                            world=label,
                            model=name,
                            control="",
                            **ce.interval(data[name]),
                            sign_mse=dat[:, 1].mean(),
                            gain_mse=dat[:, 2].mean(),
                            boundary=dat[:, 3].mean(),
                        )
                    )
            for name, x in data.items():
                if name != "likelihood":
                    out.append(
                        dict(
                            m=m,
                            world=label,
                            model="likelihood",
                            control=name,
                            **ce.interval(x - data["likelihood"]),
                        )
                    )
    return out


def run():
    configure()
    source = OUT / "clock_holdout"
    files = json.loads((source / "manifest.json").read_text())["files"]
    require(file_hash(source / "scores.csv") == files["scores.csv"], "Changed comparison data")
    with (source / "scores.csv").open() as f:
        previous = list(csv.DictReader(f))
    root = ROOT / "results/local"
    folder = root / "target_gain/raw"
    folder.mkdir(parents=True)
    rows, bounds, hashes = [], [], {}
    for seed in SEEDS:
        f = root / f"clock_holdout/raw/{seed}.npz"
        require(file_hash(f) == files["raw/" + f.name], "Bad inputs")
        with np.load(f) as data:
            old = {
                k: data[k]
                for k in (
                    "shape",
                    "rate",
                    "power",
                    "training",
                    "base",
                    "weights",
                    "fit",
                    "test",
                    "test_keys",
                    "test_sign",
                    "predictions",
                    "posterior",
                    "density",
                    "bayes",
                )
            }
        scores, floors, raw = experiment(seed, old, [r for r in previous if int(r["seed"]) == seed])
        rows.extend(scores)
        bounds.extend(floors)
        with (folder / f.name).open("xb") as handle:
            np.savez(handle, **raw)
        hashes["raw/" + f.name] = file_hash(folder / f.name)
        print(seed, len(rows), flush=True)
    dest = OUT / "target_gain"
    dest.mkdir()
    for name, values in (
        ("scores", rows),
        ("bounds", bounds),
        ("intervals", summarize(rows, bounds)),
    ):
        path = dest / f"{name}.csv"
        write_csv(path, values)
        hashes[path.name] = file_hash(path)
    inputs = (
        "notes/target_gain.md",
        "results/sweeps/clock_holdout/manifest.json",
        "scripts/clock_holdout.py",
        "scripts/clock_experiment.py",
        "scripts/signed_reference.py",
        "scripts/feature_scores.py",
        "surfaces/__init__.py",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in inputs},
            files=hashes,
        ),
    )


if __name__ == "__main__":
    run()
