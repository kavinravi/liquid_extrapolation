"""Apply pump-only maps to the two recorded sensors. No weight or rate fitting."""

import argparse
import csv
import json

import numpy as np

from contexts import COUNT
from harness.storage import require
from scripts.commission_controls import features
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT
from scripts.tank_maps import (
    GRIDS,
    PUMP,
    RANDOM,
    START,
    commands,
    eligible,
    linear_map,
    pump,
)
from src.pilot import ROOT
from study.run import file_hash

LOCAL = ROOT / "results/local"
INPUT = LOCAL / "inputs/tanks"
LEVELS = {
    "h1.csv": "8bcc8e870c19c9f54de122e65963fc52fe1fd23a95f6335a297a51d3d4daf81e",
    "h2.csv": "dff73ca67048dc031bc9f6834115ae759e7f73b217ff09aea04f0411e24a3925",
}
SOURCES = {
    "tank_pilot": "context_basis",
    "tank_a": "commission_a",
    "tank_b": "commission_b",
}
FIXED = ("persist", "trend", "integrate", "bank", "filters", "pool", "arx")
HORIZONS = np.array([5, 10, 15])
FOLDS = ("none", *(f"run{i + 1}" for i in range(10)), *(f"time{i}" for i in START))


def data():
    times, u = pump(INPUT / "U.csv")
    readings = []
    for name, sha in LEVELS.items():
        path = INPUT / name
        require(file_hash(path) == sha, "Unexpected response file")
        raw = np.loadtxt(path, skiprows=1, delimiter=",")
        require(
            raw.shape == (81, 11)
            and np.isfinite(raw).all()
            and np.array_equal(raw[:-1, 0], times)
            and abs(raw[-1, 0] - 320) < 0.002,
            "Bad timing or response",
        )
        readings.append(raw[:, 1:])
    h = np.stack(readings, -1)
    history = h[START[:, None] + np.arange(1 - COUNT, 1)].transpose(0, 2, 3, 1)
    future = h[START[:, None] + HORIZONS].transpose(0, 2, 3, 1)
    return u, history - history[..., -1:], future - history[..., -1:]


def arx(history, u):
    """Fit two previous levels and two settings plus an intercept, on the prefix only."""
    scale = history.std(-1, keepdims=True)
    z = (history - history.mean(-1, keepdims=True)) / np.where(scale > 0, scale, 1)
    x = np.broadcast_to(u[:, None, None, :], (*z.shape[:-1], u.shape[1]))
    design = np.stack(
        [
            np.ones_like(z[..., 2:]),
            z[..., 1:-1],
            z[..., :-2],
            x[..., 2:COUNT],
            x[..., 1 : COUNT - 1],
        ],
        -1,
    )
    xt = design.swapaxes(-2, -1)
    w = np.linalg.solve(
        xt @ design + 0.1 * np.diag([0, 1, 1, 1, 1]), xt @ z[..., 2:, None]
    )[..., 0]
    a, b = z[..., -2], z[..., -1]
    out = []
    for j in range(COUNT, COUNT + 15):
        a, b = (
            b,
            w[..., 0]
            + w[..., 1] * b
            + w[..., 2] * a
            + w[..., 3] * x[..., j]
            + w[..., 4] * x[..., j - 1],
        )
        if j + 1 - COUNT in HORIZONS:
            out.append(b - z[..., -1])
    return np.stack(out, -1) * scale


def bank(x):
    """Cumulative input, free drift and six driven and autonomous relaxation pairs."""
    u, _, width = x.transpose(2, 0, 1)
    dt = 4 * width
    time = dt.cumsum(1)
    scales = 2.0 ** np.arange(6)
    g = -np.expm1(-dt[..., None] / scales)
    state = np.zeros((len(x), len(scales)))
    r = []
    for j in range(x.shape[1]):
        state = state + g[:, j] * (u[:, j, None] - state)
        r.append(state)
    return np.concatenate(
        [
            time[..., None],
            (dt * u).cumsum(1)[..., None],
            np.exp(-time[..., None] / scales),
            np.stack(r, 1),
        ],
        -1,
    )


def predict(matrix, history):
    return np.einsum("...wti,wrsi->...wrst", matrix, history)


def references(u, history):
    t = np.arange(COUNT) - (COUNT - 1) / 2
    trend = ((history @ t) / (t @ t))[..., None] * HORIZONS
    out = {k: [] for k in FIXED}
    for grid in GRIDS:
        x = commands(u, grid)
        y = commands(u, "split")[..., 0].copy()
        if grid == "unchanged":
            y[:, COUNT:] = y[:, COUNT - 1 : COUNT]
        terms = bank(x)
        tables = {
            "integrate": terms[:, :, :2],
            "bank": terms,
            "filters": features(x, False).transpose(0, 2, 1),
            "pool": features(x, True).transpose(0, 2, 1),
        }
        for key, table in tables.items():
            if grid == "split":
                table = table[:, np.r_[0:COUNT, COUNT + 4 : COUNT + 15 : 5]]
            out[key].append(predict(linear_map(table), history))
        out["arx"].append(arx(history, y))
        out["trend"].append(trend)
        out["persist"].append(np.zeros_like(trend))
    return {k: np.stack(v) for k, v in out.items()}


def maps(name):
    folder = LOCAL / name
    trained = OUT / SOURCES[name]
    plan = json.loads((trained / "plan.json").read_text())
    cfg = plan["config"]
    records = dict(rows(trained / "report/trials.csv"))
    receipt = json.loads((folder / "receipt.json").read_text())
    path = folder / "maps.npy"
    require(
        receipt["sha256"] == file_hash(path)
        and receipt["study"] == plan["identity"]
        and receipt["pump"] == PUMP
        and receipt["source"] == file_hash(ROOT / "scripts/tank_maps.py")
        and receipt["grids"] == list(GRIDS),
        "Different transfer source",
    )
    array = np.load(path, allow_pickle=False)
    require(
        array.dtype == np.float64
        and array.shape == (len(receipt["records"]), 6, 11, 3, 12)
        and np.isfinite(array).all()
        and abs(array.sum(-1)).max() < 1e-10,
        "Unexpected map",
    )
    by_key = {}
    for r, values in zip(receipt["records"], array, strict=True):
        key = r["task"], r["model"], r["seed"]
        source = records[key]
        require(
            source["status"] == "ok"
            and source["attempt"] == "1"
            and source["trial"] == r["trial"]
            and r["qualified"] == (source["id_ok"] == "True")
            and (*key, r["trained"]) not in by_key,
            "Different training record",
        )
        by_key[*key, r["trained"]] = values, r["qualified"]
    expected = 0
    for seed in cfg["seeds"]:
        for model in eligible(cfg["models"]):
            for fitted in (True, False) if model in RANDOM else (True,):
                block = [by_key[t, model, seed, fitted] for t in cfg["tasks"]]
                expected += len(block)
                matrix = np.mean([x for x, _ in block], axis=0)
                yield (
                    seed,
                    model if fitted else "init_" + model,
                    int(all(g for _, g in block)),
                    matrix,
                )
    require(expected == len(by_key), "Additional transfer maps")


def metrics(pred, truth):
    require(
        pred.shape == (len(GRIDS), *truth.shape) and np.isfinite(pred).all(),
        "Invalid forecasts",
    )

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    scale = rms(truth)
    left, right = (rms(truth[:, :, i]) for i in range(2))
    last = rms(truth[..., -1])
    require(min(scale, left, right, last) > 0, "No measurable change")
    delta = pred[0] - truth
    a, b = rms(delta[:, :, 0]) / left, rms(delta[:, :, 1]) / right
    return {k: rms(p - truth) / scale for k, p in zip(GRIDS, pred, strict=True)} | dict(
        h1=a,
        h2=b,
        interaction=b - a,
        terminal=rms(delta[..., -1]) / last,
        floor=rms((truth[:, :, 0] - truth[:, :, 1]) / 2) / scale,
        swap=rms(pred[0][:, :, ::-1] - truth) / scale,
        movement=rms(pred[0] - pred[1]) / scale,
        command=rms(pred[0] - pred[-1]) / scale,
    )


def evaluate(u, h, y, name):
    ref = references(u, h)
    output = {}
    scores = []

    def score(seed, model, passed, p):
        key = f"{seed}_{model}"
        require(key not in output, "Repeated transfer")
        output[key] = p
        for k in FOLDS:
            x, target = p, y
            if k.startswith("run"):
                j = int(k[3:]) - 1
                x, target = np.delete(p, j, 2), np.delete(y, j, 1)
            if k.startswith("time"):
                mask = START != int(k[4:])
                x, target = p[:, mask], y[mask]
            scores.append(
                dict(
                    seed=seed, model=model, passed=passed, omit=k, **metrics(x, target)
                )
            )

    for model, p in ref.items():
        score(0, model, 1, p)
    for s, m, g, v in maps(name):
        score(s, m, g, predict(v, h))
    return scores, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=SOURCES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    name = args.name
    scores, output = evaluate(*data(), name)
    dest = OUT / f"{name}.csv"
    path = LOCAL / name / "predictions.npz"
    if args.record:
        require(not dest.exists(), "Keep prior measurements")
        with path.open("xb") as stream:
            np.savez(stream, **output)
        write_csv(dest, scores)
    with dest.open() as stream:
        require(
            list(csv.DictReader(stream))
            == [{k: str(v) for k, v in r.items()} for r in scores],
            "Different scores",
        )
    with np.load(path, allow_pickle=False) as previous:
        require(set(previous) == set(output), "Missing predictions")
        for k, v in output.items():
            np.testing.assert_array_equal(previous[k], v, strict=True)
    print(name, len(output), len(scores), file_hash(dest))


if __name__ == "__main__":
    main()
