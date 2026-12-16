"""Predict the winner of two partially observed LCBench runs with frozen weights."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from early import SCALE, SLOPE, installed
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from scripts.compare import write_csv
from scripts.early_controls import BLOCKS, EXAMPLES, train
from scripts.learning_data import ARCHIVE, close, gaps, pairs, read
from study.run import configure, file_hash

SOURCES = ("learning_transfer", "learning_data", "early_controls", "crossover")
INIT = ("liquid_const_odd", "swiglu_odd", "liquid_odd", "gru_odd")
NUMERIC = ("nearest", "least_squares")
FIXED = ("hold", "linear", "logtime", "inverse", "past")
PANELS = ("all", "close", "rest")
METRICS = ("error", "loss", "changed", "ties", "flip_miss", "stable_miss")


def inputs(gap):
    """Represent two readings as first level and following increment, in fractions."""
    x = np.stack((gap[..., 0], gap[..., 1] - gap[..., 0]), -1)
    return np.stack((x, -x), -2) * (SCALE / 100)


def neural(net, x, batch=1024):
    flat = x.reshape(-1, 2)
    features = torch.empty((len(flat), 2, 3), dtype=torch.float64)
    features[:, :, 0] = torch.as_tensor(flat)
    features[:, :, 1] = torch.tensor([0.0, 1.0], dtype=torch.float64)
    features[:, 0, 2] = 0.2

    def forecast(duration):
        features[:, 1, 2] = duration - 0.2
        return (
            torch.cat([net(b)[:, -1] for b in features.split(batch)])
            .numpy()
            .reshape(x.shape)
        )

    early = forecast(0.4)
    direct = forecast(0.8)[..., 0]
    projected = early[..., 0] + 0.4 * early[..., 1] / SLOPE
    return {"project": projected, "direct": direct}, {"level_slope": early}


def numerical(seed, x):
    with installed():
        bank = TASKS["early_test"].batches(seed, 4, EXAMPLES)
    fits = {t: v for t, *v in train(bank)}
    coeff, tree, y, k = fits[0.4]
    flat = x.reshape(-1, 2)
    f = flat @ coeff
    yield (
        "least_squares",
        (f[:, 0] + 0.4 * f[:, 1] / SLOPE).reshape(x.shape[:-1]),
        dict(coeff=coeff),
    )
    forecast = []
    for s in range(0, len(flat), 2048):
        _, ix = tree.query(flat[s : s + 2048], k=k, workers=1)
        forecast.append(y[ix].mean(1))
    f = np.concatenate(forecast)
    yield (
        "nearest",
        (f[:, 0] + 0.4 * f[:, 1] / SLOPE).reshape(x.shape[:-1]),
        dict(level_slope=f),
    )


def fixed(history):
    """Each weight multiplies the most recent increment. Fit past on disjoint pairs."""
    a, b, c = np.moveaxis(history, -1, 0)
    for name, weight in zip(FIXED[:-1], (0.0, 2.0, 1.0, 0.5), strict=True):
        pred = c + weight * (c - b)
        yield name, np.stack((pred, -pred), -1), {}
    # Forecast epoch 20 from 5 and 10 on the opposite half of each task.
    weights = np.arange(21) / 10
    pred = np.empty_like(c)
    selected = []
    for train_ids, test_ids in (
        (slice(None, 500), slice(500, None)),
        (slice(500, None), slice(None, 500)),
    ):
        v = b[:, train_ids, None] + weights * (b - a)[:, train_ids, None]
        truth = c[:, train_ids, None]
        costs = (np.abs(truth) - np.sign(v) * truth) / 2
        w = weights[np.argmin(costs.mean(axis=1), -1)]
        pred[:, test_ids] = c[:, test_ids] + w[:, None] * (c - b)[:, test_ids]
        selected.append(w)
    yield "past", np.stack((pred, -pred), -1), dict(weight=np.stack(selected))


def statistics(history, target, pred):
    require(
        pred.shape == (*target.shape, 2) and np.isfinite(pred).all(), "Invalid decision"
    )
    active = close(history)
    y = target[..., None]
    decision = np.sign(pred) * np.array([1, -1])
    leader = np.sign(history[..., 1, None])
    wrong = (1 - decision * np.sign(y)) / 2
    change = (1 - decision * leader) / 2
    flip = leader * y < 0
    stable = leader * y > 0
    scores = dict(
        error=wrong,
        loss=np.abs(y) * wrong,
        changed=change,
        ties=decision == 0,
        flip_miss=wrong * flip,
        stable_miss=wrong * stable,
    )
    for panel, mask in zip(
        PANELS, (np.ones_like(active), active, ~active), strict=True
    ):
        counts = mask.sum(1)
        require(np.all(counts > 0), "Empty decision panel")

        def total(x):
            return (x.mean(-1) * mask).sum(1)

        controls = dict(
            n=counts,
            flip=total(flip),
            stable=total(stable),
            level_ties=total(leader == 0),
            target_ties=total(y == 0),
            absolute=total(np.abs(y)),
        )
        values = controls | {k: total(v) for k, v in scores.items()}
        yield panel, values


def networks(study, meta):
    cfg = meta["config"]
    task = "early_test"
    require(
        meta["sources"] == source_hashes(cfg)
        and cfg["tasks"] == [task]
        and tuple(cfg["seeds"]) == BLOCKS[study.name]
        and len(cfg["models"]) == 16
        and cfg["training"]["width"] == 32,
        "Incorrect source",
    )
    for seed in cfg["seeds"]:
        for m, spec in cfg["models"].items():
            key = f"{task}/{seed}/{m}"
            folder = study / "trials" / key / "attempt-001"
            r = read_record(folder / "record.json")
            weights = folder / "weights.pt"
            require(
                r["key"] == key
                and r["status"] == "ok"
                and r["attempt"] == 1
                and r["trial"] == digest([meta["identity"], key, r["data"]])
                and r["files"]["weights.pt"] == file_hash(weights),
                "Incorrect trained model",
            )
            net = initialize(TASKS[task], spec, 32, seed, "cpu").eval().double()
            info = dict(
                seed=seed,
                model=m,
                trial=r["trial"],
                weights=r["files"]["weights.pt"],
                passed=int(r["id_ok"]),
            )
            if m in INIT:
                yield info | {"model": "init_" + m, "weights": ""}, net
            net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True), strict=True
            )
            yield info, net


def save(path, arrays, record):
    if record:
        with path.open("xb") as f:
            np.savez(f, **arrays)
    else:
        with np.load(path, allow_pickle=False) as original:
            require(set(original) == set(arrays), "Altered decision arrays")
            for name, a in arrays.items():
                np.testing.assert_array_equal(original[name], a, strict=True)


@torch.inference_mode()
def run(study, path, out, record):
    configure()
    meta = read_manifest(study)
    names, data = read(path, (5, 10, 20, 40))
    values = gaps(data)
    history = values[..., :3]
    observed = history[..., 1:3].copy()
    target = values[..., 3]
    x = inputs(observed)
    raw = out / "raw"
    if record:
        out.mkdir()
        raw.mkdir()
    save(raw / "data.npz", dict(data=data, pairs=pairs(), inputs=x), record)
    rows = []
    ledger = []

    def apply(info, pred, extra, start):
        f = raw / f"{info['seed']}_{info['model']}.npz"
        save(f, pred | extra, record)
        for rule, forecast in pred.items():
            for panel, t in statistics(observed, target, forecast):
                rows.extend(
                    dict(
                        seed=info["seed"],
                        model=info["model"],
                        rule=rule,
                        panel=panel,
                        dataset=name,
                        **{k: v[i] for k, v in t.items()},
                    )
                    for i, name in enumerate(names)
                )
        ledger.append(
            info | dict(file=file_hash(f), seconds=time.perf_counter() - start)
        )

    def control(fn, seed):
        start = time.perf_counter()
        for m, f, extra in fn:
            apply(
                dict(seed=seed, model=m, passed=1, trial="", weights=""),
                {"score": f},
                extra,
                start,
            )
            start = time.perf_counter()

    control(fixed(history), 0)
    for seed in BLOCKS[study.name]:
        control(numerical(seed, x), seed)
    with installed():
        for i, (info, net) in enumerate(networks(study, meta), 1):
            start = time.perf_counter()
            pred, extra = neural(net, x)
            apply(info, pred, extra, start)
            if i % 20 == 0:
                print(
                    study.name, i, time.strftime("%H:%M:%S", time.gmtime()), flush=True
                )

    table = out / "scores.csv"
    if record:
        write_csv(table, rows)
    with table.open() as f:
        for a, b in zip(csv.DictReader(f), rows, strict=True):
            require(a == {k: str(v) for k, v in b.items()}, "Score mismatch")
    receipt = out / "receipt.json"
    d = dict(
        study=meta["identity"],
        data=file_hash(raw / "data.npz"),
        archive=ARCHIVE,
        scores=file_hash(table),
        sources={
            k + ".py": file_hash(Path(__file__).with_name(k + ".py")) for k in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(d | dict(runs=ledger), f, indent=2)
            f.write("\n")
    saved = json.loads(receipt.read_text())
    for a, b in zip(saved.pop("runs"), ledger, strict=True):
        require(
            a.pop("seconds") > 0 and b.pop("seconds") > 0 and a == b, "Different trial"
        )
    require(saved == d, "Different evaluation")
    print(study.name, len(rows), file_hash(table), file_hash(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.study, args.path, args.output, args.record)
