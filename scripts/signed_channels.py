"""Simulate independent monotone calibration changes in the two signed sensor channels."""

from pathlib import Path

import numpy as np

from harness.storage import require
from ranktree import revise
from scripts.compare import write_csv
from scripts.rank_test import mid
from scripts.sweep_summary import OUT
from signed import SYSTEMS, readings
from src.pilot import ROOT
from study.run import file_hash, write_json

LENGTHS = (256, 4096, 16384)
SEEDS = range(35001, 35017)
METHODS = ("raw", "pooled", "likelihood", "selected", "refit", "known")
LOCAL = ROOT / "results/local/signed_channels/raw"


def sample(n, seed, batch=32):
    rng = np.random.default_rng([35000, seed, n])
    flips = rng.random((batch, n))
    draws = rng.random((3, batch, n))
    dt = np.full((batch, n), 1 / n)
    pairs = [readings(name, dt, draws, flips)[:2] for name in SYSTEMS]
    key, sign = np.array(pairs, dtype=np.int8).swapaxes(0, 1)
    ideal = (2 * draws[:2] - 1).swapaxes(0, 1)
    return dict(
        flips=flips,
        draws=draws,
        key=key,
        sign=sign,
        ideal=ideal,
        priority=rng.random(ideal.shape),
        normals=rng.normal(size=(3, *ideal.shape)),
    )


def ranks(x):
    return np.argsort(np.argsort(x, axis=-1), axis=-1)


def changed(sample, count):
    x = sample["ideal"]
    n = x.shape[-1]
    require(1 <= count <= n, "Bad period count")
    cuts = np.zeros(x.shape, dtype=bool)
    cuts[..., 0] = True
    pos = np.argsort(sample["priority"][..., 1:], axis=-1)[..., : count - 1] + 1
    np.put_along_axis(cuts, pos, True, axis=-1)
    index = np.arange(n)
    first = np.maximum.accumulate(cuts * index, axis=-1)
    after = np.where(cuts[..., 1:], index[1:], n)
    stop = np.minimum.accumulate(
        np.concatenate([after, np.full_like(cuts[..., :1], n, dtype=int)], -1)[..., ::-1], -1
    )[..., ::-1]
    a, b, c = np.tanh(np.take_along_axis(sample["normals"], first[None], axis=-1))
    raw = np.tanh((1 + 0.3 * a) * np.arctanh(x) + 1.5 * b + 0.4 * c * np.sin(np.pi * x) / np.pi)
    ids = cuts.cumsum(-1) * n
    pooled = ranks(raw)
    known = ranks(ids + pooled) - first
    np.testing.assert_array_equal(known, ranks(ids + ranks(x)) - first)
    return dict(cuts=cuts, raw=raw, known=mid(known, stop - first), pooled=mid(pooled, n))


def calibrate(raw):
    n = raw.shape[-1]
    x = raw.reshape(-1, n)
    swaps = np.zeros((len(x), n // 2), dtype=bool)
    pred, loss = revise.select(x, swaps)
    selected, choice = revise.chosen(pred, loss, swaps)
    full = revise.candidates(x)
    refit = revise.refit(full, choice)
    return dict(
        pred=pred,
        loss=loss,
        choice=choice,
        full=full,
        likelihood=full[2].reshape(raw.shape),
        selected=selected.reshape(raw.shape),
        refit=refit.reshape(raw.shape),
    )


def run():
    LOCAL.mkdir(parents=True)
    rows, files = [], {}

    def save(tag, data):
        path = LOCAL / f"{tag}.npz"
        with path.open("xb") as f:
            np.savez(f, **data)
        files["raw/" + path.name] = file_hash(path)

    for seed in SEEDS:
        for n in LENGTHS:
            ideal = sample(n, seed)
            save(f"{seed}_{n}", ideal)
            for count in (1, 4, 16, n // 4):
                d = changed(ideal, count)
                d.update(calibrate(d["raw"]))
                save(f"{seed}_{n}_{count}", d)
                for method in METHODS:
                    err = np.mean((d[method] - ideal["ideal"]) ** 2)
                    require(np.isfinite(err), "Nonfinite distortion")
                    rows.append(dict(seed=seed, n=n, periods=count, method=method, error=err))
                del d
            del ideal
            print(seed, n, len(rows), flush=True)
    require(len(rows) == 1152 and len(files) == 240, "Incomplete experiment")
    out = OUT / "signed_channels"
    out.mkdir()
    write_csv(out / "scores.csv", rows)
    files["scores.csv"] = file_hash(out / "scores.csv")
    inputs = (
        "notes/signed_channels.md",
        "signed/__init__.py",
        "scripts/rank_test.py",
        "ranktree/revise.py",
        "ranktree/batch.py",
        "ranktree/__init__.py",
    )
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={k: file_hash(ROOT / k) for k in inputs},
        ),
    )


if __name__ == "__main__":
    run()
