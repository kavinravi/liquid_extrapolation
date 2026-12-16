"""Evaluate terminal refitting and held-out comparison selection on fresh changes."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from ranktree import revise
from scripts import hidden_test as hidden
from scripts.compare import write_csv
from scripts.rank_test import mid, terminal
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SEEDS = range(31901, 31917)
METHODS = (
    "ideal",
    "zero",
    "pooled",
    "known",
    "likelihood",
    *revise.NAMES,
    "basic",
    "selected",
    "mean",
    "random",
    "average",
    "refit",
)


def sample(seed, n, batch=32):
    data = hidden.sample(seed, n, batch)
    rng = np.random.default_rng([31800, seed, n])
    data["swaps"] = rng.random((batch, n // 2)) < 0.5
    return data


def inputs(x, swaps):
    n = x.shape[-1]
    a = x.reshape(-1, n)
    rand = np.repeat(swaps, 2, axis=0)
    alt = np.zeros_like(rand)
    pred, loss = revise.select(a, alt)
    basic, first = revise.chosen(pred, loss, alt, 3)
    selected, decision = revise.chosen(pred, loss, alt)
    other, second = revise.select(a, rand)
    random, which = revise.chosen(other, second, rand)
    full = revise.candidates(a)
    out = revise.refit(full, decision)
    state = dict(
        pred=pred,
        loss=loss,
        basic_choice=first,
        choice=decision,
        other=other,
        other_loss=second,
        other_choice=which,
        full=full,
        basic=basic,
        selected=selected,
        random=random,
        average=(selected + random) / 2,
        refit=out,
        mean=pred.mean(0),
    )
    values = {"likelihood": full[2].reshape(x.shape)}
    values.update({m: v.reshape(x.shape) for m, v in zip(revise.NAMES, pred, strict=True)})
    values.update({m: state[m].reshape(x.shape) for m in METHODS[-6:]})
    return values, state


def compare(data, j, seed):
    d = hidden.shift(data, j)
    x = data["x"]
    b, _, n = x.shape
    coords, state = inputs(d["raw"], data["swaps"])
    d.update(state)
    pos = np.arange(n)[None, None]
    start = np.maximum.accumulate(pos * d["cuts"][:, None], axis=2)
    stop = np.minimum.accumulate(np.where(d["cuts"][:, None], pos, n)[:, :, ::-1], axis=2)[
        :, :, ::-1
    ]
    stop = np.concatenate((stop[:, :, 1:], np.full_like(stop[:, :, :1], n)), axis=2)
    pooled = hidden.by_time(d["raw"], False)
    block = d["cuts"].cumsum(1)[:, None] * n
    rank = hidden.by_time(block + pooled, False) - start
    np.testing.assert_array_equal(
        rank, hidden.by_time(block + hidden.by_time(x, False), False) - start
    )
    d["known"], d["pooled"] = mid(rank, stop - start), mid(pooled, n)
    coords = dict(ideal=x, zero=None, pooled=d["pooled"], known=d["known"]) | coords
    require(tuple(coords) == METHODS, "Changed roster")
    inc = np.empty((n, b, len(hidden.SYSTEMS), len(METHODS)))
    for k, v in enumerate(coords.values()):
        inc[..., k] = 0 if v is None else (data["polarity"] * hidden.fields(v)).swapaxes(0, 1)
    inc *= hidden.G / np.sqrt(n)
    out = d["out"] = terminal(inc, n)
    require(np.isfinite(out).all(), "Nonfinite prediction")
    error = ((out - out[:, :, :1]) ** 2).mean(0)
    sign_loss = ((out - data["sign"][:, -1, None, None]) ** 2).mean(0)
    rows = []
    choices = []
    for k, (model, v) in enumerate(coords.items()):
        gap = np.mean((v - x) ** 2) if v is not None else ""
        for i, law in enumerate(hidden.SYSTEMS):
            rows.append(
                dict(
                    n=n,
                    segments=j,
                    seed=seed,
                    model=model,
                    law=law,
                    coordinate=gap,
                    error=error[i, k],
                    sign_loss=sign_loss[i, k],
                )
            )
    for name, key in (
        ("basic", "basic_choice"),
        ("selected", "choice"),
        ("random", "other_choice"),
    ):
        counts = np.bincount(d[key].ravel(), minlength=len(revise.NAMES))
        require(sum(counts) == 4 * b, "Incomplete choices")
        choices.append(
            dict(
                n=n,
                segments=j,
                seed=seed,
                model=name,
                **dict(zip(revise.NAMES, counts, strict=True)),
            )
        )
    return d, rows, choices


def intervals(rows):
    table = {(r["law"], r["n"], r["segments"], r["model"], r["seed"]): r["error"] for r in rows}
    require(len(table) == len(rows), "Duplicate scores")
    pairs = [("selected", m) for m in METHODS if m != "selected"] + [
        ("refit", "likelihood"),
        ("average", "likelihood"),
    ]
    for law, n, j in sorted({k[:3] for k in table}):
        for a, b in pairs:
            x = np.array([table[law, n, j, b, s] - table[law, n, j, a, s] for s in SEEDS])
            h = t.ppf(0.975, 15) * x.std(ddof=1) / 4
            yield dict(
                law=law,
                n=n,
                segments=j,
                model=a,
                control=b,
                benefit=x.mean(),
                low=x.mean() - h,
                high=x.mean() + h,
            )


def run():
    raw = ROOT / "results/local/revision_test/raw"
    raw.mkdir(parents=True)
    rows, choices, files = [], [], {}

    def save(name, d):
        path = raw / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, **d)
        files["raw/" + path.name] = file_hash(path)

    for seed in SEEDS:
        for n in hidden.LENGTHS[1:]:
            data = sample(seed, n)
            save(f"{seed}_{n}", data)
            for j in dict.fromkeys((1, 2, 4, 16, n // 4)):
                d, r, c = compare(data, j, seed)
                save(f"{seed}_{n}_{j}", d)
                rows.extend(r)
                choices.extend(c)
                del d
            del data
            print(seed, n, len(rows), flush=True)
    summary = list(intervals(rows))
    require(
        len(rows) == 38400 and len(choices) == 1152 and len(summary) == 2520 and len(files) == 464,
        "Missing evidence",
    )
    dest = OUT / "revision_test"
    dest.mkdir()
    for name, records in (("scores", rows), ("choices", choices), ("intervals", summary)):
        path = dest / (name + ".csv")
        write_csv(path, records)
        files[path.name] = file_hash(path)
    sources = (
        "notes/revision_test.md",
        "notes/revision.md",
        "scripts/hidden_test.py",
        "scripts/bridges.py",
        "scripts/rank_test.py",
        "ranktree/revise.py",
        "ranktree/__init__.py",
        "ranktree/batch.py",
        "interactions/__init__.py",
        "feature/__init__.py",
        "curved/__init__.py",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
