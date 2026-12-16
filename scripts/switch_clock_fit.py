"""Run the minimal adaptive experiment against every four-dimensional hidden word."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm, logm

from harness.storage import require
from scripts import motifs_fit, switch_active, switch_cover
from scripts.endpoint_study import Archive
from src.pilot import ROOT
from study.run import configure

NAME = "switch_clock_fit"


def column(matrices, sensor, word):
    for i in reversed(word):
        sensor = matrices[i] @ sensor
    return sensor


def example(w, damped, side, rotation):
    true = switch_cover.pair(w, damped)[side]
    gen = rotation @ logm(true) @ rotation.T
    sensor = rotation[:, 0]
    require(
        np.linalg.norm(gen, ord=2, axis=(-1, -2)).max() < switch_active.BOUND
        and np.linalg.norm(gen, axis=(-1, -2)).max() < motifs_fit.RADIUS,
        "True rates out of bounds",
    )
    calls = []

    def ask(word, starts):
        v = rotation @ column(true, np.eye(4)[0], word)
        y = starts @ v
        calls.extend((word, x, b) for x, b in zip(starts, y, strict=True))
        return y

    tic = perf_counter()
    data, selected = switch_active.explore(ask, 1.0, not damped)
    match = switch_active.recover(data, 1.0, not damped, tol=1e-9)
    elapsed = perf_counter() - tic
    require(
        len(calls) == (52 if damped else 22) and max(len(z[0]) for z in calls) <= len(w),
        "Count mismatch",
    )
    words = tuple(z[0] for z in calls)
    require(w in words, "Missed the hidden word")
    arrays = dict(
        **data,
        **match,
        rotation=rotation,
        generators=gen,
        inputs=np.stack([z[1] for z in calls]),
        answers=np.array([z[2] for z in calls]),
        orders=np.array([list(v) + [-1] * (4 - len(v)) for v in words]),
        pivots=np.array([list(v) + [-1] * (4 - len(v)) for v in selected]),
    )
    errors = {}
    for tag, dt in (("clock", 1.0), ("short", 0.5), ("long", 3.75)):
        target = column(expm(dt * gen), sensor, w)
        pred = column(expm(dt * match["rates"]), match["sensor"], w)
        arrays[tag] = np.stack((target, pred))
        errors[tag] = np.linalg.norm(pred - target)
    name = "".join("ABC"[a] for a in w)
    scores = dict(
        word=name,
        damped=damped,
        side=side,
        queries=len(calls),
        min_scale=data["scales"].min(),
        generator=np.linalg.norm(match["rates"] - gen),
        sensor_error=np.linalg.norm(sensor - match["sensor"]),
        elapsed_s=elapsed,
        steps=int(match["diagnostics"][..., 2].max()),
        fit_gap=match["diagnostics"][..., 3].max(),
        **errors,
    )
    return arrays, scores


def run(replay):
    book = Archive(NAME, replay)
    rotation = np.linalg.qr(np.random.default_rng(57519).normal(size=(4, 4)))[0]
    scores, pairs = [], []
    for damped in (False, True):
        for w in product(range(3), repeat=3 + int(damped)):
            cases = []
            for side in (0, 1):
                values, row = example(w, damped, side, rotation)
                book.save(row["word"] + "_" + str(side), **values)
                scores.append(row)
                cases.append(values)
            a, b = cases
            for key in ("orders", "inputs", "pivots"):
                np.testing.assert_array_equal(a[key], b[key], strict=True)
            hits = np.all(a["orders"] == list(w) + [-1] * (4 - len(w)), axis=1)
            np.testing.assert_array_equal(a["answers"][~hits], b["answers"][~hits])
            gap, estimate = np.linalg.norm(a["clock"] - b["clock"], axis=1)
            pairs.append(
                dict(
                    word=row["word"],
                    damped=damped,
                    queries=row["queries"],
                    changed=int(np.count_nonzero(a["answers"] != b["answers"])),
                    hits=int(hits.sum()),
                    gap=gap,
                    predicted_gap=estimate,
                    worst_fraction=max(s["clock"] for s in scores[-2:]) / gap,
                )
            )
    book.finish(
        dict(scores=scores, pairs=pairs),
        [Path(m.__file__) for m in (switch_active, switch_cover, motifs_fit)]
        + [Path(__file__), ROOT / f"notes/{NAME}.md"],
        seed=57519,
    )
    print(len(scores), len(pairs), max(p["worst_fraction"] for p in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run(parser.parse_args().replay)
