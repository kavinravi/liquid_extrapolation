"""Fit physical alternatives to each commissioning record without its device class."""

import argparse
import csv
import time

import numpy as np
from scipy.special import softmax

from commission import GRIDS, KINDS, LAWS, installed, summary
from contexts import COUNT, META, NOISE
from harness import TASKS
from harness.storage import require
from scripts.blend_controls import weights
from scripts.compare import write_csv
from scripts.context_controls import candidates
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

BLOCKS = {
    "commission_a": tuple(range(115019, 115035)),
    "commission_b": tuple(range(115067, 115083)),
}
EVAL = 128
CONTROLS = ("dictionary", "filters", "prior", "pool")


def features(commands, known):
    if known:
        return np.concatenate([candidates(k, commands) for k in KINDS], 1)
    return candidates("dictionary", commands)


def forecast(inputs):
    """Reuse calculations on identical command paths. Each fit sees only its own readings."""
    predictions = {m: {} for m in CONTROLS}
    coefficients = {}
    for group in (("id",), GRIDS):
        records = inputs[group[0]][:, 0, :META]
        prefix, ids = np.unique(records, axis=0, return_inverse=True)
        history = prefix.reshape(-1, COUNT, 4).astype(float)
        commands, index = np.unique(
            history[..., [0, 1, 3]], axis=0, return_inverse=True
        )
        y = history[..., 2]
        coefficients[group[0] + "_rows"] = ids
        for known in (False, True):
            table = features(commands, known)[index]
            if known:
                sse = np.sum((table - y[:, None]) ** 2, axis=2)
                fit = dict(
                    prior=softmax(-sse / (2 * NOISE**2), axis=1),
                    pool=weights(table, y, "filters"),
                )
            else:
                fit = {k: weights(table, y, k) for k in ("dictionary", "filters")}
            for k, v in fit.items():
                coefficients[group[0] + "_" + k] = v
            for grid in group:
                x = inputs[grid]
                require(np.array_equal(x[:, 0, :META], records), "Changed history")
                query, order = np.unique(x[..., META:], axis=0, return_inverse=True)
                basis = features(query, known)
                for k, v in fit.items():
                    result = np.einsum("bi,bit->bt", v[ids], basis[order])
                    predictions[k][grid] = result[..., None]
    return predictions, coefficients


def fields(result):
    for k in ("id", *(law + "_" + grid for law in LAWS for grid in GRIDS)):
        for field, value in result[k].items():
            yield k + "_" + field, value


def run(seed, dest, record):
    data = TASKS["commission_test"].batches(seed, EVAL)
    inputs = {k: x.numpy() for k, (x, _) in data.items()}
    targets = {k: y.numpy() for k, (_, y) in data.items()}
    start = time.perf_counter()
    predictions, trace = forecast(inputs)
    elapsed = time.perf_counter() - start
    rows = []
    for model, raw in predictions.items():
        for k in ("equal", "uneven"):
            np.testing.assert_allclose(
                raw[k][:, 1::2], raw["longer"], atol=5e-7, rtol=2e-6
            )
        trace.update({model + "_" + k: v for k, v in raw.items()})
        scores = dict(fields(summary(raw, targets)))
        rows.append(dict(task="commission_test", model=model, seed=seed, **scores))
    path = dest / f"{seed}.npz"
    if record:
        with path.open("xb") as f:
            np.savez(f, **trace, seconds=elapsed)
    else:
        with np.load(path, allow_pickle=False) as previous:
            require(
                set(previous) == set(trace) | {"seconds"}
                and float(previous["seconds"]) > 0,
                "Missing predictions",
            )
            for k, v in trace.items():
                np.testing.assert_array_equal(previous[k], v, strict=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=BLOCKS)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    key = args.cohort + "_controls"
    out = OUT / (key + ".csv")
    dest = ROOT / "results/local" / key
    if args.record:
        require(not out.exists(), "Keep original controls")
        dest.mkdir()
    rows = []
    with installed():
        for seed in BLOCKS[args.cohort]:
            rows.extend(run(seed, dest, args.record))
            print(seed, time.strftime("%H:%M:%S", time.gmtime()), flush=True)
    if args.record:
        write_csv(out, rows)
    else:
        with out.open() as f:
            require(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in row.items()} for row in rows],
                "Changed scores",
            )
    print(key, len(rows), file_hash(out))


if __name__ == "__main__":
    main()
