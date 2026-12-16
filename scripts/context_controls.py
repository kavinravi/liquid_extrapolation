"""Select physical predictors from a calibration prefix alone."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.special import softmax

from contexts import COUNT, KINDS, META, NOISE, episodes, installed, response, score
from harness.plan import load_config
from harness.storage import require
from plants import advance
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash


def candidates(kind, x):
    n = len(x)
    u, m, t = np.moveaxis(x.astype(float), 2, 0)
    if kind == "dictionary":
        rates = np.geomspace(0.4, 6.0, 6)
        a0, a1, b = np.array(list(product(rates, rates, [0.0, 1.0, 1.6, 2.4, 3.6]))).T
        y = z = np.zeros((n, len(b)))
        path = []
        for drive, mode, step in zip(u.T, m.T, t.T, strict=True):
            a = np.where(mode[:, None], a1, a0)
            y, z = advance("lag", y, z, drive[:, None], 0, step[:, None], a, b)
            path.append(np.where(b, y, z))
        return np.stack(path, -1)
    require(kind in KINDS, "Unknown family")
    q = (np.arange(7) + 0.5) / 7
    grid = np.array(list(product(1.3 + 1.9 * q, 1.1 + 1.8 * q, [0, 1])))
    a, b, s = np.tile(grid, (n, 1)).T
    histories = (v.repeat(len(grid), 0) for v in (u, m, t))
    return response(kind, *histories, a, b, s).reshape(n, len(grid), -1)


def fit(kind, reading):
    y = candidates(kind, reading[..., [0, 1, 3]])
    residuals = np.sum((y - reading[:, None, :, 2]) ** 2, axis=-1)
    if kind == "dictionary":
        weights = np.zeros_like(residuals)
        weights[np.arange(len(y)), residuals.argmin(1)] = 1
    else:
        weights = softmax(-residuals / (2 * NOISE**2), axis=1)
    return residuals, weights


def estimate(kind, inputs):
    prefix = inputs["id"][:, 0, :META]
    context = prefix.reshape(len(prefix), COUNT, 4).astype(float)
    errors, weights = fit(kind, context)
    out = {"residuals": errors, "weights": weights}
    for k, x in inputs.items():
        require(np.array_equal(prefix, x[:, 0, :META]), "Changed calibration")
        pred = candidates(kind, x[..., META:])
        out[k] = np.einsum("nc,nct->nt", weights, pred)[..., None]
    for k in ("equal", "uneven"):
        np.testing.assert_allclose(out[k][:, 1::2], out["longer"], atol=3e-7, rtol=2e-6)
    return out


def run(cfg, dest):
    require(
        cfg["case_seed"] is None and cfg["tasks"] == ["context_" + k for k in KINDS],
        "Unexpected prompt task",
    )
    for task in cfg["tasks"]:
        kind = task.split("_")[1]
        for seed in cfg["seeds"]:
            data = episodes(kind, seed, cfg["eval_size"])
            inputs = {k: x.numpy() for k, (x, _) in data.items()}
            for model in ("dictionary", "informed"):
                start = time.perf_counter()
                output = estimate(kind if model == "informed" else model, inputs)
                elapsed = time.perf_counter() - start
                if dest:
                    with (dest / f"{task}_{seed}_{model}.npz").open("xb") as f:
                        np.savez(f, **output, seconds=elapsed)
                h = hashlib.sha256()
                for v in output.values():
                    h.update(v.tobytes())
                row = dict(task=task, seed=seed, model=model, sha256=h.hexdigest())
                for split, (_, truth) in data.items():
                    measures = score(output[split], truth.numpy())
                    row.update({split + "_" + m: v for m, v in measures.items()})
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    key = args.config.stem + "_controls"
    out = OUT / (key + ".csv")
    private = ROOT / "results/local" / key if args.record else None
    if private:
        require(not out.exists(), "Refuse to overwrite controls")
        private.mkdir()
    with installed():
        cfg = load_config(args.config)
        rows = list(run(cfg, private))
    if private:
        write_csv(out, rows)
    else:
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / out.name
            write_csv(copy, rows)
            require(file_hash(copy) == file_hash(out), "Control estimates changed")
    print(out.stem, len(rows), file_hash(out))


if __name__ == "__main__":
    main()
