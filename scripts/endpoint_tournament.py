"""Choose the smallest maximum defeat distance using late-data directional tests."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint_select_run as earlier
from scripts.endpoint_select import OUT, ROOT, SIZES, Archive, p, pullback
from study.run import file_hash

STUDY = "endpoint_tournament"
RULES = ("mean", "three", "nine", "plain")
BLOCKS = [np.arange(m) * 9 // m for m in SIZES]
COUNTS = np.stack([np.bincount(group) for group in BLOCKS])


def integrals(a):
    """Nodal coefficients of integration against each periodic linear interpolant."""
    return (4 * a + np.roll(a, 1, axis=-1) + np.roll(a, -1, axis=-1)) / (6 * a.shape[-1])


def samples(x, weights, n):
    """Nodal coefficients of a weighted sum of point evaluations."""
    u = (x % 1) * n
    left = u.astype(int)
    frac = u - left
    left %= n
    right = (left + 1) % n

    out = []
    raw = []
    for m, blocks in zip(SIZES, BLOCKS, strict=True):
        i = blocks * n
        lo, hi = left[:m], right[:m]
        w = weights[:m]
        v = w * frac[:m, None]
        h = np.bincount(i + lo, w[:, 0] - v[:, 0], minlength=9 * n) + np.bincount(
            i + hi, v[:, 0], minlength=9 * n
        )
        out.append(h.reshape(9, n))
        raw.append(
            np.bincount(lo, w[:, 1] - v[:, 1], minlength=n) + np.bincount(hi, v[:, 1], minlength=n)
        )
    return np.stack(out), np.stack(raw)


def signs(A):
    """A[...,i,j] is the residual of i tested against displacement j."""
    side = A.diagonal(axis1=-2, axis2=-1)[..., :, None] - A
    return side - side.swapaxes(-1, -2)


def decide(distance, values):
    n = len(distance)
    require(values.shape[-2:] == (n, n) and np.isfinite(values).all(), "Invalid directional scores")
    beat = (values > 0) | ((values == 0) & np.tri(n, k=-1, dtype=bool))
    largest = np.max(beat * distance, axis=-1)
    return np.argmin(largest, axis=-1), largest


def compare(d, x, r, y, b, t):
    """Candidate displacements and long validation observations are the only inputs."""
    require(len(x) == SIZES[-1] and d.ndim == 2 and np.isfinite(d).all(), "Bad inputs")
    n = d.shape[1]
    edges = np.column_stack((d + np.arange(n) / n, 1 + d[:, 0]))
    require(np.all(np.diff(edges, axis=1) > 0), "Noninvertible proposal")
    labels = np.column_stack((y - b * r, y))
    late, raw = samples(x, labels * p.window(r - t)[:, None], n)
    centered = d - b * t
    # Subtracting the same function from every test column cancels in each difference.
    known = integrals(centered)
    plain = integrals(d)
    U = np.empty((len(SIZES), 9, len(d), len(d)))
    V = np.empty((len(SIZES), len(d), len(d)))
    for i, edge in enumerate(edges):
        inv, rho = pullback(x, edge)
        a, c = samples(inv, labels * (p.window(r) * rho)[:, None], n)
        U[:, :, i] = (a - late) @ centered.T + COUNTS[:, :, None] * (known[i] @ centered.T)
        V[:, i] = (c - raw) @ centered.T / np.array(SIZES)[:, None] + plain[i] @ centered.T
    sums = signs(U)
    cnt = COUNTS[..., None, None]

    def median(k):
        z = sums.reshape(len(SIZES), k, 9 // k, len(d), len(d)).sum(axis=2)
        counts = cnt.reshape(len(SIZES), k, 9 // k, 1, 1).sum(axis=2)
        return np.median(z / counts, axis=1)

    values = np.stack((sums.sum(1) / cnt.sum(1), median(3), median(9), signs(V)), axis=1)
    differences = d[:, None] - d
    distance = (differences * integrals(differences)).sum(axis=-1)
    require(np.all(distance >= 0) and np.isfinite(distance).all(), "Invalid distances")
    choice, largest = decide(distance, values)
    return dict(distances=distance, totals=sums, values=values, largest=largest, choice=choice)


def panel(seed, j, train, validation, arch):
    tic = time.perf_counter()

    def load(path):
        key = f"raw/{j}.npz"
        files = json.loads((OUT / path / "manifest.json").read_text())
        source = ROOT / "results/local" / path / key
        require(
            files["seed"] == seed and file_hash(source) == files["files"][key], "Changed source"
        )
        return np.load(source)

    rows, raw = [], {}
    with load(train) as a, load(validation) as v:
        x, r = v["x"], v["r"]
        for i, field in enumerate(p.FIELDS):
            for h, noise in enumerate(p.NOISE):
                tag = f"{field}_{h}_"
                b = a["b"][2 * i + h]
                y = v[tag + "validation"]
                for q, t in enumerate(a["query"]):
                    key = tag + str(q) + "_"
                    res = compare(v[key + "adjusted"], x, r, y, b, t)
                    raw.update({key + k: w for k, w in res.items()})
                    error, original = v[key + "mse"], v[key + "original"]
                    for (size, method), winner in np.ndenumerate(res["choice"]):
                        rows.append(
                            dict(
                                seed=seed,
                                n=2**j,
                                field=field,
                                noise=noise,
                                q=q,
                                t=t,
                                m=SIZES[size],
                                rule=RULES[method],
                                winner=p.METHODS[winner],
                                mse=error[winner],
                                raw_mse=original[winner],
                                floor=error.min(),
                                best=p.METHODS[error.argmin()],
                                clipped=v[key + "clipped"][winner],
                                defeat=res["largest"][size, method, winner],
                            )
                        )
    arch.save(str(j), **raw)
    elapsed = time.perf_counter() - tic
    print(seed, j, len(rows), elapsed, flush=True)
    return rows, dict(power=j, panel_s=elapsed)


def run(seed, replay):
    if seed == p.PILOT:
        name, train, validation = STUDY + "_pilot", "endpoint_noisy", "endpoint_select"
    else:
        name, train, validation = (f"{v}/{seed}" for v in (STUDY, earlier.TRAIN, earlier.NAME))
    arch = Archive(name, replay)
    rows, times = [], []
    for j in p.POWER:
        a, b = panel(seed, j, train, validation, arch)
        rows.extend(a)
        times.append(b)
    require(len(rows) == 3360, "Missing decisions")
    arch.finish(
        dict(scores=rows, timing=times),
        [
            Path(__file__),
            Path(earlier.__file__),
            Path(earlier.sel.__file__),
            Path(p.__file__),
            ROOT / "notes/endpoint_tournament.md",
            OUT / train / "manifest.json",
            OUT / validation / "manifest.json",
        ],
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", choices=("pilot", "0", "1"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.worker == "pilot":
        run(p.PILOT, args.replay)
    else:
        (OUT / STUDY).mkdir(exist_ok=True)
        for seed in earlier.SEEDS[int(args.worker) :: 2]:
            run(seed, args.replay)
