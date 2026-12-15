"""Construct and check finite covers of the unrounded recurrences. CPU only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scripts.closures import arrays, digest, select
from .real import D, EYE, NOISE, Enclosure

BASE = Path("results/study")
CHUNK = 128


def advance_labels(labels, op, n):
    move = (-labels) % 4 if n == 4 else np.where(labels < 2, 1 - labels, labels)
    return np.choose(op, (labels, (labels + 1) % n, move))


def starts(enc, radius):
    labels = np.arange(enc.n)
    x = enc.linearize(np.zeros((enc.n, D)), labels)[0]
    assert 0.001 <= radius <= 0.1
    return x, labels


def balls(x, labels, radius):
    return x, labels, np.broadcast_to(EYE, (len(x), D, D)), np.full(len(x), radius)


def triples(enc, R, state):
    x, labels, p, r = state
    for i in range(0, 3 * len(x), CHUNK):
        parents, action = np.divmod(np.arange(i, min(3 * len(x), i + CHUNK)), 3)
        symbols = action + enc.n
        target = advance_labels(labels[parents], action, enc.n)
        out, shape, radius = enc.advance(x[parents], symbols, p[parents], R, r[parents])
        yield out, target, shape, radius, symbols


def coverage(tree, labels, out, target, r, R):
    # Nearest neighbor lookup proposes a candidate. Only the recomputed norm can close it.
    _, proposed = tree.query(out, distance_upper_bound=R)
    indices = np.minimum(proposed, len(labels) - 1)
    diff = np.sqrt(((out - tree.data[indices]) ** 2).sum(1))
    slack = R - r - diff - 1e-9
    return (labels[indices] == target) & (slack > 0), slack


def combine(pieces):
    return tuple(np.concatenate(v) for v in zip(*pieces, strict=True))


def seed_balls(x, y, R, n):
    radii = np.full(len(x), R)
    radii[:n] = 1.2e-5
    scales = np.ones(len(x))
    scales[:n] = (1.15e-5 / R) ** 2
    return x, y, scales[:, None, None] * EYE, radii


def construct(enc, R, cap=4500, max_depth=42, prefix=0):
    centers, labels = starts(enc, R)
    n = enc.n if prefix else 0
    state = seed_balls(centers, labels, R, n)
    steps = []
    for depth in range(1, max_depth + 1):
        tree = cKDTree(centers[n:])
        grow = []
        unresolved = []
        total = 0
        maximum = 0
        for x, y, p, r, _ in triples(enc, R, state):
            total += len(x)
            maximum = max(maximum, float(max(r)))
            close = (
                coverage(tree, labels[n:], x, y, r, R)[0]
                if len(labels) > n
                else np.zeros(len(y), bool)
            )
            append = (~close) & (r < 0.67 * R) & (depth >= prefix)
            extend = (~close) & ~append
            if append.any():
                grow.append((x[append], y[append], r[append]))
            if extend.any():
                unresolved.append((x[extend], y[extend], p[extend], r[extend]))
        steps.append(dict(level=depth, checked=total, balls=len(centers), max_r=maximum))
        if maximum > 0.2:
            return None, steps, "wide"
        if grow:
            x, y, r = combine(grow)
            candidates = cKDTree(x)
            taken = []
            merged = np.zeros(len(x), bool)
            for idx in np.argsort(r):
                if merged[idx]:
                    continue
                taken.append(idx)
                nearby = candidates.query_ball_point(x[idx], R)
                d = np.linalg.norm(x[nearby] - x[idx], axis=1)
                merged[nearby] |= (r[nearby] + d + 1e-8 < R) & (y[nearby] == y[idx])
            centers = np.concatenate((centers, x[taken]))
            labels = np.concatenate((labels, y[taken]))
            unresolved.append(balls(x[taken], y[taken], R))
        if not unresolved:
            return dict(centers=centers, labels=labels, radius=R, prefix=prefix), steps, "candidate"
        if sum(len(part[0]) for part in unresolved) > cap:
            return None, steps, "frontier"
        state = combine(unresolved)
    return None, steps, "depth"


def verify(enc, cover, depth_limit=48, check_shapes=False):
    """Ignore all search history. Start at every ball and exhaust its complete action tree."""
    centers, labels = cover["centers"], cover["labels"]
    R = float(cover["radius"])
    assert centers.ndim == 2 and centers.shape == (len(labels), D)
    assert centers.dtype == np.float64 and np.isfinite(centers).all()
    assert np.issubdtype(labels.dtype, np.integer) and np.all((labels >= 0) & (labels < enc.n))
    n = enc.n if cover.get("prefix", 0) else 0
    tree = cKDTree(centers[n:])
    x, y = starts(enc, R)
    seed_error = np.full(enc.n, NOISE + 1e-7)
    if n:
        done, slack = coverage(cKDTree(centers[:n]), labels[:n], x, y, seed_error, 1.14e-5)
    else:
        done, slack = coverage(tree, labels, x, y, seed_error, R)
    assert done.all(), "An initial symbol does not reach the cover"
    min_slack = float(min(slack))
    margin = float(min(enc.margin(x, y, y, seed_error)))
    assert margin > 0
    branches = leaves = 0
    biggest = R
    deepest = 0
    for i in range(0, len(centers), 128):
        state = seed_balls(centers[i : i + 128], labels[i : i + 128], R, n if i == 0 else 0)
        for depth in range(1, depth_limit + 1):
            opened = []
            for x, y, p, r, symbols in triples(enc, R, state):
                branches += len(x)
                deepest = max(deepest, depth)
                biggest = max(biggest, float(max(r)))
                assert np.isfinite(r).all() and biggest <= 0.25
                if check_shapes:
                    assert np.array_equal(p, p.swapaxes(1, 2))
                    spectrum = np.linalg.eigvalsh(p)
                    assert (spectrum[:, 0] > 0).all()
                    assert (R * np.sqrt(spectrum[:, -1]) <= r).all()
                bound = enc.margin(x, symbols, y, r)
                assert (bound > 0).all(), "Readout separation not established"
                margin = min(margin, float(min(bound)))
                close, slack = coverage(tree, labels[n:], x, y, r, R)
                leaves += int(close.sum())
                if close.any():
                    min_slack = min(min_slack, float(min(slack[close])))
                if not close.all():
                    opened.append((x[~close], y[~close], p[~close], r[~close]))
            if not opened:
                break
            assert sum(len(piece[0]) for piece in opened) < 10000, "Open frontier too large"
            state = combine(opened)
        else:
            raise AssertionError("Open branch at depth bound")
    assert branches == 3 * (len(labels) + branches - leaves)
    return dict(
        balls=len(labels),
        radius=R,
        checked=branches + enc.n,
        leaves=leaves,
        small_initial_balls=n,
        max_depth=deepest,
        min_margin=margin,
        min_slack=min_slack,
        max_radius=biggest,
        noise=NOISE,
    )


def main(weights, out, keys, radii, cap, prefix):
    with np.load(weights, allow_pickle=False) as w:
        items = list(select(json.loads((BASE / "certificates.json").read_text())["results"]))
        assert set(keys).issubset({k for _, k, _ in items})
        if radii:
            out.mkdir(exist_ok=True, parents=True)
        for src, k, n in items:
            if keys and k not in keys:
                continue
            enc = Enclosure(arrays(w, k))
            assert enc.n == n
            artifact = out / f"{k}.npz"
            report = out / f"{k}.json"
            if radii:
                assert not artifact.exists() and not report.exists()
                book = dict(key=k, weights=digest(weights), source=src["source"], attempts=[])
                for radius in radii:
                    t = time.perf_counter()
                    cover, steps, status = construct(enc, radius, cap, prefix=prefix)
                    book["attempts"].append(
                        dict(
                            radius=radius,
                            cap=cap,
                            steps=steps,
                            result=status,
                            elapsed=time.perf_counter() - t,
                        )
                    )
                    print(k, radius, status, steps[-1], flush=True)
                    if cover is not None:
                        info = verify(enc, cover)
                        np.savez_compressed(artifact, **cover)
                        book.update(checked=info, sha256=digest(artifact))
                        print(k, info, flush=True)
                        break
                report.write_text(json.dumps(book, indent=2, allow_nan=False) + "\n")
            else:
                book = json.loads(report.read_text())
                assert book["weights"] == digest(weights) and book["source"] == src["source"]
                if "checked" not in book:
                    print(k, "inconclusive")
                    continue
                assert digest(artifact) == book["sha256"]
                with np.load(artifact) as data:
                    info = verify(enc, dict(data))
                print(k, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=BASE / "private/cfccheckpoints.npz")
    parser.add_argument("--out", type=Path, default=BASE / "private/covers")
    parser.add_argument("--keys", nargs="+", default=[])
    parser.add_argument("--radii", type=float, nargs="+")
    parser.add_argument("--cap", type=int, default=4500)
    parser.add_argument("--prefix", type=int, default=0)
    if not __debug__:
        raise RuntimeError("Assertions are required")
    main(**vars(parser.parse_args()))
