"""Search for short mistakes and certify minimum lengths with a backward suffix search."""

import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from research.evaluate import machine
from scripts.action_analysis import softmax
from scripts.action_execution import rows
from scripts.compare import write_csv
from scripts.projective_search import nonlinear_search
from scripts.ratio_certificate import wrong_gap
from scripts.simplex_certificate import S, ceil, enclosed
from scripts.sweep_audit import check, sources
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

D = 1 << 28


def candidate(w, decoder, rules, colors, power, limit, width=256):
    """Propose an upper bound. No success claim depends on beam completeness."""
    n = len(colors)
    s = np.arange(n)
    h = np.eye(n)
    words = s[:, None]
    logits = 6 * np.array(w)
    p = softmax(logits)
    d = 8 * np.diff(decoder, axis=1)[:, 0]
    for _ in range(limit):
        gap = (h @ d) * (1 - 2 * colors[s])
        if gap.max() > 1e-8:
            return words[gap.argmax()].tolist()
        if len(h) > width * n:
            keep = []
            for state in range(n):
                idx = np.flatnonzero(s == state)
                if len(idx) <= width:
                    keep.append(idx)
                    continue
                # Preserve large rivals and low decoder margins for each target state.
                scores = h[idx].copy()
                scores[:, state] = gap[idx]
                m = max(width // n, 1)
                keep.append(idx[np.unique(np.argpartition(-scores, m, axis=0)[:m])])
            j = np.concatenate(keep)
            s, h, words = s[j], h[j], words[j]
        words = np.c_[np.tile(words, (3, 1)), np.repeat(np.arange(3), len(h))]
        if power:
            h = np.vstack([h @ t for t in p]) ** power
            h /= h.sum(1, keepdims=True)
        else:
            h = softmax(np.vstack([h @ t for t in logits]))
        s = rules[:, s].flatten()
    return None


def coefficients(w):
    intervals = np.array(
        [[[(a * D // S, ceil(b * D, S)) for a, b in enclosed(row, 6)] for row in m] for m in w],
        np.int64,
    )
    lo, hi = intervals.transpose(3, 0, 1, 2)
    assert 0 <= lo.min() and hi.sum(-1).max() <= 2 * D
    return lo, hi


def pull(v, lo, hi):
    """An upper bound on each entry of a row-stochastic matrix times v."""
    assert np.abs(v).max() <= 16 * D
    return -((-(v.clip(min=0) @ hi.T + v.clip(max=0) @ lo.T)) // D)


def order(v):
    """Write a vector as a constant plus nonnegative multiples of prefix indicators."""
    assert np.abs(v).max() <= 16 * D
    idx = np.argsort(-v, axis=1)
    z = np.take_along_axis(v, idx, axis=1)
    return idx, z[:, -1], z[:, :-1] - z[:, 1:]


def cap(bounds, idx, minimum, gaps):
    n = idx.shape[1]
    if len(bounds) == 1 << n:
        prefix = (1 << idx).cumsum(-1)[:, :-1]
        mass = bounds[prefix]
    else:
        # Combine upper and lower coordinate bounds using unit total mass.
        high = bounds[idx].cumsum(-1)[:, :-1]
        low = (D - bounds[idx[:, ::-1] + n]).cumsum(-1)[:, -2::-1]
        mass = np.minimum(high, D - low)
    return minimum - ((-gaps * mass).sum(-1) // D)


def envelopes(lo, hi, rules, depth):
    n = rules.shape[1]
    if n <= 8:
        sets = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    else:
        sets = np.vstack((np.eye(n, dtype=np.int64), 1 - np.eye(n, dtype=np.int64)))
    levels = [D * sets.T]
    terms = [order(pull(sets * D, a, b)) for a, b in zip(lo, hi, strict=True)]
    for _ in range(depth):
        layer = levels[-1].copy()
        for op, values in zip(rules, terms, strict=True):
            for state, dest in enumerate(op):
                z = cap(levels[-1][state], *values)
                np.maximum(layer[dest], z, out=layer[dest])
        levels.append(layer.clip(0, D))
    return levels


def decoder_upper(decoder):
    d = [8 * D * (Fraction(b) - Fraction(a)) for a, b in decoder]
    assert max(abs(z) for z in d) < 15 * D
    return np.array([[math.ceil(sign * v) for v in d] for sign in (1, -1)], np.int64)


def linear_search(w, decoder, rules, colors, limit, beam=False, *, census=None):
    """Check through a given token count. A beam only proposes an upper bound."""
    n = len(colors)
    assert not beam or census is None
    assert len(rules) == 3 and rules.shape[1] == n and 2 <= n <= 16 and limit >= 0
    assert set(np.unique(colors)) <= {0, 1} and 0 <= rules.min() <= rules.max() < n
    lo, hi = coefficients(w)
    depth = limit - 1
    if depth < 0:
        return None, []
    levels = envelopes(lo, hi, rules, depth)
    d = decoder_upper(decoder)
    active = {i: (d[c][None], np.empty((1, 0), dtype=np.uint8)) for i, c in enumerate(colors)}
    inbound = [np.argwhere(rules == i) for i in range(n)]
    costs = []
    for remaining in range(depth, -1, -1):
        nex = {}
        expanded = 0
        for i, (v, suffix) in active.items():
            for j in np.flatnonzero(v[:, i] >= 0):
                seq = [int(i), *suffix[j].tolist()]
                args = w, decoder, seq, rules.tolist(), colors.tolist(), 1
                gap = wrong_gap(*args)
                if gap > 0:
                    if census is not None:
                        census.append((seq, gap))
                        continue
                    return seq, costs
                assert wrong_gap(w, decoder, seq, rules.tolist(), (1 - colors).tolist(), 1) > 0
            if not remaining:
                continue
            sorted_v = order(v)
            if beam and len(v) > 128:
                ranking = [v[:, i]]
                for t in (2, 6, 12, min(remaining + 1, 25)):
                    ranking.append(cap(levels[min(t, depth)][i], *sorted_v))
                keep = np.unique(np.argpartition(-np.array(ranking), 25, axis=1)[:, :25])
            elif beam:
                keep = np.arange(len(v))
            else:
                keep = np.flatnonzero(cap(levels[remaining][i], *sorted_v) >= 0)
            if not len(keep):
                continue
            a, b = v[keep], suffix[keep]
            expanded += len(a)
            for op, j in inbound[i]:
                prior = pull(a, lo[op], hi[op])
                tokens = np.empty((len(a), b.shape[1] + 1), dtype=np.uint8)
                tokens[:, 0], tokens[:, 1:] = op, b
                nex.setdefault(j, []).append((prior, tokens))
        costs.append(expanded)
        if not expanded:
            break
        if expanded > 250_000:
            raise ArithmeticError("Linear search memory limit")
        active = {
            j: tuple(np.concatenate(v) for v in zip(*rows, strict=True)) for j, rows in nex.items()
        }
    return None, costs


def models():
    for key, row in rows(OUT / "action_weights/scores.csv"):
        law = row["task"].split("_probe_")[1]
        rules, colors = (v.numpy() for v in machine(law))
        w, decoder = (json.loads(row[k]) for k in ("transitions", "decoder"))
        power = dict(linear=1, square=2, fourth=4, logit=None)[row["model"]]
        yield key, row["trial"], (w, decoder, rules, colors), power


def prove(args, power, word, resolution=None):
    """The proposal is only an upper bound. Check all strictly shorter lengths."""
    if power == 1:
        resolutions = [0]
    elif resolution:
        resolutions = [resolution]
    else:
        resolutions = [200, 300] if len(word) >= 30 else [25, 50, 100, 200]
    attempts = []
    for grid in resolutions:
        try:
            if power == 1:
                other, costs = linear_search(*args, len(word) - 1)
            else:
                other, costs = nonlinear_search(*args, power, len(word) - 1, grid)
        except ArithmeticError as e:
            attempts.append([grid, str(e)])
            continue
        if other is not None:
            # Shortening a proposed witness also shortens the verification horizon.
            word = other
            other, costs = (
                linear_search(*args, len(word) - 1)
                if power == 1
                else nonlinear_search(*args, power, len(word) - 1, grid)
            )
            assert other is None
        w, decoder, rules, colors = args
        assert type(word) is list and all(type(i) is int for i in word)
        gap = wrong_gap(w, decoder, word, rules.tolist(), colors.tolist(), power)
        assert gap > 0
        return dict(
            length=len(word),
            word=json.dumps(word),
            margin=str(gap),
            resolution=grid,
            counts=json.dumps(costs),
        ), attempts
    raise ArithmeticError(attempts)


def read(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    keyed = {r["key"]: r for r in data}
    assert len(keyed) == len(data)
    return keyed


def run(out, generate):
    if not __debug__:
        raise RuntimeError("Proof checks require Python assertions")
    root = OUT / "action_complete"
    original = json.loads((root / "manifest.json").read_text())
    sources(original["sources"])
    check(root / "scores.csv", original["files"]["scores.csv"])
    base = read(root / "scores.csv")
    if generate:
        out.mkdir(parents=True, exist_ok=False)
    else:
        meta = json.loads((out / "manifest.json").read_text())
        assert meta["study"] == original["study"]
        sources(meta["sources"])
        check(out / "scores.csv", meta["files"]["scores.csv"])
        saved = read(out / "scores.csv")
    results = []
    for key, trial, args, power in models():
        r = base.pop(key)
        assert r["trial"] == trial
        if r["all_words"] == "True":
            continue
        assert r["all_words"] == "False"
        start = json.loads(r["sequence"])
        if generate:
            if power == 1:
                guess, _ = linear_search(*args, 50, beam=True)
            else:
                guess = candidate(*args, power, len(start) - 1)
            info, attempts = prove(args, power, guess or start)
            results.append(
                dict(
                    key=key, trial=trial, original=len(start), **info, retries=json.dumps(attempts)
                )
            )
        else:
            record = saved.pop(key)
            word = json.loads(record["word"])
            info, _ = prove(args, power, word, int(record["resolution"]))
            assert all(record[k] == str(v) for k, v in info.items())
            assert record["trial"] == trial and int(record["original"]) == len(start)
            results.append(record)
        if len(results) % 24 == 0:
            print(len(results), key, flush=True)
    assert len(results) == 381 and not base
    if generate:
        write_csv(out / "scores.csv", results)
        files = [
            "scripts/action_shortest.py",
            "scripts/projective_search.py",
            "results/sweeps/action_complete/manifest.json",
            "results/sweeps/action_complete/scores.csv",
        ]
        write_json(
            out / "manifest.json",
            dict(
                study=original["study"],
                sources=original["sources"] | {s: file_hash(ROOT / s) for s in files},
                files={"scores.csv": file_hash(out / "scores.csv")},
            ),
        )
    else:
        assert not saved
    print(
        len(results),
        "shortest words,",
        sum(int(r["length"]) <= 24 for r in results),
        "at most 24 tokens",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generate", type=Path)
    folder = cli.parse_args().generate
    run(folder or OUT / "action_shortest", folder is not None)
