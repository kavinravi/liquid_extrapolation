"""Enumerate matched switch designs and check the horizon lower bound by quadrature."""

from itertools import product
from math import prod, sin, expm1

import numpy as np

from motifs.laws import COMMANDS, ORDERS, PROBES, chain, letters, transitions
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def reduced(alphabet, n):
    for w in product(alphabet, repeat=n):
        if all(a != b for a, b in zip(w, w[1:])):
            yield "".join(w)


def contains(order, word):
    rest = iter(order)
    return all(letter in rest for letter in word)


def pair(pattern, damped, rate):
    rates = [rate] * len(pattern)
    return chain(pattern, damped, rates[:-1] + [0.0]), chain(pattern, damped, rates)


def training_rms(order, models, n=16):
    """Propagate the second moment of (first sensor, sensor difference) backwards."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    t = (1.15 + 0.85 * nodes) / 2
    d = models[0].shape[1]
    c = np.zeros((2 * d, 2 * d))
    c[0, 0] = 1.0
    for a in letters(order)[::-1]:
        left, right = (transitions(g, a, t) for g in models)
        step = np.block([[left, np.zeros_like(left)], [right - left, right]])
        c = (weights[:, None, None] * (step @ c @ step.swapaxes(-1, -2))).sum(0) / 2
    return np.sqrt(np.trace(c[d:, d:]))


def bounds():
    for name, order in ORDERS.items():
        for damped in (False, True):
            length = 3 + damped
            for pattern in reduced(COMMANDS, length):
                covered = contains(order, pattern)
                powers = range(17) if pattern == PROBES[int(damped)] else (0,)
                for power in powers:
                    horizon = 2**power
                    models = pair(pattern, damped, 1 / horizon)
                    delta = training_rms(order, models)
                    assert (delta > 0) == covered
                    t = np.full(length, horizon / length)
                    sensors = [
                        np.linalg.multi_dot(list(transitions(g, letters(pattern), t)))[:, 0]
                        for g in models
                    ]
                    diff = sensors[1] - sensors[0]
                    target = prod([sin(1 / length)] * 3)
                    if damped:
                        target *= expm1(-1 / length)
                    np.testing.assert_allclose(diff[-1], target, rtol=1e-13)
                    yield dict(
                        design=name,
                        order=order,
                        damped=damped,
                        pattern=pattern,
                        covered=covered,
                        horizon=horizon,
                        train=delta,
                        probe=np.linalg.norm(diff),
                        last=abs(diff[-1]),
                        scaled=delta * horizon**length,
                    )


if __name__ == "__main__":
    rows = list(bounds())
    write_csv(OUT / "switch_orders.csv", rows)
    print(len(rows), "comparisons")
    for r in rows:
        if r["pattern"] in PROBES and r["horizon"] in (1, 65536):
            print(r["order"], r["pattern"], r["horizon"], r["train"], r["scaled"], r["probe"])
