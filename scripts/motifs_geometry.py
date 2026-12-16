"""Population suffix moments, and the two exact ambiguity radii on the matched probes."""

from itertools import product

import numpy as np
from scipy.linalg import expm

import motifs as m
from scripts.compare import write_csv
from scripts.motifs_fit import CENTER, HALF
from scripts.motifs_summary import SEEDS
from scripts.sweep_summary import OUT


def second_moment(a):
    # The Kronecker sum acts on the vectorized sensor second moment.
    block = np.zeros((32, 32))
    block[:16, :16] = np.kron(a, np.eye(4)) + np.kron(np.eye(4), a)
    block[:16, 16:] = np.eye(16)
    return expm((CENTER - HALF) * block[:16, :16]) @ expm((2 * HALF) * block)[:16, 16:] / (2 * HALF)


def exposure(order, operators, sensor):
    c = np.outer(sensor, sensor).ravel()
    gram = np.zeros((3, 4, 4))
    for a in m.letters(order)[::-1]:
        c = operators[a] @ c
        gram[a] += c.reshape(4, 4)
    return (gram + gram.swapaxes(-2, -1)) / 2


def radius(name, policy, gen):
    """RMS over population starts and probe durations. Unit operator-norm bound."""

    def sine(r):
        return 0.5 - 0.5 * np.cos(2.55 * r) * np.sinc(0.55 * r / np.pi)

    def damp(r):
        return (np.exp(-r) - np.exp(-1.55 * r)) / (0.55 * r)

    if name in ("plus", "minus") and policy == "two":
        scale = sine(gen[1, 1, 0]) * sine(gen[0, 2, 1])
        return np.sqrt(scale * sine(1)), np.sqrt(scale * sine(gen[2, 3, 2]))
    if name in ("lossless", "lossy") and policy != "four":
        scale = sine(gen[0, 1, 0]) * sine(gen[1, 2, 1]) * sine(gen[0, 3, 2])

        def gap(r):
            return np.sqrt(scale * (1 - 2 * damp(r) + damp(2 * r))) / 2

        return gap(1), gap(-gen[2, 3, 3])
    return 0.0, 0.0


def geometry():
    for seed, name in product((56991, *SEEDS), m.SYSTEMS):
        law = m.system(seed, name)
        a, g = m.physical(law)
        operators = np.stack([second_moment(v) for v in a])
        for policy, order in m.ORDERS.items():
            gram = exposure(order, operators, g)
            ranks = (4, 4, 4)
            if name in ("plus", "minus") and policy == "two":
                ranks = (3, 3, 2)
            if name in ("lossless", "lossy") and policy != "four":
                ranks = (4, 4, 3)
            gen = m.system(seed, "lossy")[1] if name == "lossless" else law[1]
            full, pair = radius(name, policy, gen)
            for i, values in enumerate(np.linalg.eigvalsh(gram)):
                assert values.min() > -1e-12 and sum(values > 1e-10) == ranks[i]
                yield dict(
                    seed=seed,
                    system=name,
                    policy=policy,
                    command="ABC"[i],
                    rank=ranks[i],
                    radius=full,
                    paired_radius=pair,
                    **{f"lambda_{j + 1}": v for j, v in enumerate(values)},
                )


if __name__ == "__main__":
    data = list(geometry())
    write_csv(OUT / "motifs_geometry.csv", data)
    print(len(data), "command spectra")
    for name in ("plus", "lossy"):
        rows = [
            r
            for r in data
            if r["seed"] in SEEDS
            and r["system"] == name
            and r["policy"] == "two"
            and r["command"] == "C"
        ]
        print(
            name, np.mean([r["radius"] for r in rows]), np.mean([r["paired_radius"] for r in rows])
        )
