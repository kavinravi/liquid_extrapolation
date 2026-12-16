"""One pulse to distinguish two input channels when the better choice may reverse."""

import numpy as np
from scipy.special import gammainc, ndtr

from contexts import COUNT, NOISE
from harness.storage import require

LAWS = {"direct": (1, 0), "cascade": (2, 0), "deep": (3, 0), "transport": (1, 0.2)}
ORDERS = ("flip", "stable")
PROBES = {"one": 1, "two": 2, "three": 3, "full": COUNT, "tied": COUNT}
H = 0.2
DEADLINES = np.array([0.3, 0.8, 1.6, 0.8, 1.6])
GRIDS = ("short", "long", "far", "split", "fine")
SIZE = 256


def draws(seed, n=SIZE):
    rng = np.random.default_rng([95720, seed])
    # A pair has identical nuisance parameters, and opposite channel assignments.
    return (
        rng.uniform(1.1, 2, n),
        rng.uniform(2.8, 4.6, n),
        rng.uniform(0.43, 0.57, n),
        rng.normal(size=(n, COUNT)),
    )


def branch(law, params, order, times):
    k, delay = LAWS[law]
    slow, fast, cross, _ = params
    require(order in ORDERS, "Invalid order")
    gain = gammainc(k, slow * (cross - delay)) / gammainc(k, fast * (cross - delay))
    age = np.maximum(np.asarray(times) - delay, 0)
    f, s = gammainc(k, fast[:, None] * age), gammainc(k, slow[:, None] * age)
    if order == "stable":
        f0 = gammainc(k, fast * H)
        s0 = gammainc(k, slow * H)
        scale = (gain * f0 - s0) / (f0 - s0)
        return scale[:, None] * f, scale[:, None] * s
    return gain[:, None] * f, s


def contrasts(law, params, order):
    f, s = branch(law, params, order, DEADLINES)
    target = f - s
    require(
        (target[:, 0] > 0).all()
        and (np.sign(target[:, 1:]) == (-1 if order == "flip" else 1)).all(),
        "Assignment does not match advertised order",
    )
    times = H * np.arange(COUNT + 1)
    a, b = branch(law, params, order, times)
    common = np.diff(a + b, axis=1)
    pulse = np.diff(a - b, axis=1)
    return target, pulse, common


def panel(law, params):
    flipped, stable = (contrasts(law, params, k) for k in ORDERS)
    stop = 1 + int(law == "transport")
    # Equal in real arithmetic. Leave no bit of the hidden order in the shared prefix.
    np.testing.assert_allclose(
        flipped[1][:, :stop], stable[1][:, :stop], atol=1e-14, rtol=0
    )
    stable[1][:, :stop] = flipped[1][:, :stop]
    return flipped, stable


def observe(probe, pulse, common):
    # Stack the two possible readings only for scoring, never as model inputs.
    if probe == "tied":
        return np.stack((common, common))
    x = pulse[:, : PROBES[probe]]
    return np.stack((x, -x))


def floor(clean):
    """Bayes error when given both noiseless trajectories, without the assignment."""
    return ndtr(-np.linalg.norm((clean[0] - clean[1]) / 2, axis=1) / NOISE).mean()


def pulse_sum(probe):
    if probe == "tied":
        return np.zeros((len(GRIDS), COUNT))
    index = np.arange(PROBES[probe])
    return np.clip(DEADLINES[:, None] / H - index, 0, 1)


def error_map(matrix, clean, target):
    """Integrate over iid normal measurement error for any fixed linear prediction."""
    d = np.linalg.norm(matrix, axis=1)
    numerator = (clean @ matrix.T) * np.sign(target)
    margin = np.divide(numerator, NOISE * d, out=np.zeros_like(numerator), where=d > 0)
    return ndtr(-margin)
