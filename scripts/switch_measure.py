"""Compare adaptive and fixed scalar designs with matched numbers of noisy readings."""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.linalg import expm, logm

import motifs
from harness.storage import require
from scripts import switch_active as active
from scripts import switch_cover
from scripts.switch_clock_fit import column

LAWS = (*motifs.SYSTEMS, "grid_plus", "grid_minus", "grid_free", "grid_loss")
CLOCKS = (0.35, 1.0)
BUDGETS = (0, 484, 4840, 32768)
SHAPES = ("adaptive", "triangular", "fork", "path", "complete")
METHODS = (
    "rotation",
    "weighted",
    "active_full",
    "active_skew",
    "fork_full",
    "fork_skew",
    "path_full",
    "path_skew",
    "complete_full",
    "complete_skew",
)
PAIRS = {
    "sign": ("plus", "minus"),
    "damping": ("lossless", "lossy"),
    "grid_sign": ("grid_plus", "grid_minus"),
    "grid_damping": ("grid_free", "grid_loss"),
}
DENSE = ("rotation", "decay")
EYE = np.eye(4)
SIGMA = 0.1
TOL = 2e-6
DEPTH = 81


def plant(seed, law):
    """Only the measurement and scoring code sees the basis, rates and probe."""
    rng = np.random.default_rng([57609, seed])
    perm = rng.permutation(3)
    if law in motifs.SYSTEMS:
        obj = motifs.system(seed, law)
        a, g = motifs.physical(obj)
        word = tuple(int(i) for i in perm[motifs.letters(obj[-1])])
        return a[np.argsort(perm)], g, word, (0,)
    require(law in LAWS, "Unknown law")
    damped = law in PAIRS["grid_damping"]
    w = tuple(int(j) for j in rng.integers(0, 3, size=3 + damped))
    rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    b = switch_cover.pair(w, damped)[int(law in ("grid_minus", "grid_loss"))]
    return rotation @ logm(b) @ rotation.T, rotation[:, 0], w, ()


def pack(words):
    return np.array([list(w) + [-1] * (5 - len(w)) for w in words], dtype=np.int8).reshape(-1, 5)


def raw_columns(parents, labels, root):
    """The input words and all their one-step extensions were measured in full."""

    def table(prefix):
        return np.column_stack([labels[prefix + w] for w in parents])

    return dict(
        start=active.ball(labels[root]),
        basis=table(()),
        scales=np.ones(len(parents)),
        output=np.stack([table((a,)) for a in range(3)]),
    )


def acquire(steps, g, root, tau, shape, noise):
    require(shape in SHAPES and len(noise) in BUDGETS, "Unknown design")
    limit = {"triangular": 22, "complete": 484}.get(shape, 52)
    repeats = np.ones(limit, dtype=int)
    if len(noise):
        n, extra = divmod(len(noise), limit)
        repeats[:] = n
        repeats[:extra] += 1
    offsets = np.r_[0, repeats.cumsum()]
    calls, values = {}, {}
    words = []

    def ask(w, x):
        first = len(words)
        require(
            w not in calls
            and first + len(x) <= limit
            and len(w) <= 4 + len(root)
            and x.shape == (len(x), 4)
            and np.isfinite(x).all(),
            "Query budget",
        )
        require(np.max(np.abs(x @ x.T - 4 * np.eye(len(x)))) < 1e-10, "Invalid reset")
        sensor = column(steps, g, w)
        exact = x @ sensor
        lo, hi = offsets[first], offsets[first + len(x)]
        responses = np.repeat(exact, repeats[first : first + len(x)])
        if len(noise):
            responses += noise[lo:hi]
        y = (
            np.add.reduceat(responses, offsets[first : first + len(x)] - lo)
            / repeats[first : first + len(x)]
        )
        calls[w] = (x, sensor, exact, responses, y)
        words.extend([w] * len(x))
        if len(x) == 4:
            require(np.array_equal(x, 2 * EYE), "Unexpected frame")
            values[w] = y / 2
        return y

    tic = perf_counter()
    versions = {}
    if shape in ("triangular", "adaptive"):
        ortho = shape == "triangular"
        data, pivots = active.explore(ask, tau, ortho, root)
        if ortho:
            versions["rotation"] = data
        else:
            require(len(pivots) == 4, "Full-column comparison requires four selected parents")
            versions["weighted"] = data
            versions["active_full"] = versions["active_skew"] = raw_columns(pivots, values, root)
    else:
        if shape == "path":
            pivots = [root, (0,) + root, (1, 0) + root, (2, 1, 0) + root]
        else:
            levels = 2 if shape == "fork" else 4
            pivots = [w + root for j in range(levels) for w in product(range(3), repeat=j)]
        ask(root, 2 * EYE)
        for w in pivots:
            for a in range(3):
                ask((a,) + w, 2 * EYE)
        data = raw_columns(pivots, values, root)
        versions[shape + "_full"] = versions[shape + "_skew"] = data
    elapsed = perf_counter() - tic
    require(len(words) == limit, "Early termination in full-rank experiment")
    xs, sensors, exacts, responses, ys = zip(*calls.values(), strict=True)
    trace = dict(
        orders=pack(calls),
        directions=np.concatenate(xs),
        columns=np.stack(sensors),
        counts=np.array([len(x) for x in xs]),
        truth=np.concatenate(exacts),
        replies=np.concatenate(responses),
        means=np.concatenate(ys),
        repetitions=repeats,
        pivots=pack(pivots),
    )
    require(len(trace["replies"]) == (len(noise) or limit), "Unmatched sample count")
    return versions, trace, tuple(calls), elapsed


def population(rates, sensor, fit):
    """Exact second moments over 6^j possible input sequences at each length j."""
    times = np.array([0.37, 1.49])[:, None, None, None]

    def steps(a):
        return expm(times * a).reshape(6, 4, 4)

    a, b = steps(rates), steps(fit["rates"])
    block = np.block([[a, np.zeros_like(a)], [b - a, b]])
    v = np.r_[sensor, fit["sensor"] - sensor]
    moment = np.outer(v, v)
    result = np.empty((DEPTH + 1, 2))
    for i in range(DEPTH + 1):
        result[i] = np.trace(moment[:4, :4]), np.trace(moment[4:, 4:])
        moment = (block @ moment @ block.swapaxes(-1, -2)).mean(0)
    require(result.min() > -1e-11 and np.isfinite(result).all(), "Invalid population moment")
    return np.sqrt(np.maximum(0, result))


def targets(a, g, word):
    return np.stack(
        [
            column(expm(dt * a), g, w)
            for w, dt in ((word, 1.25), (word, 1.0), (word, 0.5), (word, 3.75), (word[::-1], 1.25))
        ]
    )


def score(a, g, word, tau, fit, calls, trace, goal):
    b, h = fit["rates"], fit["sensor"]
    forecast = targets(b, h, word)
    pop = population(a, g, fit)
    errors = np.linalg.norm(forecast - goal, axis=1)
    step = expm(b * tau)
    columns = np.stack([column(step, h, w) for w in calls])
    true = trace["columns"]

    def rms(y):
        return np.sqrt(np.average(np.sum(y * y, axis=1), weights=trace["counts"]))

    repeat, zero = rms(columns - true), rms(true)
    raw = np.repeat(columns, trace["counts"], axis=0)
    fit_labels = np.sum(raw * trace["directions"], axis=1)
    stats = fit["diagnostics"]
    metrics = dict(
        probe=errors[0],
        clock=errors[1],
        short=errors[2],
        long=errors[3],
        reverse=errors[4],
        mixed=pop[9, 1],
        chain=pop[27, 1],
        far=pop[81, 1],
        repeat=repeat,
        zero=zero,
        id_ok=bool(repeat < 0.5 * zero),
        measured=np.sqrt(np.mean((fit_labels - trace["means"]) ** 2)),
        generator=np.linalg.norm(b - a),
        sensor=np.linalg.norm(h - g),
        steps=int(stats[..., 2].max()),
        gap=stats[..., 3].max(),
    )
    require(np.isfinite(list(metrics.values())).all(), "Nonfinite fit")
    return metrics, dict(predictions=forecast, population=pop, fitted=columns, readings=fit_labels)
