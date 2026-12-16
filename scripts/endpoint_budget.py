"""Compare late-data selectors at a fixed total measurement budget."""

import csv
import time
from functools import cache
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint_select as s, endpoint_tournament as tour
from scripts.endpoint_noisy import POWER, ROOT
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT

p = s.p
PILOT = 47991
FIELDS = p.FIELDS + ("ripple", "mixture", "equilibrium")
INDICES = (1, 3, 5)
TIMES = np.array([p.QUERIES[j] for j in INDICES])
DRIFT = p.METHODS.index("drift")
POLICIES = ("direct", "guard", "roll")
PRIOR = OUT / "endpoint_select_replication/prior.csv"


def system(seed, j, name):
    if name in p.FIELDS:
        c, H, params = p.system(seed, j, name)
        return lambda x, t: p.motion(x, t, c, H)[0], np.r_[c, params]
    rng = np.random.default_rng([47993, seed, FIELDS.index(name) - len(p.FIELDS)])
    if name == "equilibrium":
        a, rate = rng.random(), rng.uniform(0.35, 1.35)

        def motion(x, t):
            z = (x - a + 0.5) % 1 - 0.5
            return np.arctan2(np.exp(rate * t) * np.sin(np.pi * z), np.cos(np.pi * z)) / np.pi - z

        return motion, np.r_[a, rate]
    if name == "ripple":
        freq, amp, phase = (7, 11, 15), (0.32, 0.13, 0.08), rng.random(3)
        c = rng.uniform(0.8, 1.3)
    else:
        freq = (rng.integers(1, 9),)
        amp = (np.exp(rng.uniform(np.log(0.005), np.log(0.60))),)
        phase = (rng.random(),)
        c = rng.uniform(0.08, 0.42)

    def transform(x):
        value, slope = x.copy(), np.ones_like(x)
        for k, u, v in zip(freq, amp, phase, strict=True):
            a = 2 * np.pi * (x * k + v)
            value += u / (2 * np.pi * k) * np.sin(a)
            slope += u * np.cos(a)
        return value, slope

    return lambda x, t: p.motion(x, t, c, transform)[0], np.r_[c, freq, amp, phase]


def roll(d, x, r, t):
    """Evaluate a periodic linear displacement repeatedly, then interpolate the last step."""
    prediction = np.empty((d.shape[0], len(x)))
    size = d.shape[1]
    for k in range(d.shape[0]):
        for j in range(len(x)):
            z = x[j]
            count = int(r[j] / t)
            for step in range(count + 1):
                u = z * size
                i = int(np.floor(u))
                f = u - i
                dx = (1 - f) * d[k, i % size] + f * d[k, (i + 1) % size]
                z += dx if step < count else (r[j] / t - count) * dx
            prediction[k, j] = z - x[j]
    return prediction


def evaluate(d, x):
    u = (x % 1) * len(d)
    a = u.astype(int)
    return d[a % len(d)] * (1 - (u - a)) + d[(a + 1) % len(d)] * (u - a)


def comparison(d, x, r, y, b, t):
    """Use the same observations in both terms and store the pointwise scores against drift."""
    n = len(x)
    size = d.shape[1]
    edges = np.column_stack((d + np.arange(size) / size, d[:, 0] + 1))
    require(np.all(np.diff(edges) > 0), "Noninvertible map")
    c = d - b * t
    rhs = (y - r * b) * p.window(r - t)
    lhs = (y - r * b) * p.window(r)

    def average(values, weights):
        u = (values % 1) * size
        i = u.astype(int)
        w = (u - i) * weights
        return (
            np.bincount(i % size, weights - w, minlength=size)
            + np.bincount((i + 1) % size, w, minlength=size)
        ) / n

    common = average(x, rhs)
    ref, jac = s.pullback(x, edges[DRIFT])
    moments = tour.integrals(c)
    records = np.empty((len(d), n))
    for k, edge in enumerate(edges):
        inv, rho = s.pullback(x, edge)
        moments[k] += average(inv, lhs * rho) - common
        f = d[k] - d[DRIFT]
        constant = tour.integrals(c[k] + c[DRIFT]) @ f
        records[k] = (
            constant
            + lhs * (rho * evaluate(f, inv) + jac * evaluate(f, ref))
            - 2 * rhs * evaluate(f, x)
        )
    values = tour.signs(moments @ c.T)
    np.testing.assert_allclose(values[:, DRIFT], records.mean(1), rtol=1e-8, atol=1e-16)
    differences = d[:, None] - d
    distance = np.sum(differences * tour.integrals(differences), axis=-1)
    direct, largest = tour.decide(distance, values)
    se = records.std(1, ddof=1) / np.sqrt(n)
    guard = direct if values[direct, DRIFT] < -2.5 * se[direct] else DRIFT
    return (direct, guard), dict(
        margins=records, values=values, se=se, loss_radius=largest, distance=distance
    )


def choose(d, x, r, y, b, t, rollout):
    direct, extra = comparison(d, x, r, y, b, t)
    pred = rollout(d, x, r, t)
    scores = np.mean((pred - y) ** 2, axis=1)
    require(np.isfinite(scores).all(), "Nonfinite rollout")
    return (*direct, scores.argmin()), extra | dict(rollouts=pred, late=scores)


def fit(x, r, labels, raw, tag):
    n = len(x)
    b = r @ labels / (r @ r)
    kmax = max(p.cutoff(n, 1.0), max(p.cutoff(n, t, 2.0) for t in TIMES))
    moments = p.moments(x, r, labels - r[:, None] * b, TIMES, kmax)
    raw[tag + "b"] = b
    raw[tag + "moments"] = moments
    panels = []
    for i, v in enumerate(b):
        estimates, stats, extra = p.panel(moments[..., i], v, TIMES, n)
        key = f"{tag}{i}_"
        raw[key + "estimates"] = estimates
        raw[key + "stats"] = np.array(stats)
        raw.update({key + k: a for k, a in extra.items()})
        maps = np.array([[s.adjust(d)[0][:-1] - p.START for d in group] for group in estimates])
        raw[key + "maps"] = maps
        panels.append(maps)
    return b, np.stack(panels)


def panel(seed, j, lookup, arch, rollout):
    n = 2**j
    rng = np.random.default_rng([47989, seed, j])
    x = rng.random(2 * n)
    r = 1 + rng.random(2 * n)
    noise = rng.standard_normal(2 * n)
    raw = dict(x=x, r=r, noise=noise, times=TIMES, starts=p.START)
    labels = []
    for field in FIELDS:
        flow, params = system(seed, j, field)
        clean = flow(x, r)
        raw[field + "_parameters"] = params
        raw[field + "_clean"] = clean
        labels.extend(clean + sig * noise for sig in p.NOISE)
    labels = np.column_stack(labels)
    raw["labels"] = labels
    tic = time.perf_counter()
    b, d = fit(x[:n], r[:n], labels[:n], raw, "half_")
    training = time.perf_counter() - tic
    tic = time.perf_counter()
    chosen = {}
    for i, maps in enumerate(d):
        for q, t in enumerate(TIMES):
            choice, detail = choose(maps[q], x[n:], r[n:], labels[n:, i], b[i], t, rollout)
            chosen[i, q] = choice
            raw.update({f"{i}_{q}_{k}": v for k, v in detail.items()})
    validation = time.perf_counter() - tic
    tic = time.perf_counter()
    _, full = fit(x, r, labels, raw, "full_")
    refit = time.perf_counter() - tic
    rows = []
    for f, field in enumerate(FIELDS):
        target = system(seed, j, field)[0](p.START, TIMES[:, None])
        raw[field + "_target"] = target
        for ni, sigma in enumerate(p.NOISE):
            i = 2 * f + ni
            for q, t in enumerate(TIMES):
                first, second = np.mean((np.stack([d[i, q], full[i, q]]) - target[q]) ** 2, axis=-1)
                errors = np.r_[first, second]
                require(np.isfinite(errors).all() and min(errors) > 0, "Invalid error")
                policies = dict(zip(POLICIES, chosen[i, q], strict=True))
                policies["prior"] = p.METHODS.index(lookup[n, sigma, INDICES[q]])
                for a, name in enumerate(p.METHODS):
                    rows.append(
                        dict(
                            seed=seed,
                            n=n,
                            total=2 * n,
                            field=field,
                            noise=sigma,
                            q=q,
                            t=t,
                            method=name,
                            half=first[a],
                            full=second[a],
                            late=raw[f"{i}_{q}_late"][a],
                            margin=raw[f"{i}_{q}_values"][a, DRIFT],
                            se=raw[f"{i}_{q}_se"][a],
                            **{key: a == v for key, v in policies.items()},
                        )
                    )
    arch.save(str(j), **raw)
    costs = dict(n=n, training_s=training, validation_s=validation, refit_s=refit)
    print(seed, arch.replay, len(rows), costs, flush=True)
    return rows, costs


def run(seed, name, replay, protocol=()):
    import numba

    with PRIOR.open() as stream:
        lookup = {
            (int(r["n"]), float(r["noise"]), int(r["q"])): r["method"]
            for r in csv.DictReader(stream)
        }
    arch = Archive(name, replay)
    rows, costs = [], []
    for j in POWER[:3]:
        a, b = panel(seed, j, lookup, arch, compiled_rollout())
        rows.extend(a)
        costs.append(b)
    require(len(rows) == 1080, "Missing cases")
    arch.finish(
        dict(scores=rows, timing=costs),
        [
            Path(__file__),
            Path(p.__file__),
            Path(p.lower.__file__),
            Path(s.__file__),
            Path(tour.__file__),
            PRIOR,
            ROOT / "notes/endpoint_budget.md",
            *protocol,
        ],
        seed=seed,
        numba=numba.__version__,
        numpy=np.__version__,
    )


@cache
def compiled_rollout():
    from numba import njit

    return njit(roll)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(PILOT, "endpoint_budget_pilot", parser.parse_args().replay)
