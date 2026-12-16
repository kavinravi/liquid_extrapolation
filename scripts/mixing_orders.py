"""Distribution of command interaction order and finite bounds after first square exit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import bdtr

from harness.storage import require
from scripts import mixing_width as base
from study.run import configure

w = base.w
NAME = "mixing_orders"
PANELS = {"mild": (0.75, 64, 128), "strong": (3.0, 128, 512)}
STEPS = 64


def exit_stats(q, phi2, A):
    # The unaveraged half-period column represents a single sign. Split it equally.
    r = len(q) - 1
    tail = q[1:, r + 1 :]
    rows = 4 * tail.sum(1) - 2 * tail[:, -1]
    mass = rows.sum()
    peak = tail.max() / 2
    initial = (rows @ phi2[1:] + mass * min(1, 64 / (A * (r + 1)) ** 4)) / 2
    # Uniform bound for a newly changed coordinate, for every future step.
    B = phi2[0] + 2 * phi2[1:].sum() + 128 / (3 * A**4 * r**3)
    c = 2 * np.sqrt(2) / A
    index = max(1, int(np.ceil(np.sqrt(c * mass / (2 * peak))))) if peak else 1
    cap = B * ((2 * index - 1) * peak + c * mass / index)
    return mass, peak, min(initial, mass), min(cap, mass)


def marked(r, A, steps, store=None, extra=1.0):
    """Index each state plane by count of no-mark steps. Every first exit has a mark."""
    op = w.Square(r, A, extra)
    phi = w.characteristic(A * np.arange(r + 1))
    D = ((phi[:, None] + phi) / 2) ** 2
    rho2 = D[1, 0]
    require(A in (0.75, 3.0) and D[1:].max() == rho2, "Unsupported mark bound")
    states = np.array([w.start(r)])
    size = steps + 1
    lost = np.zeros((size, size, 4))
    tic = perf_counter()
    for t in range(1, size):
        gap = clip = 0.0
        updated = np.zeros((t + 1, r + 1, r + 1))
        for j, p in enumerate(states):
            q, defect, clipped = op.forward(p)
            lost[t, j] = exit_stats(q, phi**2, A)
            blind = p * D
            active = w.retained(q) - blind
            gap += defect
            clip += clipped - 4 * active[active < 0].sum()
            np.maximum(active, 0, out=active)
            updated[j] += active
            updated[j + 1] += blind
        states = updated
        if store:
            store(t, states, lost[t, :t])
        masses = 4 * states[:, 1:].sum((1, 2))
        total = masses.sum() + lost[:, :, 0].sum()
        require(
            abs(total - 1) < 1e-10 and abs(masses[-1] - rho2**t) < 1e-12 and gap + clip < 1e-10,
            "Marked mass defect",
        )
        row = dict(
            t=t,
            radius=r,
            half=op.half,
            survival=masses.sum(),
            drift=total - 1,
            alias=t * op.alias,
            clipped=clip,
            gap=gap,
            elapsed_s=perf_counter() - tic,
        )
        yield row, masses, lost[1 : t + 1, : t + 1], rho2


def bounds(masses, lost, rho2, alias):
    """Return lower and upper CDFs for mark count, from exact survival and censored exits."""
    t = len(masses) - 1
    mu, _, initial, cap = lost.transpose(2, 0, 1)
    remaining = np.arange(t - 1, -1, -1)[:, None]
    weight = 2 * (1 - np.exp2(-remaining.astype(float)))
    extra = np.minimum(remaining * mu * rho2, weight * initial + (remaining - weight) * cap)
    # Tabulate the independent-coin tail using the equivalent failure count.
    n = np.arange(t + 1)[None, :]
    k = np.arange(t + 1)[:, None]
    coin = bdtr(np.maximum(n - k, 0), n, 1 - rho2)
    coin[k > n] = 0
    at_least = masses + mu.sum(0)
    low = at_least[::-1].cumsum()
    high = low.copy()
    for j in range(1, t + 1):
        need = np.arange(j, 0, -1)
        allow = np.minimum(extra[:, :j] / need, mu[:, :j] * coin[need, remaining])
        high[t - j] += allow.sum()
    high = np.minimum.accumulate(high[::-1])[::-1]
    require(
        np.all(low <= high + 1e-10) and abs(low[-1] - 1) < 1e-10 and abs(high[0] - rho2**t) < 1e-10,
        "Inconsistent interaction bounds",
    )
    return np.clip(low - alias, 0, 1), np.clip(high + alias, 0, 1)


def compute(archive, panels=PANELS, steps=STEPS):
    rows, diagnostics = [], []
    for panel, (A, small, large) in panels.items():
        prior = {}
        for r in (small, large):

            def store(t, p, exits):
                archive.save(f"{panel}_{r}_{t}", energy=p, exits=exits)

            for stats, masses, lost, rho2 in marked(r, A, steps, store, 1.25 if r == small else 1):
                t = stats["t"]
                lo, hi = bounds(masses, lost, rho2, stats["alias"])
                tag = dict(panel=panel, t=t)
                if r == small:
                    prior[t] = lo, hi
                else:
                    lo = np.maximum(lo, prior[t][0])
                    hi = np.minimum(hi, prior[t][1])
                    require(np.all(lo <= hi + 1e-10), "Disjoint interaction intervals")
                    for d in range(t + 1):
                        rows.append(tag | dict(order=d, lower=lo[d], upper=max(lo[d], hi[d])))
                diagnostics.append(
                    tag
                    | stats
                    | dict(
                        max_width=max(hi - lo),
                        single_lower=1 - hi[:-1].mean(),
                        single_upper=1 - lo[:-1].mean(),
                    )
                )
                if t % 8 == 0:
                    print(panel, r, t, max(hi - lo), round(stats["elapsed_s"], 2), flush=True)
    return dict(bounds=rows, numerical=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    archive = base.Archive(NAME, args.replay)
    tables = compute(archive)
    sources = [
        Path(__file__),
        Path(base.__file__),
        Path(w.__file__),
        base.ROOT / f"notes/{NAME}.md",
    ]
    if args.replay:
        env = json.loads((archive.out / "manifest.json").read_text())["environment"]
        require(
            env["scipy"] == scipy.__version__ and env["numpy_version"] == np.__version__,
            "Changed transform environment",
        )
    else:
        env = base.environment("cpu") | dict(scipy=scipy.__version__, numpy_version=np.__version__)
    archive.finish(tables, sources, steps=STEPS, environment=env)
    print(len(tables["bounds"]), len(tables["numerical"]))
