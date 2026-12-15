"""Check the response and derivative along a fixed curve of quadrature tests."""

import math

import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

BETA = (0.5, 0, 0)
PROBES = ((1, 4), (2, 8), (2, 6), (2, 8))  # prefix length and angle denominator


def leading(probe):
    k, den = PROBES[probe]
    a = mp.pi / den
    w = [1, mp.expj(-a), 2 * mp.cos(a), 2 * mp.cos(a)][probe]
    phi = mp.phi
    z, v, j = k, 1, 0
    total = first = mp.mpf(0)
    while True:
        j += 1
        if j % 2:
            term = mp.im(w * mp.expj((k + 1 - 2 * (z + v)) * a))
            total += phi ** (2 - j) * term
            if j == 1:
                first = total
            v = (z + v) % den
        else:
            z = (z + v) % den
            if (z, v) == (k % den, 1):
                break
        assert j < 1024
    scale = -mp.pi / (2 * mp.sqrt(5))
    h = scale * total / (1 - phi ** (-j))
    return (h * abs(w) ** 2, h * (1 + (probe >= 2)), scale * first * (probe != 1))


def prefix(probe, theta, d):
    k, den = PROBES[probe]
    alpha = mp.pi / den
    z, w, v = mp.expj(theta), 0, mp.expj(alpha)
    q = qw = mp.mpf(0)
    for j in range(k):
        c = d if j == 0 or probe >= 2 else 0
        s = mp.sqrt(1 - c * c)
        z, w = s * v * z - c * w, c * z + s * mp.conj(v) * w
        inc = c * c * (1 - q - qw)
        q += inc
        qw += inc
    f = theta + k * alpha
    return (z, v, w), [f + mp.arg(z * mp.expj(-f)), alpha], q, c * c


def terminal(n, probe, d, theta, beta):
    k = PROBES[probe][0]
    (z, v, w), phase, q, local = prefix(probe, theta, d)
    state = [z, v]
    for j in range(n - k):
        y = j % 2
        x = 1 - y
        r = abs(state[y])
        u = state[y] / r
        g = 1 + beta[0] * (r * r - 1) - beta[1] * q * x - beta[2] * local * (j == 0)
        c, s = mp.cos_sin(mp.pi / 2 * r * g)
        a = u * state[x]
        state[x], w = s * a - c * w, c * state[x] + s * mp.conj(u) * w
        phase[x] += phase[y] + mp.arg(state[x] * mp.conj(a))
    z, v = state
    assert abs(abs(z) ** 2 + abs(v) ** 2 + abs(w) ** 2 - 2) < mp.eps * (200 * n)
    assert abs(mp.expj(sum(phase)) - z * v / abs(z * v)) < mp.eps * mp.phi**n * (200 * n)
    return sum(phase), mp.re(z * v)


def anchor(n, probe, d, start=None):
    k, den = PROBES[probe]
    m = n - k
    slope = int(mp.fibonacci(m + 2))
    offset = k * slope + int(mp.fibonacci(m + 1))
    # Pick the smaller lift at a tie.
    lift = (2 * offset - den + 2 * den - 1) // (4 * den)
    target = (4 * lift + 1) * mp.pi / 2
    theta = (target - offset * mp.pi / den) / slope if start is None else start
    history = []
    for _ in range(32):
        value, y = terminal(n, probe, d, theta, BETA)
        gap = value - target
        if abs(gap) < 1024 * mp.eps * mp.phi**n:
            assert abs(y) < 2048 * mp.eps * mp.phi**n
            return theta, target, history + [(theta, gap)]
        if history:
            slope = (gap - history[-1][1]) / (theta - history[-1][0])
        history.append((theta, gap))
        theta -= gap / slope
    raise ArithmeticError((n, probe, d, history))


def measure(n, probe, d, kind, twice=False):
    row = leading(probe)
    m = n - PROBES[probe][0]
    # Resolve oscillations even when the unwrapped gap is exponentially large.
    step = mp.mpf("1e-19") / max(1, d**3 * mp.phi**m)
    offsets = (0, -1, 1, -0.5, 0.5) if twice else (0, -1, 1)
    raw = {}
    responses = {}
    center = None
    for i, off in enumerate(offsets):
        x = d * mp.exp(step * off)
        theta, target, log = anchor(n, probe, x, center)
        if i == 0:
            center = theta
        raw[f"root{i}"] = np.array([[str(z) for z in t] for t in log], dtype="S")
        values = []
        for which, change in enumerate((mp.mpf("0.25"), d**3)):
            for j in range(3):
                beta = list(BETA)
                beta[j] += change
                value, y = terminal(n, probe, x, theta, beta)
                values.append([str(t) for t in (x, theta, target, change, value, y)])
                responses[off, which, j] = value - target
        raw[f"data{i}"] = np.array(values, dtype="S")
    rows = []
    for which, change in enumerate((mp.mpf("0.25"), d**3)):
        scale = d**3 * mp.phi**m * change
        for j in range(3):

            def diff(h):
                return (responses[h, which, j] - responses[-h, which, j]) / (2 * h * step * scale)

            observed = responses[0, which, j] / scale
            derivative = diff(1)
            rows.append(
                dict(
                    n=n,
                    probe=probe,
                    kind=kind,
                    d=str(d),
                    shift=("fixed", "shrinking")[which],
                    coefficient="HQL"[j],
                    predicted=float(row[j]),
                    observed=float(observed),
                    derivative=float(derivative),
                    gap=float(abs(row[j] - observed)),
                    slope_gap=float(abs(3 * row[j] - derivative)),
                    angle=str(responses[0, which, j]),
                    repeat=float(abs(diff(0.5) - derivative)) if twice else "",
                    shoots=len(raw["root0"]),
                    dps=mp.mp.dps,
                    step=str(step),
                )
            )
    return rows, raw


def run():
    raw = ROOT / "results/local/phase_sensitivity/raw"
    dest = OUT / "phase_sensitivity"
    raw.mkdir(parents=True)
    dest.mkdir()
    scores = []
    for n in (18, 30, 42, 66, 114, 210):
        with mp.workdps(108 + math.ceil(0.21 * n)):
            for kind, d in (
                ("critical", mp.root(mp.phi**-n / 4, 3)),
                ("large", mp.phi ** (-mp.mpf(n) / 6)),
            ):
                for probe in range(4):
                    rows, values = measure(n, probe, d, kind, twice=n == 210)
                    scores.extend(rows)
                    np.savez_compressed(raw / f"{n}-{kind}-{probe}.npz", **values)
                    print(
                        n,
                        kind,
                        probe,
                        max(r["gap"] for r in rows),
                        max(r["slope_gap"] for r in rows),
                        flush=True,
                    )
    assert len(scores) == 288
    write_csv(dest / "scores.csv", scores)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files["scores.csv"] = file_hash(dest / "scores.csv")
    paths = ["scripts/phase_sensitivity.py", "notes/phase_tradeoff_test.md"]
    write_json(
        dest / "manifest.json", dict(sources={p: file_hash(ROOT / p) for p in paths}, files=files)
    )


if __name__ == "__main__":
    run()
