"""A paired finite-sample test of shifting late observations to much earlier times."""

import argparse
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import endpoint_rate_check as lower
from scripts.endpoint_study import Archive
from src.pilot import ROOT

PILOT = 47491
POWER = (10, 13, 16, 19)
FIELDS = ("smooth", "small", "large")
NOISE = (0.01, 0.05)
GRID = 4096
PROBES = 256
CELLS = np.arange(0, GRID, GRID // PROBES)
START = CELLS / GRID
QUERIES = (1 / 1024, 1 / 128, 1 / 32, 1 / 8, 1 / 4, 1 / 2)
METHODS = ("shared", "narrow", "wide", "fixed", "half", "split", "euler", "ode", "drift", "zero")


def system(seed, j, field):
    if field == "smooth":
        rng = np.random.default_rng([47479, seed])
        phases = rng.random(3)
        speed = rng.uniform(0.20, 0.32)

        def transform(x):
            value, slope = x.copy(), np.ones_like(x)
            for i, amp in enumerate((0.25, 0.12, 0.07), 1):
                angle = 2 * np.pi * (i * x + phases[i - 1])
                value += amp / (2 * np.pi * i) * np.sin(angle)
                slope += amp * np.cos(angle)
            return value, slope

        return speed, transform, phases

    case = ("small", "large").index(field)
    n = 2**j
    k = int(np.ceil(n ** (1 / 7) if case == 0 else (n / 4) ** 0.2))
    speed = 0.1 if case == 0 else 0.2 / k
    signs = np.random.default_rng([47483, seed, j, case]).choice([-1.0, 1.0], k)

    def transform(x):
        u = x * k
        slot = np.floor(u).astype(int)
        z = u - slot
        a = 0.08 * signs[slot % k] / (speed * k**2)
        return x + (a / k) * lower.bump(z), 1 + a * lower.derivative(z)

    return speed, transform, signs


def motion(x, t, speed, transform):
    z, slope = transform(x)
    target = z + speed * t
    y = x + speed * t
    for _ in range(10):
        v, d = transform(y)
        err = v - target
        if np.max(np.abs(err)) < 5e-14:
            break
        y -= err / d
    else:
        raise ValueError("Inverse did not converge")
    return y - x, speed / slope


def cutoff(n, t, scale=1.0):
    return max(1, round(scale * max(n ** (1 / 7), (n * t**2) ** 0.2)))


def window(r):
    z = np.clip(2 * (r - 1), 0.0, 1.0)
    return 12 * z * (1 - z)


def moments(x, t, residual, query, kmax):
    """Positive-frequency empirical moments for the two halves and every response column."""
    n = len(t)
    bands = np.arange(2 * kmax)
    z = 2 * (t - 1)
    derivative = np.where((z > 0) & (z < 1), -24 * (1 - 2 * z), 0.0)
    weights = np.column_stack((window(t), derivative, window(t[:, None] - query)))
    sums = np.zeros((2, len(bands), weights.shape[1], residual.shape[1]), complex)
    for h in range(2):
        for start in range(h * n // 2, (h + 1) * n // 2, 4096):
            ix = slice(start, min(start + 4096, (h + 1) * n // 2))
            a = -2 * np.pi * bands[:, None] * x[ix]
            data = weights[ix, :, None] * residual[ix, None, :]
            flat = data.reshape(a.shape[1], -1)
            val = np.cos(a) @ flat + 1j * (np.sin(a) @ flat)
            sums[h] += val.reshape(sums[h].shape)
    return sums * (2 / n)


def series(coeff, k):
    require(coeff.shape[0] >= 2 * k and 2 * k < GRID // 2, "Insufficient frequency range")
    scale = np.minimum(1.0, 2.0 - np.arange(2 * k) / k)
    return np.fft.irfft(coeff[: 2 * k] * scale, n=GRID, norm="forward")


def coordinate(coeff, k):
    u = series(coeff, k)
    slope = 1 + GRID * (np.roll(u, -1) - u)
    clip = np.clip(slope, 0.25, 4.0)
    cumulative = np.r_[0.0, np.cumsum(clip)]
    axis = cumulative / cumulative[-1]
    require(np.all(np.diff(axis) > 0.0), "Nonmonotone adjusted map")
    return axis, np.mean(clip != slope)


def shifted(base, late, b, t, k):
    axis, clipped = coordinate(base, k)
    dest = axis[CELLS] + t * b + series(late - base, k)[CELLS]
    offset = np.floor(dest)
    answer = np.interp(dest - offset, axis, np.arange(GRID + 1) / GRID) + offset
    return answer - START, clipped


def rk4(rate, t, resolution):
    n = int(np.ceil(resolution * t))
    h = t / n
    x = START.copy()

    def v(z):
        u = GRID * z
        j = np.floor(u).astype(int)
        f = u - j
        return rate[j % GRID] * (1 - f) + rate[(j + 1) % GRID] * f

    for _ in range(n):
        a = v(x)
        b = v(x + 0.5 * h * a)
        c = v(x + 0.5 * h * b)
        d = v(x + h * c)
        x += h / 6 * (a + 2 * b + 2 * c + d)
    return x - START


def panel(m, b, query, n):
    avg = m.mean(0)
    kv = cutoff(n, 0.0)
    axis, frac = coordinate(avg[:, 0], kv)
    slope = GRID * np.diff(axis)
    rate = (b + series(avg[:, 1], kv)) / (0.5 * (slope + np.roll(slope, 1)))
    outputs = np.empty((len(query), len(METHODS), PROBES))
    checks = np.empty((len(query), PROBES))
    stats = []
    for j, t in enumerate(query):
        k = cutoff(n, t)
        cases = (
            (avg, avg, k),
            (avg, avg, cutoff(n, t, 0.5)),
            (avg, avg, cutoff(n, t, 2.0)),
            (avg, avg, cutoff(n, 1.0)),
            (m[0], m[0], k),
            (m[0], m[1], k),
        )
        for i, (base, late, bw) in enumerate(cases):
            outputs[j, i], clipped = shifted(base[:, 0], late[:, j + 2], b, t, bw)
            stats.append((j, i, bw, clipped))
        outputs[j, 6] = t * rate[CELLS]
        outputs[j, 7] = rk4(rate, t, 128)
        checks[j] = rk4(rate, t, 256)
        outputs[j, 8] = t * b
        outputs[j, 9] = 0.0
        for i in range(6, 10):
            stats.append((j, i, kv if i < 8 else 0, frac if i < 8 else 0.0))
    require(np.isfinite(outputs).all() and np.isfinite(checks).all(), "Nonfinite forecast")
    return outputs, stats, dict(rate=rate, tighter=checks)


def experiment(seed, j, arch):
    tic = time.perf_counter()
    n = 2**j
    rng = np.random.default_rng([47473, seed, j])
    x = rng.random(n)
    r = 1 + rng.random(n)
    noise = rng.standard_normal(n)
    query = np.r_[QUERIES, n ** (-1 / 7)]
    raw = dict(x=x, r=r, noise=noise, start=START, query=query)
    labels = []
    for name in FIELDS:
        speed, H, params = system(seed, j, name)
        truth, rate = motion(START, query[:, None], speed, H)
        data, _ = motion(x, r, speed, H)
        raw[name + "_system"] = np.r_[speed, params]
        raw[name + "_target"] = truth
        raw[name + "_velocity"] = rate
        raw[name + "_data"] = data
        labels.extend(data + s * noise for s in NOISE)
    labels = np.column_stack(labels)
    setup = time.perf_counter() - tic
    tic = time.perf_counter()
    b = r @ labels / (r @ r)
    kmax = max(cutoff(n, 1.0), max(cutoff(n, t, 2.0) for t in query))
    m = moments(x, r, labels - r[:, None] * b, query, kmax)
    prep = time.perf_counter() - tic
    raw.update(labels=labels, b=b, moments=m)
    rows = []
    for column in range(len(b)):
        field, idx = divmod(column, len(NOISE))
        name = FIELDS[field]
        tic = time.perf_counter()
        pred, stats, details = panel(m[..., column], b[column], query, n)
        elapsed = time.perf_counter() - tic
        tag = f"{name}_{idx}_"
        raw.update({tag + k: v for k, v in details.items()})
        raw[tag + "predictions"] = pred
        miss = pred - raw[name + "_target"][:, None, :]
        vmse = np.mean((details["rate"][CELLS] - raw[name + "_velocity"]) ** 2)
        error = np.max(np.abs(pred[:, 7] - details["tighter"]), axis=1)
        for qi, i, k, clipped in stats:
            t = query[qi]
            rows.append(
                dict(
                    seed=seed,
                    n=n,
                    field=name,
                    noise=NOISE[idx],
                    q=qi,
                    t=t,
                    method=METHODS[i],
                    cutoff=k,
                    clipped=clipped,
                    mse=np.mean(miss[qi, i] ** 2),
                    reference=min(t**2 * n ** (-4 / 7), t ** (0.4) * n ** (-0.8)),
                    velocity_mse=vmse,
                    solver_delta=error[qi],
                    setup_s=setup,
                    moments_s=prep,
                    panel_s=elapsed,
                )
            )
    arch.save(str(j), **raw)
    print(seed, j, len(rows), setup, prep, flush=True)
    return rows


def run(seed, name, replay, protocol):
    arch = Archive(name, replay)
    rows = [r for j in POWER for r in experiment(seed, j, arch)]
    require(len(rows) == 1680, "Incomplete panel")
    arch.finish(
        dict(scores=rows),
        [Path(__file__), Path(lower.__file__), ROOT / "notes/endpoint_noisy.md", *protocol],
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(PILOT, "endpoint_noisy", parser.parse_args().replay, [])
