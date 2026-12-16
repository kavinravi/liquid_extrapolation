"""Learn continuous translations from noisy short labelled histories."""

import numpy as np

from harness.storage import require
from scripts import link_test as lt
from scripts.clock_experiment import forward, rate_fit
from signed import H0

FAMILIES = ("smooth", "stress", "linear")
BASES = ("odd", "spline", "harmonic")
DESIGNS = ("ends", "middle", "spread")
LENGTHS = (64, 96, 128, 192, 256, 512, 1024, 2048, 4096)
GROUP = 16384
GRID = np.linspace(0, 1, 2049)
D = np.log(4)


def settings(seed):
    a = np.random.default_rng([41017, seed]).random(8)
    s = np.random.default_rng([41019, seed]).random(3)
    cfg = np.array(
        [
            -0.10 + 0.45 * a[0],
            -0.19 + 0.44 * a[1],
            3 + 19 * a[2],
            3.5 * a[3],
            -0.28 + 0.34 * a[4],
            5 + 25 * a[5],
            0.44 + 0.12 * a[7],
            2 * np.pi * s[0],
            0.02 + 0.04 * s[1],
        ]
    )
    return cfg, np.array([0.4 * 10 ** a[6], 0.4 * 10 ** s[2], lt.RATE])


def laws(x, z, cfg):
    eta, w, k, c, b, freq, p, phase, amp = cfg

    def g(x):
        return x * (1 + eta * x * x) + w * (x - np.sin(k * x) / k)

    t = 0.4 * g(x) / g(1) * 4 ** (p * z)
    v = t / np.sqrt(1 + c * t * t)
    smooth = v + b * (v - np.sin(freq * v) / freq)

    def h(t):
        u = np.abs(t) / lt.WIDTH
        a = np.clip(u - 1, 0, 1)
        angle = lt.OMEGA * np.log(np.maximum(np.abs(t), lt.WIDTH) / 0.4) + phase
        sine = np.sin(angle)
        cut = a * a * (3 - 2 * a)
        e = np.exp(amp * cut * sine)
        slope = e * (1 + amp * (6 * a * (1 - a) * u * sine + lt.OMEGA * cut * np.cos(angle)))
        return t * e, slope

    t = 0.4 * x
    m = 2.0**z
    line = t * m
    stress = line.copy()
    use = (z != 0) & ((z % 1 != 0) | (np.abs(t) * np.minimum(1, m) < 2 * lt.WIDTH))
    if np.any(use):
        target = np.broadcast_to(m, line.shape)[use] * h(t[use])[0]
        y = stress[use]
        for _ in range(12):
            pred, slope = h(y)
            delta = (pred - target) / slope
            y -= delta
            if np.max(abs(delta)) < 2e-15:
                break
        require(np.max(abs(h(y)[0] - target)) < 3e-14, "Changed detector did not invert")
        stress[use] = y
    out = np.array([smooth, stress, line])
    require(np.max(np.abs(out)) < 1, "Invalid probability")
    return out


def draws(seed, n=None):
    rng = np.random.default_rng([41011, seed] if n is None else [41013, seed, n])
    size = (3 * GROUP, 16) if n is None else (64, n)
    data = rng.random((3, *size))
    data[1] = 2 * data[1] - 1
    if n is None:
        return data, rng.random((GROUP, 1))
    return data


def record(data, z, config):
    cfg, rates = config
    flips, x, coin = data
    change = flips < -0.5 * np.expm1(-rates[:, None, None] * H0 * 4.0**z)
    change[:, :, 0] = flips[:, 0] < 0.5
    signs = np.cumprod(1 - 2 * change, axis=-1, dtype=np.int8)
    mu = laws(x, z, cfg)
    keys = np.where(coin < 0.5 + 0.5 * signs * mu, 1, -1).astype(np.int8)
    return signs, keys, mu


def regress(x, labels):
    flat = x.ravel()
    u = abs(flat)
    y = np.sign(flat)[:, None] * labels.reshape(3, -1).T
    slope, spline, harmonic, knots, coef = lt.fit(u, y)
    design = u[:, None] ** np.arange(1, 8, 2)
    odd = np.linalg.solve(design.T @ design, design.T @ y)
    fitted = lt.project((GRID[:, None] ** np.arange(1, 8, 2)) @ odd, GRID)
    interp = np.array([np.interp(GRID, GRID[::128], s) for s in spline])
    curves = np.stack((fitted, interp, harmonic))
    return curves, dict(odd=odd, knots=knots, harmonic=coef, slope=slope, curves=curves)


def logratio(y):
    return np.divide(np.log1p(y), y, out=np.ones_like(y), where=y != 0)


def transport(base, A, B, queries, shrink):
    """Integrate dA/B on piecewise-linear cells. The first cell is logarithmic."""
    x = GRID[1:]
    b = B[1:]
    a = A[1:]
    require(
        len(a) == len(b) == len(x) and b.min() > 0 and np.min(np.diff(a)) > 0, "Invalid transport"
    )
    frac = np.diff(b) / b[:-1]
    coeff = np.diff(a) / b[:-1]
    prior = shrink / np.log(2.0)
    mass = (1 - shrink) * coeff * logratio(frac) + prior * np.log(x[1:] / x[:-1])
    clock = np.r_[-np.cumsum(mass[::-1])[::-1], 0.0]
    require((np.diff(clock) > 0).all(), "Non-increasing clock")
    target = clock[None, :] - np.array(queries)[:, None]
    first = target < clock[0]
    k = np.searchsorted(clock, target).clip(1, len(clock) - 1) - 1
    d = frac[k]
    c = (1 - shrink) * coeff[k]
    dist = (x[k + 1] - x[k]) / x[k]
    goal = np.maximum(target - clock[k], 0.0)

    def elapsed(t):
        return c * t * logratio(d * t) + prior * np.log1p(dist * t)

    lo, hi = np.zeros_like(d), np.ones_like(d)
    for _ in range(45):
        t = 0.5 * (lo + hi)
        low = elapsed(t) < goal
        lo = np.where(low, t, lo)
        hi = np.where(low, hi, t)
    require(abs(elapsed(t) - goal).max() < 1e-10, "Transport inverse error")
    y = x[k] + (x[k + 1] - x[k]) * t
    speed = (1 - shrink) * a[0] / b[0] + prior
    y[first] = x[0] * np.exp((target[first] - clock[0]) / speed)
    result = np.zeros((len(queries), len(GRID)))
    result[:, 1:] = np.interp(y, GRID, base)
    return result


def composition(base, upper, queries, middle=None):
    g = np.interp(base, upper, GRID)
    mid = np.interp(base, middle, GRID) if middle is not None else None
    out = []
    for q in queries:
        t = q % 1
        if mid is None:
            a, b = GRID, g
        elif t <= 0.5:
            a, b = GRID, mid
            t *= 2
        else:
            a, b = mid, g
            t = 2 * t - 1
        y = a ** (1 - t) * b**t
        for _ in range(int(q)):
            y = np.interp(np.interp(y, GRID, base), upper, GRID)
        out.append(np.interp(y, GRID, base))
    return np.array(out)


def estimates(design, groups, slopes):
    q = np.log(H0 * np.array(LENGTHS)) / D
    out = {}
    p = np.clip(np.log(slopes[1] / slopes[0]) / D, 0.25, 0.75)
    out["slope"] = slopes[0] * 4 ** (-p * q[:, None]) * GRID
    for idx, basis in enumerate(BASES):
        base, high, *other = [v[idx] for v in groups]
        A = 0.5 * (base + high)
        if design == "middle":
            A = (base + 4 * other[0] + high) / 6
            out[basis + "_middle"] = composition(base, high, q, other[0])
        if design == "spread":
            A = other[0]
        B = np.maximum(0.06 * GRID, high - base)
        out[basis + "_half"] = 2 ** (-q[:, None]) * base
        out[basis + "_steps"] = composition(base, high, q)
        for name, h in (("integral", 0), ("pulled", 0.5)):
            out[basis + "_" + name] = transport(base, A, B, q, h)
    return out


def fit_bank(seed, config, raw):
    data, random = draws(seed)
    raw.update(training=data, durations=random, settings=config[0], rates=config[1])
    groups = {}
    for name, start, end, z in (
        ("base", 0, GROUP, 0.0),
        ("upper", GROUP, 2 * GROUP, 1.0),
        ("middle", 2 * GROUP, 3 * GROUP, 0.5),
        ("spread", 2 * GROUP, 3 * GROUP, random),
        ("ends", 2 * GROUP, 3 * GROUP, np.repeat([0.0, 1.0], GROUP // 2)[:, None]),
    ):
        x = data[:, start:end]
        sign, key, mu = record(x, z, config)
        if start == 0:
            fitted_rates = np.array([rate_fit(s) for s in sign])
        raw[name + "_sign"] = sign
        raw[name + "_key"] = key
        raw[name + "_mu"] = mu
        groups[name] = x[1], key * sign
    raw["estimates"] = fitted_rates
    last = groups["ends"]
    fits = {}
    for name in ("base", "upper", "middle", "spread", "ends0", "ends1"):
        if name.startswith("ends"):
            j = int(name[-1])
            ix = slice(j * (GROUP // 2), (j + 1) * (GROUP // 2))
            a, b = groups[("base", "upper")[j]]
            x = np.concatenate([a, last[0][ix]])
            labels = np.concatenate([b, last[1][:, ix]], axis=1)
        else:
            x, labels = groups[name]
        curves, params = regress(x, labels)
        fits[name] = (curves, params["slope"])
        raw.update({name + "_" + k: v for k, v in params.items()})
    tags, all_curves = [], []
    for name in DESIGNS:
        sources = ("ends0", "ends1") if name == "ends" else ("base", "upper", name)
        for j, law in enumerate(FAMILIES):
            table = estimates(
                name, [fits[k][0][:, j] for k in sources], [fits[k][1][j] for k in sources]
            )
            for method, values in table.items():
                tags.append(dict(law=law, design=name, method=method, rate=fitted_rates[j]))
                all_curves.append(values)
    raw["curves"] = np.stack(all_curves)
    require(len(tags) == 126 and np.max(abs(raw["curves"])) < 1, "Incomplete or invalid forecast")
    return tags


def experiment(seed):
    config = settings(seed)
    raw, rows = {}, []
    tags = fit_bank(seed, config, raw)
    for idx, n in enumerate(LENGTHS):
        data = draws(seed, n)
        sign, key, mu = record(data, -np.log(H0 * n) / D, config)
        target, _ = forward((key * np.arctanh(mu)).transpose(2, 0, 1), config[1], n)
        values = []
        x = data[1]
        u = abs(x) * (len(GRID) - 1)
        cell = u.astype(int).clip(max=len(GRID) - 2)
        frac = u - cell
        for j, law in enumerate(FAMILIES):
            indices = [k for k, r in enumerate(tags) if r["law"] == law]
            rates = [tags[k]["rate"] for k in indices]
            curves = raw["curves"][indices, idx]
            resp = np.sign(x) * (curves[:, cell] * (1 - frac) + curves[:, cell + 1] * frac)
            risk = n * np.mean((resp - mu[j]) ** 2, axis=(1, 2))
            z = np.arctanh(resp) * key[j]
            post, _ = forward(z.transpose(2, 0, 1), rates, n)
            for k, result, err in zip(indices, post, risk, strict=True):
                rows.append(
                    dict(
                        seed=seed,
                        n=n,
                        **tags[k],
                        response=err,
                        mse=np.mean((result - target[j]) ** 2),
                        sign_mse=np.mean((result - sign[j, :, -1]) ** 2),
                        curve=k,
                    )
                )
                values.append(result)
        for name, arr in (
            ("data", data),
            ("sign", sign),
            ("key", key),
            ("mu", mu),
            ("target", target),
            ("pred", np.array(values)),
        ):
            raw[f"{name}_{n}"] = arr
    require(len(rows) == 1134 and np.isfinite([r["mse"] for r in rows]).all(), "Missing scores")
    return rows, raw
