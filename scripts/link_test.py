"""Two short timing grids, a midpoint grid and an unknown detector response."""

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.special import expit

from harness.storage import require
from scripts.clock_experiment import forward, rate_fit
from signed import H0

RATE = 1.6
EPS = 0.06
WIDTH = 0.001
OMEGA = 2 * np.pi / np.log(2)
DESIGNS = {"original": (524288, 524288), "split": (349520, 349520, 349536)}
LAWS = ("linear", "warp", "smooth")
LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096)


def warp(t):
    x = np.abs(t)
    u = x / WIDTH
    z = np.clip(u - 1, 0.0, 1.0)
    a = OMEGA * np.log(np.maximum(x, WIDTH) / 0.4)
    s = np.sin(a)
    f = z * z * (3 - 2 * z)
    e = np.exp(EPS * f * s)
    derivative = e * (1 + EPS * (6 * z * (1 - z) * u * s + OMEGA * f * np.cos(a)))
    return t * e, derivative


def inverse(x):
    y = np.array(x, dtype=float, copy=True)
    for _ in range(10):
        v, d = warp(y)
        step = (v - x) / d
        y -= step
        if np.max(np.abs(step)) < 2e-15:
            break
    require(np.max(np.abs(warp(y)[0] - x)) < 3e-14, "Inverse failed")
    return y


def laws(x, ratio):
    v = np.sqrt(ratio)
    t = 0.4 * x
    original = t * v
    changed = original.copy()
    use = np.ones_like(t, dtype=bool)
    if ratio == 1:
        use[:] = False
    elif abs(np.log2(v) % 1) < 1e-12:
        # Powers of two agree outside the region where either argument crosses the cutoff.
        use = np.abs(t) * min(1.0, v) < 2 * WIDTH
    if np.any(use):
        changed[use] = inverse(v * warp(t[use])[0])
    a = t * (0.82 + 0.18 * x * x) * ratio**0.485
    return np.stack((original, changed, a / np.sqrt(1 + 2 * a * a)))


def affinity(n):
    # Integrate each part of the cutoff separately at either scale.
    nodes, weights = np.polynomial.legendre.leggauss(n)
    results = []
    for ratio in (1, 4, 2):
        cuts = np.unique(
            np.r_[0, 1, WIDTH / 0.4 * np.array([1, 2, 1 / np.sqrt(ratio), 2 / np.sqrt(ratio)])]
        )
        cuts = np.unique(np.r_[cuts, 2.0 ** np.arange(-11, 0)])
        half = np.diff(cuts)[:, None] / 2
        x = cuts[:-1, None] + half * (1 + nodes)
        a, b = laws(x, ratio)[:2]
        sq = (np.sqrt(1 + a) - np.sqrt(1 + b)) ** 2 + (np.sqrt(1 - a) - np.sqrt(1 - b)) ** 2
        results.append(np.sum(half * weights * sq / 4))
    return np.array(results)


def sample(seed, n=None):
    size = (sum(DESIGNS["original"]) // 16, 16) if n is None else (64, n)
    stream = [40041, seed] if n is None else [40043, seed, n]
    d = np.random.default_rng(stream).random((3, *size))
    d[1] = 2 * d[1] - 1
    return d


def readings(draws, ratio):
    flips, x, toss = draws
    change = flips < -0.5 * np.expm1(-RATE * H0 * ratio)
    change[:, 0] = flips[:, 0] < 0.5
    sign = np.cumprod(1 - 2 * change, axis=1, dtype=np.int8)
    mu = laws(x, ratio)
    key = np.where(toss < 0.5 + 0.5 * sign * mu, 1, -1).astype(np.int8)
    return sign, key, mu


def harmonic(x):
    data = [x, x**3, x**5]
    phase = OMEGA * np.log(np.maximum(x, 1e-300))
    for i in range(1, 4):
        data.extend([x * np.sin(i * phase), x * np.cos(i * phase)])
    return np.column_stack(data)


def project(y, x):
    vals = []
    for z in y.T:
        shifted = isotonic_regression(z - 0.02 * x).x
        vals.append(0.02 * x + np.clip(shifted, 0, 0.95))
    out = np.array(vals)
    require((out[:, 0] == 0).all() and (np.diff(out, axis=1) > 0).all(), "Non-increasing fit")
    return out


def fit(u, labels):
    # All three worlds share the same absolute coordinates. Solve the same normal matrix once.
    slope = np.clip((u @ labels) / (u @ u), 0.05, 0.95)
    a = np.minimum((16 * u).astype(int), 15)
    t = 16 * u - a

    def bins(w):
        return np.bincount(a, weights=w, minlength=16)

    diag = bins(t * t) + np.r_[bins((1 - t) ** 2)[1:], 0.0]
    off = bins(t * (1 - t))[1:]
    rhs = np.array([bins(t * y) + np.r_[bins((1 - t) * y)[1:], 0.0] for y in labels.T])
    knots = np.linalg.solve(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1), rhs.T)
    spline = project(np.vstack((np.zeros((1, 3)), knots)), np.linspace(0, 1, 17))
    f = harmonic(u)
    coef = np.linalg.solve(f.T @ f, f.T @ labels)
    grid = np.linspace(0, 1, 2049)
    series = project(harmonic(grid) @ coef, grid)
    return slope, spline, series, knots, coef


def train(draw, design, raw):
    start = 0
    groups = []
    llr = np.zeros(2)
    for i, (count, ratio) in enumerate(zip(DESIGNS[design], (1, 4, 2))):
        d = draw[:, start : start + count // 16]
        sign, key, mu = readings(d, ratio)
        y = key * sign
        llr += (np.log1p(y[:2] * mu[1]) - np.log1p(y[:2] * mu[0])).sum((1, 2))
        if i == 0:
            rate = rate_fit(sign)
        raw[f"{design}_{i}_labels"] = np.concatenate((sign[None], key))
        u = d[1].ravel()
        group = fit(np.abs(u), np.sign(u)[:, None] * y.reshape(3, -1).T)
        for j, value in enumerate(group):
            raw[f"{design}_{i}_fit{j}"] = value
        groups.append(group)
        start += count // 16
    require(start == len(draw[0]), "Different label budget")
    raw[f"{design}_llr"] = llr
    return groups, rate, llr


def estimate(x, q, groups, j):
    u = np.abs(x)
    power = np.clip(np.log(groups[1][0][j] / groups[0][0][j]) / np.log(4), 0.25, 0.75)
    out = {"line": x * groups[0][0][j] * 4 ** (-power * q), "half": x * groups[0][0][j] * 2 ** (-q)}
    for i, basis in enumerate(("spline", "harmonic"), 1):
        a, b, *extra = [g[i][j] for g in groups]
        knots = np.linspace(0, 1, len(a))

        def step(y, src=a, dst=b):
            return np.interp(np.interp(y, knots, src), dst, knots)

        for direct in (True, False):
            z = u
            if q % 1:
                if not direct:
                    z = u / np.sqrt(2)
                elif extra:
                    z = step(u, a, extra[0])
                else:
                    ratio = np.clip(b[1] / a[1], 4**0.25, 4**0.75)
                    for _ in range(3):
                        z = step(z)
                    z = z / np.sqrt(ratio)
                    for _ in range(3):
                        z = step(z, b, a)
            for _ in range(int(q)):
                z = step(z)
            name = basis if direct else basis + "_linear"
            out[name] = np.sign(x) * np.interp(z, knots, a)
        if q % 1 == 0:
            np.testing.assert_array_equal(out[basis], out[basis + "_linear"])
    return out


def query(draw):
    n = draw.shape[-1]
    sign, key, mu = readings(draw, 1 / (H0 * n))
    # The two possible detectors on each history, then the third law on its own record.
    z = key[[0, 0, 1, 1, 2]] * np.arctanh(mu[[0, 1, 0, 1, 2]])
    post, density = forward(z.transpose(2, 0, 1), [RATE] * 5, n, True)
    return sign, key, mu, post, density


def experiment(seed):
    raw = {"training": sample(seed)}
    models = {m: train(raw["training"], m, raw) for m in DESIGNS}
    rows, bounds = [], []
    for n in LENGTHS:
        draw = sample(seed, n)
        sign, key, mu, post, ll = query(draw)
        q = np.log(n * H0) / np.log(4)
        truth = post[[0, 3, 4]]
        for name, v in (
            ("draw", draw),
            ("sign", sign),
            ("key", key),
            ("mu", mu),
            ("post", post),
            ("ll", ll),
        ):
            raw[f"{name}_{n}"] = v
        for m in ("none", *DESIGNS):
            log_ratio = models[m][2] if m in models else np.zeros(2)
            odds = ll[[1, 3]] - ll[[0, 2]] + log_ratio[:, None]
            prob = expit(odds)
            mixture = prob * post[[1, 3]] + expit(-odds) * post[[0, 2]]
            var = expit(-abs(odds)) * expit(abs(odds)) * (post[[1, 3]] - post[[0, 2]]) ** 2
            raw[f"{m}_prior_{n}"] = np.stack((prob, mixture, var))
            for j in (0, 1):
                bounds.append(
                    dict(
                        seed=seed,
                        n=n,
                        law=LAWS[j],
                        design=m,
                        log_odds=log_ratio[j],
                        bayes=var[j].mean(),
                        risk=np.mean((mixture[j] - truth[j]) ** 2),
                        other=np.mean((post[1 + j] - truth[j]) ** 2),
                    )
                )
        for m, (groups, rate, _) in models.items():
            pred = []
            for j, law in enumerate(LAWS):
                plans = estimate(draw[1], q, groups, j)
                obs = np.stack(list(plans.values()))
                z = key[j] * np.arctanh(obs)
                values, _ = forward(z.transpose(2, 0, 1), [rate] * len(plans), n)
                pred.append(values)
                for name, y, v in zip(plans, values, obs, strict=True):
                    rows.append(
                        dict(
                            seed=seed,
                            n=n,
                            law=law,
                            design=m,
                            model=name,
                            rate=rate,
                            mse=np.mean((y - truth[j]) ** 2),
                            sign_mse=np.mean((y - sign[:, -1]) ** 2),
                            response=n * np.mean((v - mu[j]) ** 2),
                        )
                    )
            raw[f"{m}_pred_{n}"] = np.array(pred)
    require(len(rows) == 252 and len(bounds) == 42, "Missing records")
    return rows, bounds, raw
