"""Three hidden frequencies, known power and controlled allocation of the extra group."""

import numpy as np
from scipy.optimize import minimize

from harness.storage import require
from scripts import conjugate_model as cm
from scripts.clock_experiment import forward, rate_fit
from signed import H0

B = np.log(2.0)
D = 2 * B
TAU = 2 * np.pi
FREQUENCIES = range(1, 4)
LAWS = range(4)
DESIGNS = ("ends", "midpoint", "third", "two_thirds", "golden", "spread", "upper_spread")
MODELS = ("flat", "one", "two", "three", "either", "all")
GROUP = 16384
LENGTHS = tuple(round(64 * 4 ** (i / 12)) for i in range(12)) + (256, 512, 2048)
GRID = np.linspace(0, 1, 4097)


def information(z, band):
    t = 0.4 * 2.0**z
    w = np.arctanh(t) / t - 1
    return 2 * (B / TAU) ** 2 * w * np.sin(np.pi * band * z) ** 2


def design(name, random):
    if name == "ends":
        return np.repeat([0.0, 1.0], len(random) // 2)[:, None]
    if name == "spread":
        return random
    if name == "upper_spread":
        return 0.5 + 0.5 * random
    value = {
        "midpoint": 0.5,
        "third": 1 / 3,
        "two_thirds": 2 / 3,
        "golden": (np.sqrt(5.0) - 1) / 2,
    }[name]
    return np.full_like(random, value)


def settings(seed):
    r, phase, k = np.random.default_rng([42101, seed]).random(3)
    eta = (0.12 + 0.06 * r) * np.array([np.cos(TAU * phase), np.sin(TAU * phase)])
    return eta, 0.4 * 10**k


def sample(seed, n=None):
    rng = np.random.default_rng([42103, seed] if n is None else [42107, seed, n])
    data = rng.random((3, 3 * GROUP, 16) if n is None else (3, 64, n))
    data[1] = 2 * data[1] - 1
    if n is None:
        return data, rng.random((GROUP, 1))
    return data


def blind(z, j):
    return np.all(j * z == np.rint(j * z))


def response(u, z, j, eta):
    if j == 0 or blind(z, j) or np.all(eta == 0):
        return 0.4 * u * 2.0**z
    t, _, _, _ = cm.translate(u, j * z, B / j, j * eta)
    return 0.4 * t.reshape(u.shape)


def record(data, z, eta, kappa):
    flips, x, toss = data
    change = flips < -0.5 * np.expm1(-kappa * H0 * 4.0**z)
    change[:, 0] = flips[:, 0] < 0.5
    sign = np.cumprod(1 - 2 * change, axis=1, dtype=np.int8)
    mu = np.stack([np.sign(x) * response(abs(x), z, j, eta) for j in LAWS])
    require(np.max(abs(mu)) < 1.0, "Invalid probability")
    key = np.where(toss < 0.5 + 0.5 * sign * mu, 1, -1).astype(np.int8)
    for j in FREQUENCIES:
        if blind(z, j):
            np.testing.assert_array_equal(key[j], key[0])
    return sign, key, mu


def bins(x, z, labels):
    u = abs(x).ravel()
    h = np.broadcast_to(z, x.shape).ravel()
    idx = np.minimum((384 * u).astype(int), 383) * 48 + np.minimum((48 * h).astype(int), 47)
    counts = np.bincount(idx)
    used = counts > 0
    size = counts[used].astype(float)

    def summed(d):
        return np.bincount(idx, weights=d)[used]

    y = np.array([summed(np.sign(x.ravel()) * v.ravel()) for v in labels])
    require(size.sum() == x.size and (abs(y) <= size).all(), "Incomplete counts")
    avg = summed(h) / size if np.ptp(h) > 0 else np.full_like(size, h[0])
    return summed(u) / size, avg, size, y


def objective(eta, u, z, count, labels, j):
    v, _, _, dc = cm.translate(u, j * z, B / j, j * eta)
    m = 0.4 * v
    base = 0.4 * u * 2.0**z
    diff = 0.5 * count @ np.log1p((base**2 - m**2) / (1 - base**2))
    diff += labels @ np.arctanh((m - base) / (1 - base * m))
    grad = (j * dc) @ (m * (labels - count * m) / (1 - m * m))
    return 0.5 * (eta @ eta) / 0.13**2 - diff, eta / 0.13**2 - grad


def fit(u, z, count, labels, j):
    calls = []

    def fun(v):
        score, grad = objective(v, u, z, count, labels, j)
        calls.append([score, *v, *grad])
        return score, grad

    if blind(z, j):
        return (
            np.zeros(2),
            np.empty((0, 5)),
            dict(status=0, off=True, gain=0.0, gradient=0.0, steps=0),
        )
    bounds = [(-0.18, 0.18)] * 2
    opt = minimize(
        fun,
        np.zeros(2),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=100, ftol=1e-12, gtol=1e-4, maxls=30),
    )
    pg = opt.x - np.clip(opt.x - opt.jac, -0.18, 0.18)
    require(np.isfinite(calls).all() and opt.fun <= 1e-8, "Failed conditional fit")
    return (
        opt.x,
        np.array(calls),
        dict(
            status=int(opt.status), off=False, gain=-opt.fun, gradient=max(abs(pg)), steps=opt.nit
        ),
    )


def select(gain):
    def choose(k):
        j = np.argmax(gain[:k])
        return int(j) + 1 if gain[j] > 3 else 0

    return [0, 1, 2, 3, choose(2), choose(3)]


def learn(seed, eta, kappa, raw):
    data, random = sample(seed)
    raw.update(training=data, random=random, law=np.r_[eta, kappa])
    for i in range(2):
        sign, key, _ = record(data[:, i * GROUP : (i + 1) * GROUP], float(i), eta, kappa)
        raw[f"anchor_{i}"] = np.concatenate([sign[None], key])
    rate = rate_fit(raw["anchor_0"][0])
    raw["rate"] = np.array(rate)
    fits = []
    params = np.zeros((len(DESIGNS), 4, 4, 2))
    picks = np.empty((len(DESIGNS), 4, 6), dtype=int)
    for d, name in enumerate(DESIGNS):
        third = data[:, -GROUP:]
        z = design(name, random)
        sign, key, _ = record(third, z, eta, kappa)
        raw[name + "_spacing"] = z
        raw[name + "_labels"] = np.concatenate([sign[None], key])
        u, h, count, sums = bins(third[1], z, sign * key)
        raw[name + "_binned"] = np.vstack((u, h, count, sums))
        for truth in LAWS:
            gains = []
            for j in FREQUENCIES:
                coeff, trace, stats = fit(u, h, count, sums[truth], j)
                params[d, truth, j] = coeff
                gains.append(stats["gain"])
                raw[f"path_{len(fits)}"] = trace
                fits.append(
                    dict(
                        seed=seed,
                        design=name,
                        law=truth,
                        j=j,
                        a=coeff[0],
                        b=coeff[1],
                        radius=np.linalg.norm(eta),
                        eta0=eta[0],
                        eta1=eta[1],
                        kappa=kappa,
                        rate=rate,
                        **stats,
                    )
                )
            picks[d, truth] = select(gains)
    raw.update(params=params, picks=picks)
    return fits, params, picks, rate


def evaluate(seed, n, params, picks, kappa, rate, eta, raw):
    data = sample(seed, n)
    z = -np.log(n * H0) / D
    sign, key, mu = record(data, z, eta, kappa)
    target, _ = forward((key * np.arctanh(mu)).transpose(2, 0, 1), [kappa] * 4, n)
    curves = np.empty((*params.shape[:-1], len(GRID)))
    pred = np.empty((len(DESIGNS), 4, 6, 64))
    coord = data[1]
    u = abs(coord) * (len(GRID) - 1)
    cell = u.astype(int).clip(max=len(GRID) - 2)
    frac = u - cell
    rows = []
    for truth in LAWS:
        arr = curves[:, truth]
        err = np.empty((len(DESIGNS), 4))
        for d, group in enumerate(arr):
            for j in LAWS:
                par = params[d, truth, j]
                group[j] = response(GRID, z, j, par)
                exact = response(abs(coord[0]), z, j, par)
                check = np.interp(abs(coord[0]), GRID, group[j])
                err[d, j] = max(abs(exact - check))
        values = np.sign(coord) * (arr[..., cell] * (1 - frac) + arr[..., cell + 1] * frac)
        risk = n * np.mean((values - mu[truth]) ** 2, axis=(-2, -1))
        ev = (key[truth] * np.arctanh(values)).reshape(-1, 64, n)
        post, _ = forward(ev.transpose(2, 0, 1), [rate] * len(ev), n)
        post = post.reshape(len(DESIGNS), 4, 64)
        for d, name in enumerate(DESIGNS):
            for i, model in enumerate(MODELS):
                selected = picks[d, truth, i]
                v = post[d, selected]
                pred[d, truth, i] = v
                rows.append(
                    dict(
                        seed=seed,
                        n=n,
                        law=truth,
                        design=name,
                        model=model,
                        choice=selected,
                        mse=np.mean((v - target[truth]) ** 2),
                        sign_mse=np.mean((v - sign[:, -1]) ** 2),
                        response=risk[d, selected],
                        interpolation=err[d, selected],
                    )
                )
    if blind(z, 1):
        for y in pred.reshape(-1, 64):
            np.testing.assert_array_equal(y, pred[0, 0, 0])
    for name, v in (
        ("draw", data),
        ("sign", sign),
        ("key", key),
        ("mu", mu),
        ("target", target),
        ("pred", pred),
        ("curves", curves),
    ):
        raw[f"{name}_{n}"] = v
    return rows


def experiment(seed):
    eta, kappa = settings(seed)
    raw = {}
    fits, params, picks, rate = learn(seed, eta, kappa, raw)
    rows = []
    for n in LENGTHS:
        rows.extend(evaluate(seed, n, params, picks, kappa, rate, eta, raw))
    require(
        len(fits) == 84 and len(rows) == 2520 and np.isfinite([r["mse"] for r in rows]).all(),
        "Missing scores",
    )
    return fits, rows, raw
