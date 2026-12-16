"""Learn monotone maps on both sides of a time dilation, with optional periodic ambiguity."""

import numpy as np
from scipy.optimize import minimize

from harness.storage import require
from scripts import transport_pilot as tp

MODELS = ("power", "detector", "joint", "periodic", "joint_half", "periodic_half")
TAU = 2 * np.pi
MAX_IT = 350


def translate(u, z, d, c):
    """Return the positive translated input and derivatives of its log."""
    x, h = np.broadcast_arrays(u, z)
    x, h = x.ravel(), h.ravel()
    values = x * np.exp(d * h)
    dr = np.ones_like(x)
    dd = h.copy()
    dc = np.zeros((2, len(x)))
    use = (h % 1 != 0) & (x > 0)
    if not use.any():
        return values, dr, dd, dc
    a, b = c
    r = np.log(x[use])
    v = h[use]
    angle = TAU * r / d
    sin0, cos0 = np.sin(angle), np.cos(angle)
    start = angle + TAU * v
    delta = np.zeros_like(start)
    for _ in range(24):
        y = start + delta
        sin1, cos1 = np.sin(y), np.cos(y)
        deriv = 1 + a * cos1 - b * sin1
        error = delta + a * (sin1 - sin0) + b * (cos1 - cos0)
        if np.max(abs(error)) < 5e-14:
            break
        delta -= np.clip(error / deriv, -1, 1)
    else:
        raise ValueError("Periodic inverse failed")
    values[use] = x[use] * np.exp(d * (v + delta / TAU))
    dr[use] = (1 + a * cos0 - b * sin0) / deriv
    dd[use] = v + (delta + angle * (1 - dr[use])) / TAU
    dc[:, use] = np.array([sin0 - sin1, cos0 - cos1]) * (d / TAU / deriv)
    return values, dr, dd, dc


def spline(x, w, length, scale):
    """Integrate linearly interpolated slopes, returning value, slope and coefficient adjoint."""
    v = scale * np.exp(w)
    if len(w) == 1:
        return x * v[0], v[0], lambda adj: np.array([adj @ (x * v[0])])
    n = len(w) - 1
    h = length / n
    full = np.r_[0.0, np.cumsum(h * 0.5 * (v[1:] + v[:-1]))]
    i = np.minimum((x / h).astype(int), n - 1)
    t = x / h - i
    right = 0.5 * h * t * t
    left = h * t - right
    y = full[i] + v[i] * left + v[i + 1] * right

    def reverse(adj):
        head = np.bincount(i, weights=adj, minlength=n)
        suffix = np.cumsum(head[::-1])[::-1]
        mass = 0.5 * h * (suffix - head)
        first = np.bincount(i, weights=adj * left, minlength=n) + mass
        second = np.bincount(i, weights=adj * right, minlength=n) + mass
        return v * (np.r_[first, 0.0] + np.r_[0.0, second])

    return y, (1 - t) * v[i] + t * v[i + 1], reverse


def layout(model):
    require(model in MODELS, "Unknown detector")
    n = 0 if model == "detector" else 13
    k = 1 if model == "power" else 25
    fixed = model.endswith("_half")
    periodic = model.startswith("periodic")
    widths = [0.25] * (n + k) + ([] if fixed else [0.05]) + ([0.2, 0.2] if periodic else [])
    limits = [2.0] * (n + k) + ([] if fixed else [0.25]) + ([0.55, 0.55] if periodic else [])
    return n, k, np.array(widths), np.array(limits)


def unpack(weights, model):
    n, k, widths, _ = layout(model)
    require(weights.shape == widths.shape, "Wrong number of parameters")
    p = 0.5 if model.endswith("_half") else 0.5 + weights[n + k]
    c = weights[-2:] if model.startswith("periodic") else None
    return weights[:n], weights[n : n + k], p, c


def response(weights, model, x, z):
    """Positive half log odds on a vector of folded coordinates, plus reverse pass."""
    w, v, p, c = unpack(weights, model)
    if len(w):
        total, _, rev = spline(np.r_[x, 1.0], w, 1.0, 1.0)
        u = total[:-1] / total[-1]
    else:
        u = x
    d = tp.D * p
    if c is None:
        mult = np.exp(d * z)
        t = u * mult
    else:
        t, dr, dd, dc = translate(u, z, d, c)
    y, slope, back = spline(t, v, 3.0, 0.4)

    def reverse(adj):
        grad = np.empty_like(weights)
        n = len(w)
        k = n + len(v)
        grad[n:k] = back(adj)
        a = adj * slope
        if c is None:
            du = a * mult
            gd = (a * t) @ z
        else:
            grad[-2:] = dc @ (a * t)
            gd = (a * t) @ dd
            du = a * dr * t / np.where(u == 0, 1, u)
        if n:
            grad[:n] = rev(np.r_[du, -du @ u] / total[-1])
        if not model.endswith("_half"):
            grad[k] = tp.D * gd
        return grad

    return y, reverse


def regularizer(model):
    n, k, _, _ = layout(model)
    sizes = (
        [0.60] * (n + k)
        + ([] if model.endswith("_half") else [0.05])
        + ([0.35, 0.35] if model.startswith("periodic") else [])
    )
    precision = np.diag(1 / np.square(sizes))
    for start, size in ((0, n), (n, k)):
        block = slice(start, start + size)
        diff = np.diff(np.eye(size), axis=0)
        precision[block, block] += diff.T @ diff / 0.18**2
    return precision


def objective(w, model, precision, x, z, count, labels):
    evidence, back = response(w, model, x, z)
    cost = count @ np.logaddexp(evidence, -evidence) - labels @ evidence
    pen = precision @ w
    result = cost + 0.5 * (w @ pen)
    grad = back(count * np.tanh(evidence) - labels) + pen
    return result, grad


def training(data, z, y):
    """Bin coordinate and log duration and preserve each occupied cell's label totals."""
    u = np.abs(data).ravel()
    t = np.broadcast_to(z, data.shape).ravel()
    col = np.minimum((32 * t).astype(int), 31)
    for i, value in enumerate((0.0, 0.5, 1.0)):
        col[t == value] = 32 + i
    k = 35 * np.minimum((384 * u).astype(int), 383) + col
    count = np.bincount(k)
    used = count > 0

    def sums(v):
        return np.bincount(k, weights=v)[used]

    sizes = count[used].astype(float)
    labels = np.stack([sums(np.sign(data.ravel()) * v.ravel()) for v in y])
    require(np.all(abs(labels) <= sizes) and sizes.sum() == data.size, "Invalid label statistics")
    return sums(u) / sizes, sums(t) / sizes, sizes, labels


def fit(model, x, z, count, labels):
    _, _, widths, limits = layout(model)
    penalty = regularizer(model)
    history = []

    def fun(q):
        value, g = objective(q * widths, model, penalty, x, z, count, labels)
        history.append(np.concatenate(([value], q * widths, g)))
        return value, g * widths

    opt = minimize(
        fun,
        np.zeros_like(widths),
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(-limits / widths, limits / widths, strict=True)),
        options=dict(maxiter=MAX_IT, ftol=1e-13, gtol=1e-5, maxls=40),
    )
    w = opt.x * widths
    grad = opt.jac
    pg = opt.x - np.clip(opt.x - grad, -limits / widths, limits / widths)
    _, _, p, c = unpack(w, model)
    stats = dict(
        status=int(opt.status),
        iterations=opt.nit,
        evaluations=opt.nfev,
        loss=opt.fun,
        gradient=np.max(abs(pg)),
        power=p,
        c0=0.0 if c is None else c[0],
        c1=0.0 if c is None else c[1],
        at_bound=int((abs(w) >= limits - 1e-10).sum()),
    )
    require(np.isfinite(w).all() and np.isfinite(history).all(), "Invalid learned detector")
    return w, np.array(history), stats


def bank(raw, design):
    parts = ("base", "upper", design)
    third = np.full((tp.GROUP, 1), 0.5)
    if design == "spread":
        third = raw["durations"]
    if design == "ends":
        third = np.repeat([0.0, 1.0], tp.GROUP // 2)[:, None]
    z = np.r_[np.zeros_like(third), np.ones_like(third), third]
    signal = np.concatenate([raw[k + "_key"] * raw[k + "_sign"] for k in parts], axis=1)
    require(signal.shape == (3, 3 * tp.GROUP, 16), "Wrong label count")
    return training(raw["training"][1], z, signal)


def tabulate(model, w, lengths=tp.LENGTHS):
    z = -np.log(tp.H0 * np.asarray(lengths)) / tp.D
    count = len(tp.GRID)
    u = np.tile(tp.GRID, len(z))
    mean = np.tanh(response(w, model, u, np.repeat(z, count))[0]).reshape(len(z), count)
    require(np.min(np.diff(mean, axis=1)) > 0 and np.max(mean) < 1, "Invalid fitted response")
    return mean


def forecasts(banks, rates, tables, rows):
    results, raw = [], {}
    for i, n in enumerate(tp.LENGTHS):
        data = banks[f"data_{n}"]
        x = data[1]
        key, mu, target, sign = [banks[f"{k}_{n}"] for k in ("key", "mu", "target", "sign")]
        predictions = []
        for j, law in enumerate(tp.FAMILIES):
            selected = [k for k, v in enumerate(rows) if v["law"] == law]
            vals = np.array([np.interp(abs(x), tp.GRID, tables[k, i]) for k in selected])
            resp = vals * np.sign(x)
            z = key[j] * np.arctanh(resp)
            preds, _ = tp.forward(z.transpose(2, 0, 1), [rates[j]] * len(selected), n)
            risks = n * np.mean((resp - mu[j]) ** 2, axis=(1, 2))
            for k, val, err in zip(selected, preds, risks, strict=True):
                fit = rows[k]
                results.append(
                    dict(
                        seed=fit["seed"],
                        law=law,
                        model=fit["model"],
                        design=fit["design"],
                        n=n,
                        curve=k,
                        mse=np.mean((val - target[j]) ** 2),
                        sign_mse=np.mean((val - sign[j, :, -1]) ** 2),
                        response=err,
                    )
                )
                predictions.append(val)
        raw[f"prediction_{n}"] = np.array(predictions)
    return results, raw


def experiment(seed, banks):
    from time import perf_counter

    curves, fits, raw = [], [], {}
    rates = banks["estimates"]
    for name in tp.DESIGNS:
        x, z, count, labels = bank(banks, name)
        raw[name + "_binned"] = np.vstack([x, z, count, labels])
        for j, law in enumerate(tp.FAMILIES):
            used = {}
            for model in MODELS:
                start = perf_counter()
                reused = name == "ends" and model.startswith("periodic")
                if reused:
                    w, stats = used[model.replace("periodic", "joint")]
                    w = np.r_[w, 0.0, 0.0]
                else:
                    w, path, stats = fit(model, x, z, count, labels[j])
                    raw[f"path_{len(fits)}"] = path
                seconds = perf_counter() - start
                used[model] = w, stats
                raw[f"weights_{len(fits)}"] = w
                fits.append(
                    dict(
                        seed=seed,
                        law=law,
                        design=name,
                        model=model,
                        curve=len(curves),
                        rate=rates[j],
                        seconds=seconds,
                        reused=reused,
                        **stats,
                    )
                )
                curves.append(tabulate(model, w))
                if reused:
                    index = MODELS.index(model) - MODELS.index(model.replace("periodic", "joint"))
                    np.testing.assert_array_equal(curves[-1], curves[-1 - index])
    raw["curves"] = np.stack(curves)
    rows, pred = forecasts(banks, rates, raw["curves"], fits)
    require(len(fits) == 54 and len(rows) == 486, "Missing detector fits or outputs")
    raw.update(pred)
    return fits, rows, raw
