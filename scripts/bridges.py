"""A two-measurement approximation of the binary filter, with an exact finite-n reference."""

from math import log2

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

CASES = ((0, 1), (1, 1), (4, 4), (2, 8), (8, 2))
RULES = ("bridge", "omit", "end", "linear")


def signals(u, k):
    n = len(u)
    flip = u < -np.expm1(-k / n) / 2
    flip[0] = u[0] < 0.5
    return np.cumprod(1 - 2 * flip, axis=0, dtype=np.int8)


def exact(x, k, q, path=False):
    n = len(x)
    a, b = np.exp(-k / n), np.sqrt(q / n)
    h = g = y = np.zeros(x.shape[1])
    states = []
    for z in x:
        if k:
            g = a * ((1 - h * h) * g - h / n) / (1 - (a * h) ** 2)
            y = b * z + np.arctanh(a * h)
        else:
            g = g - 0.5 * np.sinh(2 * y) / n
            y = y + b * z
        h = np.tanh(y)
        if path:
            states.append(h)
    return (np.stack(states) if path else h), (1 - h * h) * g


def weights(n, k, q, m, linear):
    require(1 <= m <= n and n % m == 0, "Expected equal nonempty blocks")
    z = np.arange(1, n // m + 1) / (n // m)
    maps = np.stack((1 - z, z))
    if k and not linear:
        maps = np.sinh(k / m * maps) / np.sinh(k / m)
    left, right = np.sqrt(q / n) * maps
    return left, right, left @ right


def updates(x, k, q, m):
    n = len(x)
    if not k:
        return np.broadcast_to(np.tanh(np.sqrt(q / n) * x.sum(0)), (4, x.shape[1]))
    blocks = x.reshape(m, n // m, -1)
    left, right, c = weights(n, k, q, m, False)
    a, b, g = weights(n, k, q, m, True)
    rho = np.exp(-k / m)
    cross = np.tanh(np.array([c, 0.0, 0.0, g]))
    decay = ((rho - cross) / (1 - rho * cross))[:, None]
    z_l, z_r = left @ blocks, right @ blocks
    start, finish = a @ blocks, b @ blocks
    end = np.sqrt(q / n) * blocks.sum(1)
    z1 = np.stack((z_l, z_l, np.zeros_like(z_l), start), axis=1)
    z2 = np.stack((z_r, z_r, end, finish), axis=1)
    y = np.zeros_like(z1[0])
    for L, R in zip(z1, z2, strict=True):
        y = R + np.arctanh(decay * np.tanh(y + L))
    return np.tanh(y)


def directions(m, count=4):
    """Unit-norm cumulative vectors. The final difference has zero cumulative sum."""
    u = np.sqrt(2 / m) * np.sin((np.pi / m) * np.arange(m + 1)[:, None] * np.arange(1, count + 1))
    u[-1] = 0
    return np.diff(u, axis=0)


def hessian(h, k, m):
    """Full Hessian on tail directions, scaled by n²/q."""
    n, batch = h.shape
    a = np.exp(-k / n)
    u = np.zeros((batch, 4))
    v = np.zeros((batch, 4, 4))
    for z, d in zip(h[-m - 1 : -1], directions(m), strict=True):
        s = a * (1 - z * z) / (1 - (a * z) ** 2)
        r = -2 * z * (1 - a * a) / (1 - (a * z) ** 2)
        v = s[:, None, None] * (v + r[:, None, None] * u[:, :, None] * u[:, None, :])
        u = s[:, None] * u + d
    return (n * (1 - h[-1] ** 2))[:, None, None] * (
        v - 2 * h[-1, :, None, None] * u[:, :, None] * u[:, None, :]
    )


def diagnosis(x, k, q, data):
    n = len(x)
    h, _ = exact(x, k, q, path=True)
    a = np.exp(-k / n)
    deriv = a * (1 - h[:-1] ** 2) / (1 - (a * h[:-1]) ** 2)
    grad = (
        np.sqrt(q / n)
        * (1 - h[-1] ** 2)
        * np.cumprod(np.vstack((deriv, np.ones_like(h[-1])))[::-1], axis=0)[::-1]
    )
    data.update(positive=h[-1], gradient=grad)
    for m in (32, 64, 128, 256, 512):
        data[f"hessian_{m}"] = hessian(h, k, m)


def gradient_checks(grad):
    n = len(grad)
    rows = []
    for m in powers(n):
        blocks = grad.reshape(m, n // m)
        rows.append(
            dict(
                test="sum", scale=m, distance=((blocks - blocks.mean(1, keepdims=True)) ** 2).sum()
            )
        )
    return rows


def powers(n):
    return [2**k for k in range(int(log2(n)) + 1)]


def panel(x, theta, k, q, seed, data):
    n = len(x)
    f, g = exact(x, k, q)
    data.update(f=f, g=g)
    rows = []
    for m in powers(n):
        approx = updates(x, k, q, m)
        data[f"m{m}"] = approx
        lead = -k * q / (3 * m) * (1 - (m / n) ** 2) * g
        for rule, out in zip(RULES, approx, strict=True):
            e = out - f
            if k == 0 or m == n:
                require(abs(e).max() < 1e-11, "Failed exact case")
            row = dict(
                n=n,
                k=k,
                q=q,
                seed=seed,
                blocks=m,
                rule=rule,
                full=((f - theta[-1]) ** 2).mean(),
                mse=((out - theta[-1]) ** 2).mean(),
                excess=(e**2).mean(),
                peak=abs(e).max(),
            )
            if rule == "omit" and k and m < n:
                row.update(
                    residual=((e - lead) ** 2).mean(),
                    lead=(lead**2).mean(),
                    product=(e * lead).mean(),
                    error_mean=e.mean(),
                    lead_mean=lead.mean(),
                )
            rows.append(row)
    return rows


def intervals(rows):
    trials = []
    for k, q in CASES[1:]:
        for rule in RULES:
            group = [a for a in rows if (a["k"], a["q"], a["rule"], a["n"]) == (k, q, rule, 2048)]
            x, y = ({a["seed"]: a["excess"] for a in group if a["blocks"] == m} for m in (32, 128))
            require(x.keys() == y.keys() and len(x) == 16, "Missing pairs")
            slope = np.array([log2(x[i] / y[i]) / 2 for i in x])
            delta = t.ppf(0.975, 15) * slope.std(ddof=1) / 4
            trials.append(
                dict(
                    k=k,
                    q=q,
                    rule=rule,
                    mean=slope.mean(),
                    low=slope.mean() - delta,
                    high=slope.mean() + delta,
                )
            )
    return trials


def run():
    rows, hashes, checks, grads = [], {}, {}, []
    root = ROOT / "results/local/bridges/raw"
    root.mkdir(parents=True)
    for seed in range(22401, 22417):
        for n in (256, 1024, 2048):
            rng = np.random.default_rng([seed, n])
            u = rng.uniform(size=(n, 256))
            z = rng.normal(size=u.shape)
            data = dict(u=u, z=z)
            for k, q in CASES:
                theta = signals(u, k)
                x = z + np.sqrt(q / n) * theta
                bank = dict(x=x, theta=theta)
                rows.extend(panel(x, theta, k, q, seed, bank))
                data.update({f"{k}_{q}_{key}": value for key, value in bank.items()})
            if n == 2048:
                extra = {}
                diagnosis(z + 1 / np.sqrt(n), 1, 1, extra)
                grads.append(extra["gradient"].mean(1))
                for m in (32, 64, 128, 256, 512):
                    d = extra[f"hessian_{m}"] + 4 * extra["positive"][:, None, None] * np.eye(4)
                    checks.setdefault(m, []).append(d)
                data.update(extra)
            require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite observations")
            path = root / f"{seed}_{n}.npz"
            with path.open("xb") as h:
                np.savez(h, **data)
            hashes["raw/" + path.name] = file_hash(path)
        print(seed, len(rows), flush=True)
    diagnostics = gradient_checks(np.mean(grads, axis=0))
    for m, values in checks.items():
        v = np.concatenate(values)
        diagnostics.append(
            dict(
                test="hessian",
                scale=m,
                op_norm=np.linalg.norm(v.mean(0), ord=2),
                mean_norm=np.linalg.norm(v, ord=2, axis=(1, 2)).mean(),
            )
        )
    require(len(rows) == 16 * 5 * 4 * (9 + 11 + 12) and len(hashes) == 48, "Incomplete grid")
    dest = OUT / "bridges"
    dest.mkdir()
    for name, table in (
        ("scores", rows),
        ("diagnostics", diagnostics),
        ("intervals", intervals(rows)),
    ):
        path = dest / (name + ".csv")
        write_csv(path, table)
        hashes[path.name] = file_hash(path)
    protocol = "notes/bridge_test.md"
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/bridges.py"),
            sources={protocol: file_hash(ROOT / protocol)},
            files=hashes,
        ),
    )


if __name__ == "__main__":
    run()
