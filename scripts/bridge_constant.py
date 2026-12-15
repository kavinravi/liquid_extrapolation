"""How much terminal error is due to the decoder of the same linear measurements?"""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.bridges import exact, signals, weights
from scripts.compare import write_csv
from scripts.observation_blocks import edges, transition
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

CASES = ((1, 1), (2, 8), (4, 4), (8, 2))
GRIDS = dict(long=(32, 64, 128, 256, 512, 1024), short=(16, 32, 64, 128, 256))


def sensitivity(x, k, q):
    """Effect of a small extra flip probability just after each observation."""
    n = len(x)
    h, derivative = exact(x, k, q, path=True)
    u = np.tanh(np.sqrt(q / n) * x[1:])
    a = np.exp(-k / n)
    slope = a * (1 - u * u) / (1 + a * h[:-1] * u) ** 2
    effect = -2 * h
    effect[:-1] *= np.cumprod(slope[::-1], axis=0)[::-1]
    np.testing.assert_allclose(effect[:-1].sum(0) / (2 * n), derivative, rtol=1e-10, atol=1e-11)
    return h[-1], effect


def projected(y, basis, k, q):
    """Exact conditional mean given the two coordinates y = basis.T @ X in each block."""
    m, b = len(y), len(basis)
    require(2 <= b <= 8, "Use path enumeration only for short blocks")
    paths = np.asarray(list(product((-1, 1), repeat=b)))
    signs = np.array([-1, 1])
    a = np.exp(-k / (m * b))
    start = (1 + a * paths[:, 0, None] * signs) / 2
    steps = np.prod((1 + a * paths[:, 1:] * paths[:, :-1]) / 2, axis=1)
    final = paths[:, -1, None] == signs
    mass = (steps[:, None, None] * start[:, :, None] * final[:, None, :]).reshape(len(paths), 4)
    shift = np.sqrt(q / (m * b)) * (paths @ basis)
    loglike = np.matmul(y.transpose(0, 2, 1), shift.T) - 0.5 * np.sum(shift**2, axis=1)
    matrices = (np.exp(loglike) @ mass).reshape(m, y.shape[2], 2, 2)
    state = np.full((y.shape[2], 2), 0.5)
    for matrix in matrices:
        state = np.einsum("ni,nij->nj", state, matrix)
        state /= state.sum(1, keepdims=True)
    return state @ signs


def design(n, k, q, m):
    left, right, cross = weights(n, k, q, m, False)
    b = n // m
    v = np.arange(1, b + 1) / b
    kernel = 4 * (np.minimum.outer(v, v) - np.outer(v, v))
    basis, tri = np.linalg.qr(np.stack([left, right], axis=1))
    small = basis.T @ kernel @ basis
    variance = 2 * np.sum(kernel**2) / b**2
    return dict(
        left=left,
        right=right,
        cross=cross,
        basis=basis,
        transform=np.linalg.inv(tri.T),
        small=small,
        variance=variance,
        fraction=2 * np.sum(small**2) / b**2 / variance,
    )


def decode(x, k, q, m, plan, condition=False):
    b = len(x) // m
    require(m * b == len(x) and b >= 2 and q / m < 3, "Outside positive correction range")
    block = x.reshape(m, b, -1)
    left, right = plan["left"] @ block, plan["right"] @ block
    y = plan["transform"] @ np.stack((left, right), axis=1)
    w = plan["small"]
    reduced = ((y * (w @ y)).sum(1) - np.trace(w)) / b
    sums = np.cumsum(block[:, ::-1], axis=1)
    full = 4 * sums.var(1) / b - 2 * (1 - b**-2) / 3
    edge = edges(np.asarray(k / m)) + 2 * plan["cross"]
    terms = np.stack((np.zeros_like(full), reduced, full), axis=1)
    offset = edge + np.log1p((q / (2 * m)) * terms)
    state = np.zeros_like(offset[0])
    for j in range(m):
        state = transition(state + left[j], offset[j]) + right[j]
    original, adjusted, extra = np.tanh(state)
    out = dict(
        left=left,
        right=right,
        reduced=reduced,
        full=full,
        original=original,
        adjusted=adjusted,
        extra=extra,
    )
    if condition:
        out["best"] = projected(y, plan["basis"], k, q)
    return out


def risk(y, f):
    return np.mean((y - f) ** 2)


def panel(z, u, k, q, grid, counts, seed, plans):
    n = len(z)
    sign = signals(u, k)
    x = z + np.sqrt(q / n) * sign
    f, jump = sensitivity(x, k, q)
    bank = dict(sign=sign, x=x, f=f, jump=jump)
    rows = []
    for m in counts:
        plan = plans[n, k, q, m]
        values = decode(x, k, q, m, plan, grid == "short")
        bank.update({f"m{m}_{name}": v for name, v in values.items()})
        a = np.mean(jump[n // m - 1 :: n // m] ** 2, axis=0)
        bank[f"m{m}_sensitivity"] = a
        pred = (k * q / 4) ** 2 * plan["variance"] * a.mean() / m**3
        row = dict(
            seed=seed,
            grid=grid,
            n=n,
            k=k,
            q=q,
            m=m,
            block=n // m,
            signal=a.mean(),
            sigma2=plan["variance"],
            expected=pred,
            removable=plan["fraction"],
            full_sign=risk(f, sign[-1]),
        )
        for name in ("original", "adjusted", "extra", "best"):
            if name in values:
                row[name] = risk(values[name], f)
                row[name + "_sign"] = risk(values[name], sign[-1])
                row[name + "_vs_expected"] = row[name] / pred
        row["reduction"] = 1 - row["adjusted"] / row["original"]
        if "best" in values:
            row["best_reduction"] = 1 - row["best"] / row["original"]
            row["gap"] = risk(values["adjusted"], values["best"])
        rows.append(row)
    return bank, rows


def intervals(rows):
    for k, q in CASES:
        for grid, counts in GRIDS.items():
            subset = [r for r in rows if (r["k"], r["q"], r["grid"]) == (k, q, grid)]
            table = {m: [r for r in subset if r["m"] == m] for m in counts}
            require(
                all(
                    [r["seed"] for r in block] == list(range(25401, 25417))
                    for block in table.values()
                ),
                "Changed draws",
            )

            def data(m, field):
                return np.array([r[field] for r in table[m]])

            m = counts[-1]
            base = (
                "reduction",
                "original_vs_expected",
                "adjusted_vs_expected",
                "extra_vs_expected",
                "original",
                "adjusted",
                "extra",
            )
            values = {
                f: data(m, f)
                for f in (
                    base + ("best_reduction", "best_vs_expected", "gap", "best")
                    if grid == "short"
                    else base
                )
            }
            lo, hi = (64, 256) if grid == "short" else (128, 512)
            for f in ("original", "adjusted", "extra", "gap", "best"):
                if f in table[hi][0]:
                    values[f + "_slope"] = np.log(data(lo, f) / data(hi, f)) / np.log(hi / lo)
            for f, d in values.items():
                margin = t.ppf(0.975, 15) * d.std(ddof=1) / 4
                yield dict(
                    k=k,
                    q=q,
                    grid=grid,
                    m=m,
                    low_m=lo,
                    high_m=hi,
                    removable=table[m][0]["removable"],
                    measure=f,
                    mean=d.mean(),
                    low=d.mean() - margin,
                    high=d.mean() + margin,
                )


def run():
    raw = ROOT / "results/local/bridge_constant/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}

    def save(tag, bank):
        path = raw / (tag + ".npz")
        require(all(np.isfinite(v).all() for v in bank.values()), "Nonfinite measurements")
        with path.open("xb") as f:
            np.savez(f, **bank)
        files["raw/" + path.name] = file_hash(path)

    plans = {}
    sizes = {16384: GRIDS["long"]} | {4 * m: (m,) for m in GRIDS["short"]}
    for n, counts in sizes.items():
        for k, q in CASES:
            for m in counts:
                plans[n, k, q, m] = design(n, k, q, m)
                save(f"weights_{n}_{k}_{q}_{m}", plans[n, k, q, m])
    for seed in range(25401, 25417):
        rng = np.random.default_rng(seed)
        for n, counts in sizes.items():
            grid = "long" if n == 16384 else "short"
            z = rng.normal(size=(n, 128))
            u = rng.random(z.shape)
            save(f"draws_{seed}_{n}", dict(z=z, u=u))
            for k, q in CASES:
                bank, detail = panel(z, u, k, q, grid, counts, seed, plans)
                rows.extend(detail)
                save(f"panel_{seed}_{n}_{k}_{q}", bank)
        print(seed, len(rows), flush=True)
    require(len(rows) == 704 and len(files) == 524, "Missing comparison")
    summary = list(intervals(rows))
    require(len(summary) == 104, "Missing interval")
    dest = OUT / "bridge_constant"
    dest.mkdir()
    for key, table in (("scores", rows), ("intervals", summary)):
        path = dest / (key + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/bridges.py",
        "scripts/observation_blocks.py",
        "notes/bridge_constant_test.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    run()
