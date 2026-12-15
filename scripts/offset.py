"""Offset-invariant sensing schedules for a weak binary signal, including the projected posterior."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.bridge_constant import CASES
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

SEEDS = range(27801, 27817)
LENGTHS = tuple(4**i for i in range(2, 8))
NAMES = ("constant", "random", "alternating", "abba", "eight")
RATIOS = (0, 1, 15)
OFFSET = 0.375


def draws(n, seed, batch=128):
    require(n % 8 == 0, "Whole cycles required")
    rng = np.random.default_rng([seed, n])
    noise = rng.standard_normal((n, batch))
    uniform = rng.random(noise.shape)
    w = np.empty((n, batch, 5), dtype=np.int8)
    w[..., 0] = 1
    w[..., 1] = 2 * rng.integers(2, size=noise.shape) - 1
    for j, word in enumerate(((1, -1), (1, -1, -1, 1), (1, -1, -1, 1, -1, 1, 1, -1)), 2):
        w[..., j] = np.resize(word, n)[:, None]
    a, b = rng.normal(size=(2, batch))
    total = np.stack(
        [np.zeros(batch), np.sqrt(n) * a, np.sqrt(n) * a + np.sqrt(14 * n) * b], axis=1
    )
    return dict(noise=noise, uniform=uniform, w=w, a=a, b=b, total=total)


def subtraction(y, w, calibration, mu):
    n = len(y)
    count = np.array(RATIOS) * n
    sums = np.sum(w * y[:, :, None] + mu, axis=0)
    return (sums[:, None, :] + (calibration + mu * count)[:, :, None]) / (n + count)[
        None, :, None
    ] - mu


def predict(y, w, shift, k, g):
    a = np.exp(-k / len(y))
    b = g / np.sqrt(len(y))
    h = np.zeros_like(shift)
    for x, polarity in zip(y, w, strict=True):
        inc = b * (x[:, None, None] - polarity[:, None, :] * shift)
        h = np.tanh(np.arctanh(a * h) + inc)
    return h


def integrate(y, w, shift, k, g, order):
    """The Gaussian conditional law along the omitted unit vector is the reference measure."""
    n = len(y)
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    total = n * (1 + np.array(RATIOS))
    offsets = shift[..., None] - nodes / np.sqrt(total[:, None, None])
    b = g / np.sqrt(n)
    change = -0.5 * np.expm1(-k / n)
    pos = neg = np.full(offsets.shape, 0.5)
    for x, polarity in zip(y, w, strict=True):
        amount = b * (x[:, None, None, None] - polarity[:, None, :, None] * offsets)
        flux = change * (pos - neg)
        pos = (pos - flux) * np.exp(amount)
        neg = (neg + flux) * np.exp(-amount)
    return ((pos - neg) @ weights) / ((pos + neg) @ weights)


def score(bank, k, q, seed):
    g = np.sqrt(q)
    sign = signals(bank["uniform"], k)
    n, batch = sign.shape
    y = bank["noise"] + (g / np.sqrt(n)) * sign
    w, total = bank["w"], bank["total"]
    shift = subtraction(y, w, total, OFFSET)
    zero = subtraction(y, w, total, 0.0)
    value = predict(y, w, shift, k, g)
    ref = predict(y, w[:, :, :1], np.zeros((batch, 1, 1)), k, g)
    same = predict(y, w, zero, k, g)
    np.testing.assert_allclose(same, value, rtol=0, atol=2.0e-11)
    data = dict(sign=sign, y=y, shift=shift, zero_shift=zero, same=same, value=value, ref=ref)
    if n <= 256:
        for order in (20, 32):
            data[f"projected_{order}"] = integrate(y[:, :16], w[:, :16], shift[:16], k, g, order)
    require(all(np.isfinite(x).all() for x in data.values()), "Nonfinite simulation")
    cases = []
    for j, ratio in enumerate(RATIOS):
        for i, name in enumerate(NAMES):
            h = value[:, j, i]
            oracle = ref[:, 0, 0]
            record = dict(
                seed=seed,
                k=k,
                q=q,
                n=n,
                calibration=ratio * n,
                ratio=ratio,
                method=name,
                error=np.mean((h - oracle) ** 2),
                sign_loss=np.mean((h - sign[-1]) ** 2),
                full_sign=np.mean((oracle - sign[-1]) ** 2),
                invariance=np.max(abs(h - same[:, j, i])),
            )
            if n <= 256:
                projected = data["projected_32"][:, j, i]
                record.update(
                    projected=np.mean((projected - oracle[:16]) ** 2),
                    subset=np.mean((h[:16] - oracle[:16]) ** 2),
                    difference=np.mean((projected - h[:16]) ** 2),
                    projected_sign=np.mean((projected - sign[-1, :16]) ** 2),
                    gap=np.max(abs(projected - data["projected_20"][:, j, i])),
                )
            cases.append(record)
    return data, cases


def intervals(rows):
    def stat(k, q, n, r, model, metric, a):
        require(len(a) == 16 and np.isfinite(a).all(), "Incomplete comparison")
        radius = t.ppf(0.975, 15) * a.std(ddof=1) / 4
        return dict(
            k=k,
            q=q,
            n=n,
            ratio=r,
            method=model,
            metric=metric,
            mean=a.mean(),
            low=a.mean() - radius,
            high=a.mean() + radius,
        )

    lookup = {(r["k"], r["n"], r["ratio"], r["method"], r["seed"]): r for r in rows}
    require(len(lookup) == len(rows), "Repeated group")
    for k, q in CASES:
        for r in RATIOS:

            def values(n, name, field="error"):
                return np.array([lookup[k, n, r, name, s][field] for s in SEEDS])

            for arm in NAMES:
                for n in LENGTHS:
                    if arm != "abba":
                        yield stat(
                            k, q, n, r, arm, "minus_abba", values(n, arm) - values(n, "abba")
                        )
                    if n <= 256:
                        yield stat(
                            k,
                            q,
                            n,
                            r,
                            arm,
                            "minus_projected",
                            values(n, arm, "subset") - values(n, arm, "projected"),
                        )
                rate = np.log2(values(256, arm) / values(16384, arm)) / 6
                yield stat(k, q, 0, r, arm, "exponent", rate)


def run():
    root = ROOT / "results/local/offset/raw"
    root.mkdir(parents=True)
    files, rows = {}, []

    def save(name, data):
        p = root / (name + ".npz")
        with p.open("xb") as stream:
            np.savez(stream, **data)
        files["raw/" + p.name] = file_hash(p)

    for seed in SEEDS:
        for n in LENGTHS:
            bank = draws(n, seed)
            tag = f"{seed}_{n}"
            save("draws_" + tag, bank)
            for k, q in CASES:
                data, cases = score(bank, k, q, seed)
                save(f"scores_{tag}_{k}", data)
                rows.extend(cases)
        print(seed, len(rows), flush=True)
    estimates = list(intervals(rows))
    require(
        len(rows) == 5760 and len(estimates) == 528 and len(files) == 480, "Incomplete offset test"
    )
    dest = OUT / "offset"
    dest.mkdir()
    for name, table in (("scores", rows), ("intervals", estimates)):
        path = dest / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = ("scripts/bridges.py", "scripts/bridge_constant.py", "notes/offset_test.md")
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={p: file_hash(ROOT / p) for p in sources},
        ),
    )


if __name__ == "__main__":
    run()
