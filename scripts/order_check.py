"""Terminal risk sandwiches for a binary filter. Enumerate all effective key sequences."""

from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def walsh(v):
    out = v.copy()
    step = 1
    while step < len(out):
        a, b = out.reshape(-1, 2, step).transpose(1, 0, 2)
        a[:], b[:] = a + b, a - b
        step *= 2
    return out


def cube(n):
    words = np.arange(2**n)
    return (1 - 2 * ((words[None, :] >> np.arange(n)[:, None]) & 1)).astype(np.int8)


def groups(n, q):
    blocks = np.array_split(np.arange(n - 1), q)
    masks = [np.sum(1 << block) for block in blocks]
    anchors = sum(1 << block[0] for block in blocks)
    indices = np.arange(2**n)
    base = indices[(indices & anchors) == 0]
    flips = ((1 - cube(q).T) // 2) @ masks
    orbits = base[:, None] ^ flips
    require(np.array_equal(np.sort(orbits.ravel()), indices), "Invalid partition")
    return orbits


def targets(keys, a, rate):
    n = len(keys)
    lam = np.exp(-rate / n)
    h = np.ones(2**n)
    z = u = v = np.zeros_like(h)
    for bit in keys:
        w = bit / np.sqrt(n)
        prior = lam * np.tanh(z)
        h *= 1 + prior * np.tanh(a * w)
        z = np.arctanh(prior) + a * w
        v = lam * v - lam * (1 - lam**2) * u**3 / 3
        u = lam * u + w
    require(h.min() > 0 and abs(h.mean() - 1) < 1e-12, "Invalid marginal law")
    return dict(z=z, y=np.tanh(z), density=h, linear=u, cubic=v)


def bound(y, target, h, r, logit):
    """Equation (4) on disjoint rows, averaging cubes under the uniform law."""
    inner = np.abs(np.mean(r * target, axis=-1))
    if logit:
        scale = np.sqrt(np.mean(r**2 / (h * (1 - y**2) ** 2), axis=-1))
        barrier = np.min((1 - abs(y)) * np.sqrt(h / h.shape[-1]), axis=-1)
        scale += inner / barrier
    else:
        scale = np.sqrt(np.mean(r**2 / h, axis=-1))
    return np.mean((inner / np.where(scale > 0, scale, np.inf)) ** 2)


def check(n, a, rate, keys, orbits):
    arrays = targets(keys, a, rate)
    h, z, y = arrays["density"], arrays["z"], arrays["y"]
    u, v = arrays["linear"], arrays["cubic"]
    order = np.bitwise_count(np.arange(2**n))
    rows = []
    for kind in ("logit", "direct"):
        logit = kind == "logit"
        target = z if logit else y
        coef = walsh(target) / len(y)
        require(abs(coef[order % 2 == 0]).max() < 1e-12, "Broken sign symmetry")
        for d, ix in orbits.items():
            parity = 1.0 - 2 * (order[: ix.shape[-1]] % 2)
            block = bound(y[ix], target[ix], h[ix], parity, logit)
            residual = walsh(np.where(order > d, coef, 0))
            lower = bound(y, target, h, residual, logit)
            projected = target - residual
            pred = np.tanh(projected) if logit else projected
            arrays[f"{kind}_{d}"] = pred
            upper = np.mean(h * (pred - y) ** 2)
            if not rate and logit:
                require(max(lower, block, upper) < 1e-20, "Static filter must be linear in logits")
                lower = block = upper = 0.0
            row = dict(
                n=n,
                a=a,
                rate=rate,
                kind=kind,
                degree=d,
                global_lower=lower,
                block_lower=block,
                projected=upper,
            )
            if d in (1, 3):
                approx = a * u
                if d == 3:
                    approx += a**3 * (v if logit else v - u**3 / 3)
                pred = np.tanh(approx) if logit else approx
                arrays[f"{kind}_taylor_{d}"] = pred
                row["taylor"] = np.mean(h * (pred - y) ** 2)
                upper = min(upper, row["taylor"])
            require(max(block, lower) <= upper * (1 + 1e-5) + 1e-27, "Inconsistent risk interval")
            rows.append(row)
    return rows, arrays


def run():
    raw = ROOT / "results/local/order_check/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}

    def save(name, **arrays):
        p = raw / f"{name}.npz"
        with p.open("xb") as f:
            np.savez(f, **arrays)
        files["raw/" + p.name] = file_hash(p)

    for n in (8, 12, 16):
        keys = cube(n)
        orbits = {d: groups(n, d + 2) for d in (1, 3, 5)}
        save(f"keys_{n}", keys=keys, **{f"order_{d}": ix for d, ix in orbits.items()})
        for a in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 1.5):
            for rate in (0, 1 / 32, 1 / 8, 1 / 2, 2, 4):
                table, arrays = check(n, a, rate, keys, orbits)
                save(f"{n}_{a}_{rate}", **arrays)
                rows.extend(table)
    require(len(files) == 111 and len(rows) == 648, "Incomplete grid")
    out = OUT / "order_check"
    out.mkdir()
    write_csv(out / "scores.csv", rows)
    files["scores.csv"] = file_hash(out / "scores.csv")
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            files=files,
            sources={"notes/order_check.md": file_hash(ROOT / "notes/order_check.md")},
        ),
    )
    print(len(rows), len(files) - 1)


if __name__ == "__main__":
    run()
