"""Measure conditional variance of a known motion law after a fixed memory read."""

import csv
import json

import numpy as np

from harness.storage import require
from keyed import LOOKUP
from phase import OMEGA, SLOPE
from scripts.compare import write_csv
from scripts.phase_modes import power
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

TIMES = 2.0 ** np.arange(19)
PARENT = OUT / "routing_scores"


def values(rng, shape):
    return rng.choice([-1, 1], size=shape) * rng.uniform(0.35, 0.6, size=shape)


def release(u, s):
    a = s * (OMEGA + SLOPE * u**2)
    z = u * (1 - np.exp(1j * a))
    f = OMEGA + SLOPE * abs(z) ** 2
    derivative = SLOPE * (4 * u * (1 - np.cos(a)) + 4 * SLOPE * s * u**3 * np.sin(a))
    return z, f, derivative


def posterior(rng, total, b):
    """Draw a fresh command conditional on u + b dot V where u is uniform on two intervals."""
    result = np.empty_like(total)
    count = np.zeros(len(total), np.int64)
    remaining = np.arange(len(total))
    while len(remaining):
        v = values(rng, (len(remaining), b.shape[1]))
        u = total[remaining] - (b[remaining] * v).sum(1)
        inside = (0.35 <= abs(u)) & (abs(u) <= 0.6)
        result[remaining[inside]] = u[inside]
        count[remaining] += 1
        remaining = remaining[~inside]
    return result, count


def quantized(rng, u, bits):
    levels = 2 ** (bits - 1)
    a = np.minimum(np.floor((abs(u) - 0.35) * 4 * levels).astype(int), levels - 1)
    code = a + (u < 0) * levels
    v = np.sign(u) * (0.35 + 0.25 * (a + rng.random(len(u))) / levels)
    return code, v


def difference(z, f, u, w):
    a, b = np.column_stack((z, -u)), np.column_stack((f, w))
    return np.array([power(a, b, t, 2 * t) for t in TIMES])


def learned():
    with (PARENT / "scores.csv").open() as h:
        models = {
            r["model"]: np.asarray(json.loads(r["p"]))
            for r in csv.DictReader(h)
            if r["law"] == "spin" and r["model"] in ("soft_basis", "single_energy")
        }
    require(len(models) == 2, "Missing learned probabilities")
    for name, p in models.items():
        require((p.argmax(-1) == LOOKUP).all() and (p > 0).all(), "Expected a correct soft read")
        yield name, np.stack([r[np.arange(4) != j] / r[j] for r, j in zip(p, LOOKUP, strict=True)])


def sample(seed, count, learned_weights, raw):
    rng = np.random.default_rng(seed)
    x = values(rng, (count, 4))
    u = x[:, 0]
    s = rng.uniform(0.8, 1.9, count)
    tau = rng.uniform(1, 2, count)
    q = rng.integers(4, size=count)
    z, f, derivative = release(u, s)
    zero = difference(z, f, np.zeros_like(z), f)
    raw.update(x=x, s=s, tau=tau, query=q, z=z, f=f, derivative=derivative, zero=zero, times=TIMES)

    def save(kind, level, prime, scores, **extras):
        second, speed, _ = release(prime, s)
        bayes = difference(z, f, second, speed) / 2
        arrays = dict(prime=prime, second=second, speed=speed, bayes=bayes, **scores, **extras)
        raw.update({f"{kind}_{level}_{k}": a for k, a in arrays.items()})
        for k, t in enumerate(TIMES):
            result = dict(
                seed=seed,
                kind=kind,
                level=level,
                time=int(t),
                zero=zero[k].mean(),
                bayes=bayes[k].mean(),
            )
            for name, a in scores.items():
                result[name] = a[k].mean()
            for name in ("bound", "endpoint", "read_error"):
                if name in extras:
                    a = extras[name]
                    result[name] = abs(a[k] if a.ndim == 2 else a).max()
            if "attempts" in extras:
                result.update(
                    mean_draws=extras["attempts"].mean(), max_draws=extras["attempts"].max()
                )
            yield result

    for j in range(0, 15, 2):
        rho = 2.0 ** (-j)
        # Materialize both softmax rows at finite logits.
        weights = np.exp([np.log(3 / rho), 0.0, 0.0, 0.0])
        weights /= weights.sum()
        b = np.broadcast_to(weights[1:] / weights[0], (count, 3))
        total = u + (b * x[:, 1:]).sum(1)
        prime, draws = posterior(rng, total, b)
        y = x @ weights
        lam = 4 * weights[-1]
        exact = (y - lam * x.mean(1)) / (1 - lam)
        np.testing.assert_allclose(exact, u, atol=1e-15, rtol=0)
        yz, yf, _ = release(y, s)
        c = TIMES[:, None] * rho
        a = c * tau * derivative / 3
        phi2 = (np.cos(0.475 * a) * np.sinc(0.125 * a / np.pi)) ** 6
        limit = 0.5 * abs(z) ** 2 * (1 - phi2)
        fixed, omega, _ = release(exact, s)
        t = TIMES[:, None]

        def error(time):
            return (z * np.exp(1j * f * time) - fixed * np.exp(1j * omega * time)).real

        yield from save(
            "head",
            j,
            prime,
            dict(direct=difference(z, f, yz, yf), critical=limit),
            attempts=draws,
            read=y,
            weights=weights,
            total=total,
            read_error=exact - u,
            ideal=exact,
            corrected=fixed,
            corrected_f=omega,
            endpoint=np.maximum(abs(error(t)), abs(error(2 * t))),
            bound=abs(z - fixed) + 2 * t * abs(f - omega) * abs(fixed),
            direct_z=yz,
            direct_f=yf,
        )

    for bits in range(2, 17, 2):
        code, prime = quantized(rng, u, bits)
        yield from save("bits", bits, prime, {}, code=code)
    for name, odds in learned_weights.items():
        b = odds[q]
        total = u + (b * x[:, 1:]).sum(1)
        prime, draws = posterior(rng, total, b)
        read = total / (1 + b.sum(1))
        yz, yf, _ = release(read, s)
        yield from save(
            name,
            0,
            prime,
            dict(direct=difference(z, f, yz, yf)),
            attempts=draws,
            odds=odds,
            total=total,
            read=read,
            direct_z=yz,
            direct_f=yf,
        )


def aggregate(rows):
    keys = dict.fromkeys((r["kind"], r["level"], r["time"]) for r in rows)
    for k, j, t in keys:
        subset = [r for r in rows if (r["kind"], r["level"], r["time"]) == (k, j, t)]
        require(len({r["seed"] for r in subset}) == len(subset) == 16, "Wrong seed coverage")
        row = dict(kind=k, level=j, time=t)
        for name in ("zero", "bayes", "direct", "critical", "mean_draws"):
            if name in subset[0]:
                a = np.array([r[name] for r in subset])
                row[name] = a.mean()
                row[name + "_se"] = a.std(ddof=1) / np.sqrt(len(a))
        for name in ("bound", "endpoint", "read_error", "max_draws"):
            if name in subset[0]:
                row[name] = max(r[name] for r in subset)
        yield row


def run():
    weights = dict(learned())
    raw = ROOT / "results/local/read_precision/raw"
    raw.mkdir(parents=True)
    rows, files = [], {}
    for seed in range(16601, 16617):
        arrays = {}
        group = list(sample(seed, 4096, weights, arrays))
        require(
            len(group) == 18 * 19 and all(np.isfinite(a).all() for a in arrays.values()), "Bad grid"
        )
        path = raw / f"{seed}.npz"
        with path.open("xb") as h:
            np.savez_compressed(h, **arrays)
        files["raw/" + path.name] = file_hash(path)
        rows.extend(group)
        print(seed, len(group), path.stat().st_size, flush=True)
    dest = OUT / "read_precision"
    dest.mkdir()
    for name, panel in (("scores.csv", rows), ("summary.csv", list(aggregate(rows)))):
        write_csv(dest / name, panel)
        files[name] = file_hash(dest / name)
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "notes/read_precision_test.md",
            "scripts/read_precision.py",
            "scripts/phase_modes.py",
            "keyed/__init__.py",
            "phase/__init__.py",
            "results/sweeps/routing_scores/scores.csv",
        )
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))


if __name__ == "__main__":
    run()
