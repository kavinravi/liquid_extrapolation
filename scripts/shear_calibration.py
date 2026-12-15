"""Noise-matched calibration with selected and random binary control words."""

import json
from math import ceil, log2

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from shears.calibration import designs, observation, score, slips, solve, variance
from src.pilot import ROOT
from study.run import file_hash, write_json

LENGTHS = (20, 40, 80, 160, 320, 480)
NOISE = 0.5
SEEDS = range(18001, 18017)
SYSTEMS = 8
WORDS = 512


def tests(bits, ends):
    """Extend the word on its left, so the row multiplications stay incremental."""
    p = q = np.ones(len(bits), dtype=object)
    for j, zero in enumerate(bits.T, 1):
        total = p + q
        p, q = np.where(zero == 0, p, total), np.where(zero == 0, total, q)
        if j in ends:
            yield j, np.stack((p - 1, q - 1), 1)


def repeats(length):
    return ceil(3 * log2(length + 2)) + 8


def calibrate(rows, observations, last, length, direct):
    r = repeats(length)
    counts = np.full(length, r)
    counts[-1] += r * length
    means = observations[:length, ..., :r].mean(-1)
    means[-1] = (means[-1] + last.mean(-1) * length) / (length + 1)
    require(
        last.shape == (2, 2, length * r) and counts.sum() * 4 == 8 * length * r, "Unpaired design"
    )
    return solve(rows[:length], means, counts, direct=direct)


def draw(seed, system, lengths=LENGTHS, words=WORDS):
    rng = np.random.default_rng([seed, system, 378031])
    theta = tuple(int.from_bytes(rng.bytes(96)) for _ in range(2))
    limit = max(lengths)
    chosen, random = designs(limit, rng)
    noise = rng.normal(scale=NOISE, size=(limit, 2, 2, repeats(limit)))
    raw = dict(theta=np.asarray(theta, dtype="S"), noise=noise)
    signals = {}
    for tag, rows in [("chosen", chosen), ("random", random)]:
        raw[tag + "_offset_rows"] = np.asarray(rows, dtype="S")
        signal = signals[tag] = observation(rows, theta)
        raw[tag + "_labels"] = signal[..., None] + noise
    # Each word's target is integrated over independent uniform preparation angles.
    horizon = {L: [L + j * L // 20 for j in range(11)] for L in lengths}
    ends = {m for g in horizon.values() for m in g}
    bits = rng.integers(2, size=(words, max(ends)), dtype=np.uint8)
    raw["reverse_words"] = np.packbits(bits, axis=1)
    targets = dict(tests(bits, ends))
    reports = []
    fits = []
    for L, grid in horizon.items():
        r = repeats(L)
        extra = raw[f"noise_{L}"] = rng.normal(scale=NOISE, size=(2, 2, L * r))
        models = {}
        for tag, rows in [("chosen", chosen), ("random", random)]:
            last = raw[f"{tag}_labels_{L}"] = signals[tag][L - 1, ..., None] + extra
            methods = [tag, "direct"] if tag == "chosen" else [tag]
            for name in methods:
                fit = calibrate(rows, raw[tag + "_labels"], last, L, name == "direct")
                models[name] = fit
                mask = raw[f"{name}_slips_{L}"] = slips(fit, rows[:L], theta)
                raw[f"{name}_lifts_{L}"] = np.asarray(fit.lifts, dtype="S")
                fits.append(
                    dict(
                        seed=seed,
                        system=system,
                        L=L,
                        method=name,
                        slips=mask.sum(),
                        estimate=json.dumps(fit.eta),
                        info=json.dumps(fit.info),
                    )
                )
        for m in grid:
            q = targets[m]
            record = dict(
                seed=seed,
                system=system,
                L=L,
                m=m,
                ratio=m / L,
                words=words,
                labels=8 * r * L,
                commands=4 * r * (L * (L + 3) + L * (2 + 2 * L)),
            )
            # The bound for an unrestricted adaptive design uses the largest offset norm.
            u, v = chosen[L - 1]
            norm2 = (q.astype(float) ** 2).sum(1)
            bound = norm2 / (norm2 + record["labels"] * (u * u + v * v) / NOISE**2) / 2
            raw[f"all_{L}_{m}"] = bound
            record["universal"] = bound.mean()
            for name, fit in models.items():
                values = raw[f"{name}_{L}_{m}"] = score(q, fit, theta, NOISE)
                record[name + "_plain"] = values[:, 1].mean()
                record[name] = values[:, 3].mean()
                if name != "direct":
                    d = variance(q.astype(float), fit.info, NOISE)
                    lower = raw[f"{name}_lower_{L}_{m}"] = 0.5 * (d / (1 + d))
                    require((lower + 1e-14 >= bound).all(), "Inconsistent design bound")
                    record[name + "_lower"] = lower.mean()
            reports.append(record)
    return reports, fits, raw


def summary(results):
    # Systems share a block seed. Form independent block means before measuring variation.
    info = ["L", "m", "ratio", "labels", "commands"]
    fields = [k for k in results[0] if k not in info + ["seed", "system", "words"]]
    for L in LENGTHS:
        for m in sorted({r["m"] for r in results if r["L"] == L}):
            group = [r for r in results if r["L"] == L and r["m"] == m]
            require(
                [(r["seed"], r["system"]) for r in group]
                == [(s, i) for s in SEEDS for i in range(SYSTEMS)],
                "Incomplete panel",
            )
            row = {k: group[0][k] for k in info}
            data = {
                k: np.array([r[k] for r in group]).reshape(len(SEEDS), SYSTEMS).mean(1)
                for k in fields
            }
            data["benefit"] = data["random"] - data["chosen"]
            data["vs_bound"] = data["random_lower"] - data["chosen"]
            for k, v in data.items():
                row[k] = v.mean()
                row[k + "_se"] = v.std(ddof=1) / len(v) ** 0.5
            yield row


def run():
    folder = OUT / "shear_calibration"
    raw = ROOT / "results/local/shear_calibration/raw"
    raw.mkdir(parents=True)
    folder.mkdir()
    results, fits, files = [], [], {}
    for s in SEEDS:
        for j in range(SYSTEMS):
            batch, estimates, arrays = draw(s, j)
            results.extend(batch)
            fits.extend(estimates)
            path = raw / f"{s}-{j}.npz"
            np.savez_compressed(path, **arrays)
            files["raw/" + path.name] = file_hash(path)
        print(s, len(results), flush=True)
    for name, items in (("draws", results), ("fits", fits), ("summary", list(summary(results)))):
        path = folder / (name + ".csv")
        write_csv(path, items)
        files[path.name] = file_hash(path)
    sources = {
        s: file_hash(ROOT / s)
        for s in [
            "shears/__init__.py",
            "shears/calibration.py",
            "scripts/shear_calibration.py",
            "notes/shear_calibration.md",
        ]
    }
    write_json(
        folder / "manifest.json",
        dict(
            files=files,
            sources=sources,
            noise=NOISE,
            channels=["phase_difference_turns", "plain_mse", "attenuation", "attenuated_mse"],
        ),
    )
    print("Checked", len(results), "draws", len(fits), "estimates")


if __name__ == "__main__":
    run()
