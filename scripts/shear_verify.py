"""Check the saved measurement lifts, normal equations and long-word scores independently."""

from collections import defaultdict
import csv
import json
import math

from mpmath import mp
import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

UNIT = 2**768
STUDY = OUT / "shear_calibration"


def check_equations(bank, row):
    method = row["method"]
    tag = "random" if method == "random" else "chosen"
    n = int(row["L"])
    freq = bank[tag + "_offset_rows"][:n]
    lifted = bank[f"{method}_lifts_{n}"]
    r = 8 + math.ceil(3 * math.log2(n + 2))
    base = bank[tag + "_labels"][:n, ..., :r]
    extra = bank[f"{tag}_labels_{n}"]
    require(np.isfinite(base).all() and np.isfinite(extra).all(), "Invalid raw label")
    mean = base.mean(axis=-1)
    mean[-1] = (mean[-1] + n * extra.mean(axis=-1)) / (1 + n)
    phase = np.arctan2(mean[..., 1], mean[..., 0]) / (2 * np.pi)
    a = b = c = d = 0
    for j, ((u, v), (x, y)) in enumerate(zip(freq, lifted, strict=True)):
        u, v, x, y = map(int, (u, v, x, y))
        for i, z in enumerate((x, y)):
            require((z - round(float(phase[j, i]) * UNIT)) % UNIT == 0, "Different measured phase")
        if method == "direct" and j < n - 1:
            continue
        repeats = r * (n + 1) if j == n - 1 else r
        a += repeats * (u * u + v * v)
        b += repeats * (2 * u * v)
        c += repeats * (u * x + v * y)
        d += repeats * (v * x + u * y)
    det = a * a - b * b
    require(det > 0 and [a + b, a - b] == json.loads(row["info"]), "Invalid information matrix")
    h, k = json.loads(row["estimate"])
    error = max(abs(h * det - a * c + b * d), abs(k * det - a * d + b * c))
    require(error * 2 <= det, "Incorrect rounding of unwrapped fit")
    return h, k


def phase_response(bits, eta):
    r, s = (mp.expj(2 * mp.pi * x / UNIT) for x in eta)
    z = v = mp.mpc(1)
    for bit in reversed(bits):
        if bit:
            v = v * z * r
        else:
            z = z * v * s
    require(abs(abs(z * v) - 1) < mp.mpf("1e-90"), "Need higher precision")
    return z * v


def independent(bank, rows):
    estimates = {}
    for row in rows:
        e = check_equations(bank, row)
        if row["L"] == "480":
            estimates[row["method"]] = e
    require(len(rows) == 18 and set(estimates) == {"chosen", "direct", "random"}, "Incomplete fits")
    bits = np.unpackbits(bank["reverse_words"], axis=1)[:, :576]
    # Select the largest row using a separate normalized recurrence.
    x = y = np.ones(len(bits))
    for swap in bits.T:
        x, y = np.where(swap, x + y, x), np.where(swap, y, x + y)
    idx = int(np.argmax(x + y))
    w = bits[idx]
    u = v = 1
    for j in w:
        if j:
            u += v
        else:
            v += u
    truth = phase_response(w, map(int, bank["theta"]))
    result = []
    for name, params in estimates.items():
        predicted = phase_response(w, params)
        known = np.asarray(bank[f"{name}_480_576"][idx])
        fit = next(r for r in rows if r["method"] == name and r["L"] == "480")
        A, B = json.loads(fit["info"])
        variance = (mp.mpf((u + v - 2) ** 2) / A + mp.mpf((u - v) ** 2) / B) / 8
        gain = mp.exp(-variance / 2)
        plain = abs(predicted - truth) ** 2 / 2
        mse = abs(gain * predicted - truth) ** 2 / 2
        delta = max(
            abs(float(plain) - known[1]), abs(float(gain) - known[2]), abs(float(mse) - known[3])
        )
        require(delta < 5e-14, "Mismatch on 576-letter composition")
        result.append(
            dict(
                method=name,
                example=idx,
                plain=float(plain),
                gain=float(gain),
                mse=float(mse),
                saved=known[3],
                maximum=delta,
            )
        )
    return result


def main():
    meta = json.loads((STUDY / "manifest.json").read_text())
    groups = defaultdict(list)
    require(file_hash(STUDY / "fits.csv") == meta["files"]["fits.csv"], "Different fit table")
    with (STUDY / "fits.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["seed"], row["system"]].append(row)
    require(len(groups) == 128, "Incomplete study")
    scores = []
    with mp.workdps(260):
        for (seed, system), rows in groups.items():
            name = f"raw/{seed}-{system}.npz"
            path = ROOT / "results/local/shear_calibration" / name
            require(file_hash(path) == meta["files"][name], "Changed calibration measurements")
            with np.load(path, allow_pickle=False) as bank:
                for result in independent(dict(bank), rows):
                    scores.append(dict(seed=seed, system=system, **result))
    out = OUT / "shear_verify"
    out.mkdir()
    write_csv(out / "scores.csv", scores)
    write_json(
        out / "manifest.json",
        dict(
            calibration=file_hash(STUDY / "manifest.json"),
            files={"scores.csv": file_hash(out / "scores.csv")},
            sources={"scripts/shear_verify.py": file_hash(ROOT / "scripts/shear_verify.py")},
        ),
    )
    print(
        sum(map(len, groups.values())),
        "normal equations checked",
        len(scores),
        "compositions",
        max(r["maximum"] for r in scores),
    )


if __name__ == "__main__":
    main()
