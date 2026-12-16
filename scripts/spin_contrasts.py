"""Worst risks of one-bit sensing with a randomly rotated physical calibration."""

import csv
import json
import lzma
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen, sector_transfer as sector
from scripts.commission_contrasts import SEEDS
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sector_contrasts import collect
from scripts.sensing_contrasts import direction
from scripts.sensing_transfer import BLIND_LOSS
from scripts.spin_export import HEADER, MASKS
from scripts.sweep_summary import OUT

HALF = np.pi / 360
BANDS = (25, 50)
TESTS = tuple(
    f"{mode}{b}_{n}_loss"
    for b, mode, n in product(BANDS, ("fixed", "varying"), ("three", "two"))
)
RESIDUALS = np.exp(1j * np.array([-HALF, HALF]))


def decode(fields):
    """Restore signed lines for all four masks, in orientation, turn and request order."""
    require(len(fields) == 4 and all(len(f) == 1440 for f in fields), "Bad table shape")
    bits = (
        np.frombuffer("".join(fields).encode("ascii"), dtype=np.uint8).astype(int) - 49
    )
    idx, sign = np.divmod(bits.reshape(4, 360, 2, 2), 3)
    for mask, row in zip(MASKS, idx, strict=True):
        require(np.isin(row, mask).all(), "Unavailable timestamp")
    signed = (sign - 1)[..., None] * sector.LINES[idx]
    return signed


def minimum(z, h):
    """Minimize the real component over a symmetric arc including a possible antipode."""
    radius = np.abs(z)
    c = np.cos(h)
    return np.where(
        -z.real >= radius * c, -radius, z.real * c - np.abs(z.imag) * np.sin(h)
    )


def correlations(z, h):
    # Axis 1 ranges over the 360 equally probable relative orientations.
    fixed = minimum(z.mean(axis=1)[..., None] * RESIDUALS, h)
    varied = minimum(z[..., None] * RESIDUALS, h).mean(axis=1)
    endpoints = sector.R * np.stack((fixed, varied)).min(axis=(2, 3, 4))
    # Positive endpoint minima are sharp. See notes/spin.md for the negative case.
    return np.maximum(-1, np.minimum(endpoints, endpoints / np.cos(HALF))), endpoints


def center(seed, b):
    _, mid = sector.programs(seed)
    v = mid.reshape(360, 2, 2, 2)
    shift = np.array([1, -1]) * (sector.arc(b) - sector.arc(sector.BOUND)) / 2
    return (v[..., 0] + 1j * v[..., 1]) * np.exp(1j * shift[:, None])


def optimal(b, varying, deleted):
    """Sharp expected correlation for an arbitrary continuous spin of the three lines."""
    h = sector.arc(b) / 2
    half_gaps = np.array([np.pi / 6, np.pi / 3] if deleted else 3 * [np.pi / 6])
    if varying:
        width = np.minimum(half_gaps, np.pi / 2 - h)
        areas = np.sin(width + h) - np.sin(h)
    else:
        areas = np.sin(half_gaps) * np.cos(h)
    return 2 * sector.R * areas.sum() / np.pi


def passive_ok(loss):
    return (1 - 2 * loss) > 2**-0.5 + 1e-9


def check_original(lines, mid, ref):
    directions = lines[0].reshape(720, 2, 2)
    rho = sector.worst(directions, mid)
    mistakes = sector.sensing.error(rho)
    good = rho > 2**-0.5
    for k, num in dict(
        uncovered=1 - good.all(-1).mean(),
        single=1 - good.mean(),
        error=mistakes.mean(),
        loss=sector.sensing.loss(rho).mean(),
        maximum=mistakes.max(),
    ).items():
        require(abs(num - ref[k]) < 1e-12, "Changed full-choice results")


def risks(signed, centers):
    line = signed[..., 0] + 1j * signed[..., 1]
    values = {}
    for b in BANDS:
        z = line * centers[b].conj()
        lower, upper = correlations(z, sector.arc(b / 100) / 2)
        for i, mode in enumerate(("fixed", "varying")):
            risks = (1 - lower[i]) / 2
            values[f"{mode}{b}_three_loss"] = risks[0]
            values[f"{mode}{b}_two_loss"] = risks[1:].max()
            for label, risk in zip(HEADER[4:], risks[1:], strict=True):
                values[f"{mode}{b}_{label}"] = risk
        values[f"slack{b}"] = (upper - lower).max() / 2
        require(
            np.all(lower[0] + 1e-12 >= lower[1]) and values[f"slack{b}"] < 0.00002,
            "Risk ordering or precision error",
        )
    return values


def load(methods):
    ref = collect(methods)
    centers = {s: {b: center(s, b / 100) for b in BANDS} for s in SEEDS}
    original = {s: sector.programs(s)[1] for s in SEEDS}
    data = {}
    with lzma.open(OUT / "spin_choices.csv.xz", "rt", newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows) == HEADER, "Changed policy schema")
        for seed, model, panel, *fields in rows:
            key = model, panel, int(seed)
            s = int(seed)
            require(key in ref and key not in data, "Unexpected policy")
            lines = decode(fields)
            check_original(lines, original[s], ref[key])
            data[key] = dict(
                model=model,
                panel=panel,
                seed=s,
                passed=ref[key]["passed"],
                **risks(lines, centers[s]),
            )
    require(set(data) == set(ref), "Missing decisions")
    for s, m in product(SEEDS, ("midpoint", "second")):
        require(
            data[m, "raw", s] | dict(panel="shifted") == data[m, "shifted", s],
            "Changed control",
        )
    return data


def summarize(data, names):
    values, means, checks = {}, [], []
    for m, g in product(names, sector.GRIDS):
        rows = [data[m, g, s] for s in SEEDS]
        x = values[m, g] = {
            k: np.array([row[k] for row in rows]) for k in ("passed", *TESTS)
        }
        mean = dict(model=m, panel=g, passed=x["passed"].sum())
        for k in TESTS:
            mean[k] = x[k].mean()
            mean[k + "_peak"] = x[k].max()
            mean[k + "_count"] = sum(x["passed"] * passive_ok(x[k]))
        means.append(mean)

    def compare(a, b, g, h, k):
        x = values[a, g]
        y = x if b == "passive" else values[b, h]
        test = x[k]
        ref = np.full_like(test, BLIND_LOSS) if b == "passive" else y[k]
        n = int((x["passed"] * y["passed"]).sum())
        checks.append(
            dict(
                panel=g,
                comparison_panel=h,
                model=a,
                control=b,
                metric=k,
                target=test.mean(),
                reference=ref.mean(),
                **statistics(ref - test, n),
            )
        )

    for k in TESTS:
        for g in sector.GRIDS:
            for a, b in combinations([*names, "passive"], 2):
                compare(a, b, g, g, k)
        for a in names:
            if a not in ("second", "midpoint"):
                compare(a, a, "shifted", "raw", k)
    require(len(checks) == 12776, "Changed comparison family")
    holm(checks)
    for r in checks:
        r["direction"] = direction(r)
    return means, checks


def main():
    cfg = json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())
    methods = frozen.methods(cfg["models"])
    data = load(methods)
    means, checks = summarize(data, [*methods, *sector.CONTROLS])
    write_csv(OUT / "spin_fits.csv", list(data.values()))
    write_csv(OUT / "spin_means.csv", means)
    write_csv(OUT / "spin_contrasts.csv", checks)
    print(len(checks), "tests", sum(abs(r["direction"]) for r in checks), "decisions")
    print("Maximum slack", max(r[f"slack{b}"] for r in data.values() for b in BANDS))


if __name__ == "__main__":
    main()
