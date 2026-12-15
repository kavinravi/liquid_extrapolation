"""Check one indistinguishable alternative on the saved random histories."""

import csv
import json
import math
from fractions import Fraction as F

import numpy as np

from pulses.systems import C, H, solve
from scripts.clock_witness import decay
from scripts.compare import write_csv
from scripts.hidden_band import sparse
from scripts.passive_scores import LOCAL, OUT, inputs
from study.run import configure, file_hash, write_json
from volume import reference


def union_bound(width, histories, length):
    lo, hi = decay(F(1, 8))
    w = width + F(1, 2**22)
    bound = F(0)
    for i in range(length):
        available = max(0, w - lo**i)
        if available:
            # Keep the new drive and n preceding drives. Other partial sums are nonnegative.
            bound += min(
                available ** (n + 1)
                / (2 ** (n + 1) * math.factorial(n + 1) * (1 - hi) ** n * lo ** (n * (n - 1) // 2))
                for n in range(i + 1)
            )
    return min(F(1), histories * bound)


def records(root):
    with (OUT / "exposure_banks/scores.csv").open() as f:
        banks = {
            int(r["seed"]): r["key"]
            for r in csv.DictReader(f)
            if r["task"] == "exposure_linear" and r["split"] == "train"
        }
    assert len(banks) == 16
    lo, hi = decay(F(1, 8))
    rho = float((hi + lo) / 2)
    assert max(abs(v - F.from_float(rho)) for v in (lo, hi)) < F(1, 2**52)
    results = []
    for seed, key in sorted(banks.items()):
        _, u, y, hashes = inputs(False, "exposure_linear", seed)
        assert hashes["train"] == key and u.shape == (24576, 24)
        x = np.ones((*u.shape, 3))
        x[..., 0], x[..., 2] = u, H
        np.testing.assert_array_equal(y, (reference(x, "linear") - 1).astype(np.float32))
        r = np.empty_like(u, dtype=float)
        z = np.zeros(len(u))
        for i, drive in enumerate(u.T.astype(float)):
            r[:, i] = drive - z
            z = drive - rho * r[:, i]
        assert np.max(np.abs(r)) <= 2 and np.max(r) < 1.8 - 1e-11
        row, step = np.unravel_index(r.argmax(), r.shape)
        np.savez_compressed(root / "raw" / f"{seed}.npz", residual=r)
        results.append(
            dict(seed=seed, key=key, maximum=r.max(), minimum=r.min(), row=row, step=step)
        )
    return results


def reversal(t, altered):
    """Return residual and integral since switching from -1 to +1 after four units."""
    r = 2 - np.exp(-8)
    if not altered:
        return r * np.exp(-2 * t), -r * np.expm1(-2 * t) / 2
    d = (1.8 / 3 - 1 / 36) ** 0.5
    theta = np.arctan((r - 1.8 + 1 / 6) / d)
    crossing = (theta - np.arctan(1 / (6 * d))) / (6 * d)
    h, k = np.minimum(t, crossing), np.maximum(t - crossing, 0)
    angle = theta - 6 * d * h
    integral = (1.8 - 1 / 6) * h + np.log(np.cos(angle) / np.cos(theta)) / 6
    end = np.where(t <= crossing, 1.8 - 1 / 6 + d * np.tan(angle), 1.8 * np.exp(-2 * k))
    return end, integral - 0.9 * np.expm1(-2 * k)


def check_solution():
    error = 0
    for t in (1 / 1024, 1 / 32, 1 / 16, H, 1.0, 4.0):
        end, integral = reversal(t, True)
        z, avg = solve(
            np.array([2 - np.exp(-8)]), t, lambda r: 2 * r + 6 * np.maximum(0, r - 1.8) ** 2
        )
        error = max(error, abs(z[0] - end), abs(avg[0] - integral / t))
    assert error < 1e-10
    return float(error)


def separation_bound():
    lo, hi = decay(F(1, 8))
    # During this much time the altered residual stays above 1.9.
    time = (F(1, 10) - hi**32) / (4 + 6 * F(1, 5) ** 2)
    assert 0 < time < F(1, 8)
    return F(3, 5) * lo * 6 * F(1, 10) ** 2 * time * (1 - 8 * time)


def test_case(n):
    t = np.arange(4 * n + 1) / n
    dt = np.r_[4.0, np.diff(t)]
    x = np.column_stack([np.r_[-1.0, np.ones(len(t) - 1)], dt])
    data = dict(commands=x)
    kernels = []
    for altered, tag in ((False, "baseline"), (True, "altered")):
        end, integral = reversal(t, altered)
        speed = np.r_[1 - C + C * (1 - np.exp(-8)) / 8, 1 + C * (1 - np.diff(integral) * n)]
        data[tag + "_state"] = 1 - end
        data[tag + "_speed"] = speed
        # sparse computes volume intersections first. Divide by the actual row duration here.
        kernels.append(sparse(speed * dt, 1).multiply((1 / dt)[:, None]).tocsr())
    error = kernels[1] - kernels[0]
    data["mse"] = np.asarray(error.multiply(error).sum(1)).ravel()
    data["sup"] = np.asarray(abs(error).sum(1)).ravel()
    j = data["sup"].argmax()
    signs = data["signs"] = np.where(error.getrow(j).toarray().ravel() < 0, -1, 1)
    data["linear_flux"], data["altered_flux"] = [m @ signs for m in kernels]
    np.testing.assert_allclose(
        data["altered_flux"][j] - data["linear_flux"][j], data["sup"][j], atol=1e-12, rtol=0
    )
    # Include the entire first 1/8 of the reversal for every grid.
    gap = data["altered_speed"] - data["baseline_speed"]
    mean = gap[1 : 1 + n // 8].mean()
    assert mean > float(separation_bound())
    return dict(
        subdivisions=n,
        mean_gap=mean,
        tracer_rms=np.sqrt(data["mse"].mean()),
        max_gap=data["sup"][j],
        row=j,
    ), data


def run():
    configure()
    root = LOCAL / "edge_check"
    (root / "raw").mkdir(parents=True)
    checks = records(root)
    write_csv(root / "support.csv", checks)
    probs = []
    for i in range(2, 6):
        bound = union_bound(F(i, 20), 16 * 24576, 24)
        if i == 4:
            assert bound < F(15, 1000)
        probs.append(dict(width=i / 20, upper=math.ceil(bound * 10**12) / 1e12))
    write_csv(root / "probability.csv", probs)
    gap = float(separation_bound())
    discrepancy = check_solution()
    scores = []
    for i in range(3, 11):
        row, data = test_case(2**i)
        scores.append(dict(**row, lower=gap, discrepancy=discrepancy))
        np.savez_compressed(root / "raw" / f"query-{i}.npz", **data)
    write_csv(root / "scores.csv", scores)
    paths = (
        "scripts/edge_check.py",
        "notes/edge_check.md",
        "scripts/clock_witness.py",
        "scripts/hidden_band.py",
        "pulses/systems.py",
        "scripts/passive_scores.py",
        "volume/__init__.py",
        "results/sweeps/exposure_banks/scores.csv",
    )
    write_json(
        root / "manifest.json",
        dict(
            study=json.loads((OUT / "exposure_banks/manifest.json").read_text())["study"],
            sources={k: file_hash(OUT.parents[1] / k) for k in paths},
            files={
                str(f.relative_to(root)): file_hash(f)
                for f in sorted(root.rglob("*"))
                if f.is_file()
            },
        ),
    )
    print(len(checks), "banks, maximum positive residual", max(r["maximum"] for r in checks))
    print("bounds", probs, "lower separation", gap, "solver discrepancy", discrepancy)
    print(scores[0], scores[-1])


if __name__ == "__main__":
    run()
