"""Compare k successive affine scans with a feedback rotation on the same parameters."""

import csv
import json

import numpy as np

from harness.storage import open_bank, read_record, require
from phase import simulate
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

PARENT = OUT / "phase_identify"


def evolve(x, params, proxy=None):
    w, g, c = params
    u, t = x.transpose(2, 0, 1)
    z = np.zeros((len(x), x.shape[1] + 1), complex)
    rate = np.empty_like(t)
    for j in range(u.shape[1]):
        r = (z if proxy is None else proxy)[:, j] - u[:, j]
        p = abs(r) ** 2
        rate[:, j] = w + g * p / (1 + c * p)
        z[:, j + 1] = u[:, j] + (z[:, j] - u[:, j]) * np.exp(1j * rate[:, j] * t[:, j])
    return z, rate


def analyze(x, y, params, raw):
    u = x[:, :, 0]
    runs = np.r_[0, 1 + np.flatnonzero(u[0, 1:] != u[0, :-1]), u.shape[1]]
    change = u[:, 1:] != u[:, :-1]
    require(np.all(change == change[0]), "Expected the same change locations")
    depth = len(runs) - 1
    fine = x.repeat(4, axis=1)
    fine[..., 1] /= 4
    exact, rate = evolve(x, params)
    raw.update(inputs=x, labels=y, exact=exact, frequencies=rate)
    state = np.zeros_like(exact)
    detailed = np.zeros((len(x), fine.shape[1] + 1), complex)
    for k in range(1, depth + 1):
        t = runs[k]
        if k < depth:
            p = abs(state[:, t] - u[:, t]) ** 2
            q = abs(exact[:, t] - u[:, t]) ** 2
            predicted = 2 * (u[:, t - 1] - u[:, t]) * (state[:, t] - exact[:, t]).real
            np.testing.assert_allclose(p - q, predicted, atol=5e-12, rtol=5e-12)
        state, speed = evolve(x, params, state)
        detailed, high = evolve(fine, params, detailed)
        raw.update(
            {f"stage{k}": state, f"rate{k}": speed, f"fine{k}": detailed, f"fine_rate{k}": high}
        )
        # Beyond token k repeated rotations preserve radius only up to roundoff.
        np.testing.assert_array_equal(state[:, : k + 1], exact[:, : k + 1])
        supported = abs(state[:, : t + 1] - exact[:, : t + 1]).max()
        gap = None
        if k < depth:
            j = runs[k + 1]
            gap = abs((state[:, j] - exact[:, j]).real)
        v = state[:, -1].real
        yield dict(
            runs=depth,
            passes=k,
            supported=supported,
            first_wrong_rmse=None if gap is None else np.sqrt(np.mean(gap**2)),
            distinguishable=None if gap is None else int((gap > 1e-10).sum()),
            rms_exact=np.sqrt(np.mean((v - exact[:, -1].real) ** 2)),
            rms_truth=np.sqrt(np.mean((v - y[:, -1]) ** 2)),
            refinement=abs(state - detailed[:, ::4]).max(),
            frequency_gap=np.sqrt(np.mean((speed[:, -1] - rate[:, -1]) ** 2)),
        )


def schedules(n, m):
    rng = np.random.default_rng([1_913_410_120, m])
    x = np.zeros((n, m, 2))
    x[:, ::2, 0] = rng.choice([-1, 1], (n, (m + 1) // 2)) * rng.uniform(
        0.25, 0.55, (n, (m + 1) // 2)
    )
    x[..., 1] = rng.uniform(0.5, 1, (n, m))
    x[:, -1, 1] = rng.uniform(32, 64, n)
    return x


def run():
    parent = json.loads((PARENT / "manifest.json").read_text())
    require(
        file_hash(PARENT / "scores.csv") == parent["files"]["scores.csv"], "Different parameters"
    )
    with (PARENT / "scores.csv").open() as f:
        table = {r["law"]: r for r in csv.DictReader(f) if r["selected"] == "True"}
    raw = ROOT / "results/local/phase_scans/raw"
    raw.mkdir(parents=True)
    scores, files = [], {}
    for law in ("spin", "soft"):
        row = table[law]
        params = json.loads(row["params"])
        require(row["model"].endswith("_energy") and len(params) == 3, "Wrong control")
        loc = ROOT / "results/local/phase_pilot"
        r = read_record(loc / f"trials/phase_{law}/15061/token_gru/attempt-001/record.json")
        require(r["study"] == parent["study"], "Unrelated inputs")
        bank = {
            k: (a.double().numpy(), b[..., 0].double().numpy())
            for k, (a, b) in open_bank(
                loc, {k: r["data"][k] for k in ("release", "change")}
            ).items()
        }
        for m in (2, 3, 4, 6, 8, 12, 16):
            x = schedules(128, m)
            bank["runs" + str(m)] = (x, simulate(x, law))
        for split, (x, y) in bank.items():
            arrays = {}
            group = [dict(law=law, split=split, **s) for s in analyze(x, y, params, arrays)]
            if split in row:
                np.testing.assert_allclose(
                    group[-1]["rms_truth"], float(row[split]), atol=1e-12, rtol=0
                )
            scores.extend(group)
            file = raw / f"{law}_{split}.npz"
            with file.open("xb") as f:
                np.savez_compressed(f, **arrays)
            files["raw/" + file.name] = file_hash(file)
    dest = OUT / "phase_scans"
    dest.mkdir()
    write_csv(dest / "scores.csv", scores)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "notes/phase_scans.md",
            "scripts/phase_scans.py",
            "phase/__init__.py",
            "results/sweeps/phase_identify/manifest.json",
        )
    }
    write_json(dest / "manifest.json", dict(study=parent["study"], sources=sources, files=files))
    print(
        len(scores), "stages, largest refinement discrepancy", max(r["refinement"] for r in scores)
    )


if __name__ == "__main__":
    run()
