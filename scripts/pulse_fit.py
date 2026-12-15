"""A same-prior, nonlinear least-squares control for the pulse reconstruction."""

import time

import numpy as np
from scipy.optimize import least_squares

from pulses import Piecewise, speeds
from pulses.systems import C, H, LAWS, pulses
from scripts.compare import write_csv
from scripts.pulse_scores import DEST, fit, perturb, rms, score
from src.pilot import ROOT
from study.run import file_hash, write_json
from volume.diagnostics import kernel

OUT = DEST.parent / "pulse_fit"


def by_slopes(slopes):
    k = len(slopes) // 2
    values = np.r_[0, slopes.cumsum() / k]
    return values - values[k]


def response(cell, n):
    u = np.linspace(-1, 1, n)
    end, mean = cell.step(u, H)
    _, after = cell.step(end - u, H)
    return 1 + C * np.stack([u - mean, -after], axis=1)


def optimize(measured, k):
    history = []

    def objective(p):
        pred = response(Piecewise(by_slopes(p)), len(measured))
        residual = pred - measured
        history.append(np.r_[p, pred.ravel(), rms(residual)])
        return residual.ravel()

    result = least_squares(
        objective,
        np.full(2 * k, 3.0),
        bounds=(2, 20),
        max_nfev=100,
        ftol=1e-12,
        gtol=1e-13,
        xtol=1e-12,
    )
    history.append(
        np.r_[result.x, (measured + result.fun.reshape(measured.shape)).ravel(), rms(result.fun)]
    )
    return (
        by_slopes(result.x),
        dict(
            calls=len(history) - 1, status=result.status, success=result.success, nfev=result.nfev
        ),
        np.stack(history),
    )


def run():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    data = []
    input_files = {}
    for law, field in LAWS.items():
        targets = {}
        clean = pulses(32, law)
        grid = np.linspace(-1, 1, 16385)
        for rate in (8, 64, 128):
            path = DEST / "raw" / f"{law}_{rate}.npz"
            input_files[path.name] = file_hash(path)
            with np.load(path) as f:
                x, v, y = f["x"], f["speed"], f["y"]
            targets[rate] = (x, (v, kernel(x[..., 2], v), y))
        for draw in range(-1, 13):
            noise = 0 if draw < 0 else 1e-5
            measured = clean if not noise else clean + noise * perturb(clean.shape, 5, draw)
            print(law, draw, flush=True)
            for method in ("direct", "fit"):
                for k in (8, 32):
                    log = dict(measured=measured)
                    t = time.perf_counter()
                    if method == "direct":
                        cell, _, est = fit(measured[:: (32 // k)])
                        values = est["field"]
                        status = {}
                    else:
                        values, status, log["trace"] = optimize(measured, k)
                        cell = Piecewise(values)
                    elapsed = time.perf_counter() - t
                    log["field"] = values
                    log["fitted"] = response(cell, len(clean))
                    calibration = rms(log["fitted"] - measured)
                    dist = np.max(
                        abs(np.interp(grid, np.linspace(-1, 1, 2 * k + 1), values) - field(grid))
                    )
                    for rate, (x, target) in targets.items():
                        stats, paths = score(x, target, speeds(cell, x, C))
                        data.append(
                            dict(
                                law=law,
                                method=method,
                                k=k,
                                noise=noise,
                                draw=draw,
                                rate=rate,
                                fit_seconds=elapsed,
                                calibration=calibration,
                                field_error=dist,
                                **stats,
                                **status,
                            )
                        )
                        log.update({f"q{rate}_{s}": v for s, v in paths.items()})
                    np.savez_compressed(raw / f"{law}_{draw}_{method}_{k}.npz", **log)
    assert len(data) == 4 * 14 * 4 * 3
    write_csv(OUT / "scores.csv", data)
    write_json(
        OUT / "manifest.json",
        dict(
            upstream_pulses=file_hash(DEST / "manifest.json"),
            input_files=input_files,
            sources={
                f: file_hash(ROOT / f)
                for f in ["notes/pulse_fit.md", "scripts/pulse_fit.py", "scripts/pulse_scores.py"]
            },
            files={
                str(p.relative_to(OUT)): file_hash(p) for p in sorted(OUT.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
