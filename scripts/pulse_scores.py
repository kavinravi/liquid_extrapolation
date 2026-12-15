"""Evaluate the single-cadence inverse problem in notes/two_pulse_protocol.md."""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from pulses import Piecewise, Quadratic, bounds, identify, speeds
from pulses.systems import C, H, LAWS, pulses, truth
from scripts.compare import write_csv
from scripts.volume_scores import conditional, rms
from src.pilot import ROOT
from study.run import file_hash, write_json
from volume import flux, reference
from volume.diagnostics import kernel

RATES = (8, 16, 32, 64, 128)
KNOTS = (4, 8, 16, 32, 64, 128, 256, 512)
LIMITS = (2, 20, 36)
DEST = ROOT / "results/local/pulse_recovery"


def histories(rate):
    rng = np.random.default_rng([959337, rate])
    x = np.empty((32, 3 * rate, 3))
    x[..., 0] = rng.uniform(-0.5, 0.5, x.shape[:2])
    x[..., 1] = rng.choice([-1, 1], x.shape[:2])
    x[..., 2] = 1 / rate
    return x


def perturb(shape, exponent, draw):
    if draw == 0:
        return (-1.0) ** np.indices(shape).sum(0)
    return np.random.default_rng([959347, exponent, draw]).uniform(-1, 1, shape)


def parametric(y, kind):
    x = np.zeros((*y.shape, 3))
    x[:, 0, 0] = np.linspace(-1, 1, len(y))
    x[..., 1:] = [1, H]
    trace = []

    def residual(p):
        diff = reference(x, kind, p[0], C, p[1] if len(p) > 1 else 0) - y
        trace.append([*p, rms(diff)])
        return diff.ravel()

    n = 1 if kind == "linear" else 2
    t = time.perf_counter()
    a = least_squares(
        residual,
        [1.5, 1][:n],
        bounds=([0.5, 1e-7][:n], [7.5, 8][:n]),
        gtol=1e-13,
        ftol=1e-13,
        xtol=1e-13,
    )
    return dict(
        kind=kind,
        rate=a.x[0],
        strength=a.x[1] if n > 1 else 0,
        success=a.success,
        calls=len(trace),
        calibration=rms(a.fun),
        seconds=time.perf_counter() - t,
    ), np.array(trace)


def fit(y):
    r, g, f, q = identify(y, H, C, *LIMITS[:2])
    return Piecewise(g), Quadratic(r, f, q, H), dict(flux=y, grid=r, field=g, F=f, q=q)


def score(x, target, speed, same_input=None):
    actual, truth_matrix, y = target
    p = flux(x, speed)
    path = dict(forecast=p)
    stats = conditional(x, p, (actual, truth_matrix), speed, path, "case")
    stats.update(rmse=rms(p - y), speed_peak=np.max(np.abs(speed - actual)))
    if same_input is not None:
        coarse, original = same_input
        aggregated = p.reshape(*coarse.shape, 16).mean(-1)
        stats.update(drift=rms(aggregated - coarse), recombined=rms(aggregated - original))
    return stats, path


def run():
    raw = DEST / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    data = {str(r): histories(r) for r in RATES}
    held = data["8"].repeat(16, axis=1)
    held[..., 2] /= 16
    data["held"] = held
    rows, params = [], []
    dense = np.linspace(-1, 1, 16385)
    for law, field in LAWS.items():
        print(law, flush=True)
        targets = {}
        for part, x in data.items():
            speed = truth(x, law)
            y = flux(x, speed)
            targets[part] = (speed, kernel(x[..., 2], speed), y)
            np.savez_compressed(raw / f"{law}_{part}.npz", x=x, speed=speed, y=y)
        np.testing.assert_allclose(
            targets["held"][2].reshape(32, 24, 16).mean(-1), targets["8"][2], atol=2e-10, rtol=0
        )

        def measure(name, model, k, noise=0, draw=0, field_err=None):
            paths = {}
            coarse = None
            for part in ("64",) if noise else data.keys():
                x = data[part]
                t = time.perf_counter()
                if isinstance(model, dict):
                    v = reference(x, model["kind"], model["rate"], C, model["strength"])
                elif model is None:
                    v = targets[part][0] if name == "true" else np.ones(x.shape[:2])
                else:
                    v = speeds(model, x, C)
                dt = time.perf_counter() - t
                result, path = score(x, targets[part], v, coarse if part == "held" else None)
                if part == "8":
                    coarse = path["forecast"], targets["8"][2]
                if name == "recovered":
                    maximum = bounds(k, noise, H, C, *LIMITS, float(x[0, 0, -1]))
                    observed = (field_err, result["speed_peak"], result["worst"])
                    if any(a > b + 1e-8 for a, b in zip(observed, maximum, strict=True)):
                        raise ValueError(f"Bound violation {observed} {maximum}")
                    result.update(
                        field_bound=maximum[0], speed_bound=maximum[1], flux_bound=maximum[2]
                    )
                rows.append(
                    dict(
                        law=law,
                        model=name,
                        k=k,
                        noise=noise,
                        draw=draw,
                        split=part,
                        seconds=dt,
                        field_error=field_err,
                        **result,
                    )
                )
                paths.update({f"{part}_{key}": v for key, v in path.items()})
            np.savez_compressed(raw / f"{law}_{name}_{k}_{noise}_{draw}.npz", **paths)

        for k in KNOTS:
            model, bridge, est = fit(pulses(k, law))
            r = est["grid"]
            exact = field(r)
            np.savez_compressed(raw / f"{law}_{k}_calibration.npz", **est, exact=exact)
            err = np.max(np.abs(np.interp(dense, r, est["field"]) - field(dense)))
            measure("recovered", model, k, field_err=err)
            measure("quadratic", bridge, k)
            measure(
                "sampled",
                Piecewise(exact),
                k,
                field_err=np.max(np.abs(np.interp(dense, r, exact) - field(dense))),
            )
        measure("true", None, 0)
        measure("unit", None, 0)
        fits = {}
        for kind in ("linear", "abs", "cubic"):
            p, trace = parametric(pulses(32, law), kind)
            fits[kind] = p
            measure("fit_" + kind, p, 32)
            np.save(raw / f"{law}_solver_{kind}.npy", trace)
        choice = min(fits, key=lambda key: fits[key]["calibration"])
        params.extend(dict(law=law, chosen=kind == choice, **p) for kind, p in fits.items())
        for exponent in (7, 5, 3):
            noise = 10.0 ** (-exponent)
            for k in (2 ** round(exponent * np.log2(10) / 3), 512):
                clean = pulses(k, law)
                for draw in range(13):
                    measured = clean + noise * perturb(clean.shape, exponent, draw)
                    model, _, est = fit(measured)
                    err = np.max(np.abs(np.interp(dense, est["grid"], est["field"]) - field(dense)))
                    np.savez_compressed(raw / f"{law}_{k}_{noise}_{draw}_calibration.npz", **est)
                    measure("recovered", model, k, noise, draw, err)
    assert len(rows) == 4 * (29 * 6 + 3 * 2 * 13) and len(params) == 12
    write_csv(DEST / "scores.csv", rows)
    write_csv(DEST / "solvers.csv", params)
    sources = [
        "pulses/__init__.py",
        "pulses/systems.py",
        "volume/__init__.py",
        "volume/diagnostics.py",
        "scripts/volume_scores.py",
        "notes/two_pulse_protocol.md",
        str(Path(__file__).relative_to(ROOT)),
    ]
    write_json(
        DEST / "manifest.json",
        dict(
            sources={p: file_hash(ROOT / p) for p in sources},
            files={
                str(p.relative_to(DEST)): file_hash(p)
                for p in sorted(DEST.rglob("*"))
                if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
