"""Evaluate recovery at equal budgets with uniform and graded quadratic panels."""

import time

import numpy as np

from graded import Clock, amplitudes
from pulses import speeds
from pulses.systems import C, H, LAWS, solve, truth
from scripts.compare import write_csv
from scripts.pulse_scores import DEST, RATES, histories, perturb, score
from src.pilot import ROOT
from study.run import file_hash, write_json
from volume import flux
from volume.diagnostics import kernel

OUT = ROOT / "results/local/graded_recovery"


def ripple(r):
    return 3.5 * r + 0.4 * r * r * np.sin(2 * np.log(np.maximum(np.abs(r), np.finfo(float).tiny)))


def system(x, law):
    if law in LAWS:
        return truth(x, law)
    if law != "ripple":
        raise ValueError(law)
    u, _, dt = x.transpose(2, 1, 0)
    z = np.zeros(len(x))
    result = []
    for value, t in zip(u, dt, strict=True):
        assert (t == t[0]).all()
        end, mean = solve(value - z, t[0], ripple)
        result.append(1 + C * (value - mean))
        z = value - end
    return np.stack(result, 1)


def measure(law, m, graded, exponent, draw):
    k = amplitudes(m, graded=graded)
    data = np.zeros((len(k), 2, 3))
    data[:, 0, 0] = k
    data[:, :, 1:] = [1, H]
    clean = system(data, law)
    noise = 10.0 ** (-exponent) if exponent else 0
    observed = clean + noise * perturb(clean.shape, exponent, draw)
    model = Clock(observed, H, C, graded=graded)
    return model, dict(knots=k, clean=clean, observed=observed, F=model.f, q=model.q)


def run():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, errors, input_files = [], [], {}
    small = np.geomspace(1e-7, 1, 2049)
    r = np.unique(np.r_[small, -small, np.linspace(-1, 1, 16385)])
    data = {str(rate): histories(rate) for rate in RATES}
    data["held"] = data["8"].repeat(16, 1)
    data["held"][:, :, 2] /= 16
    for law, field in {**LAWS, "ripple": ripple}.items():
        targets = {}
        for part, x in data.items():
            if law in LAWS:
                path = DEST / "raw" / f"{law}_{part}.npz"
                input_files[path.name] = file_hash(path)
                with np.load(path) as f:
                    np.testing.assert_array_equal(f["x"], x)
                    v, y = f["speed"], f["y"]
                np.testing.assert_array_equal(y, flux(x, v))
            else:
                v = system(x, law)
                y = flux(x, v)
                np.savez_compressed(raw / f"{law}_{part}.npz", x=x, speed=v, y=y)
            targets[part] = v, kernel(x[..., 2], v), y
        np.testing.assert_allclose(
            targets["held"][2].reshape(32, 24, 16).mean(2), targets["8"][2], atol=2e-10, rtol=0
        )
        probe = {
            k: np.stack(solve(r, dt, field))
            for k, dt in (("unit", H), ("short", H / 4), ("long", 1))
        }
        np.savez_compressed(raw / f"reference_{law}.npz", r=r, field=field(r), **probe)
        settings = [(m, 0, 0) for m in (2, 4, 8, 16, 32, 64)]
        settings.extend((m, n, d) for m, n in ((32, 7), (8, 5), (2, 3)) for d in range(13))
        for m, exponent, draw in settings:
            if draw == 0:
                print(law, m, exponent, flush=True)
            for graded in (False, True):
                tags = dict(
                    law=law, panels=m, probes=4 * m + 1, graded=graded, exponent=exponent, draw=draw
                )
                model, trace = measure(law, m, graded, exponent, draw)
                trace["field"] = model.field(r)
                field_error = np.max(abs(trace["field"] - field(r)))
                if not exponent:
                    fine = Clock(trace["observed"], H, C, graded=graded, order=32)
                    for part, dt in (("unit", H), ("short", H / 4), ("long", 1)):
                        est = trace["one_" + part] = np.stack(model.step(r, dt))
                        extra = np.stack(fine.step(r[::11], dt))
                        check = np.max(abs(extra - est[:, ::11]))
                        assert check < 2e-11
                        end, mean = abs(est - probe[part]).max(1)
                        errors.append(
                            dict(
                                **tags,
                                dt=dt,
                                field_error=field_error,
                                endpoint=end,
                                mean=mean,
                                quadrature=check,
                            )
                        )
                previous = None
                for part in ("64",) if exponent else data:
                    x = data[part]
                    start = time.perf_counter()
                    v = speeds(model, x, C)
                    elapsed = time.perf_counter() - start
                    result, output = score(
                        x, targets[part], v, previous if part == "held" else None
                    )
                    if part == "8":
                        previous = output["forecast"], targets[part][2]
                    if part == "held":
                        assert result["drift"] < 1e-8
                    trace.update({part + "_" + k: t for k, t in output.items()})
                    rows.append(
                        dict(**tags, split=part, field_error=field_error, seconds=elapsed, **result)
                    )
                np.savez_compressed(raw / f"{law}_{m}_{graded}_{exponent}_{draw}.npz", **trace)
    write_csv(OUT / "scores.csv", rows)
    write_csv(OUT / "errors.csv", errors)
    write_json(
        OUT / "manifest.json",
        dict(
            upstream_pulses=file_hash(DEST / "manifest.json"),
            input_files=input_files,
            sources={
                s: file_hash(ROOT / s)
                for s in (
                    "scripts/graded_scores.py",
                    "graded/__init__.py",
                    "scripts/pulse_scores.py",
                    "scripts/volume_scores.py",
                    "volume/diagnostics.py",
                    "volume/__init__.py",
                    "pulses/__init__.py",
                    "pulses/systems.py",
                    "notes/graded_protocol.md",
                    "notes/graded_pulses.md",
                )
            },
            files={
                str(p.relative_to(OUT)): file_hash(p) for p in sorted(OUT.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
