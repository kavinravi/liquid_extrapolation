"""Fixed-cadence active calibration with no trajectory resets."""

import numpy as np
from scipy.interpolate import CubicSpline

from graded import Clock
from pulses import speeds
from pulses.systems import C, H, LAWS, solve
from scripts.compare import write_csv
from scripts.graded_scores import ripple, system
from scripts.pulse_scores import DEST, histories, perturb, score
from single_record import calibrate, design
from src.pilot import ROOT
from study.run import file_hash, write_json
from volume import flux
from volume.diagnostics import kernel

OUT = ROOT / "results/local/single_record"


def simulator(field):
    grid = 2 * np.linspace(0, 1, 8193) ** 2
    x = np.r_[-grid[:0:-1], grid]
    table = CubicSpline(x, np.column_stack(solve(x, H, field)), extrapolate=False)
    q = np.random.default_rng(973207).uniform(-2, 2, 8193)
    truth = np.column_stack(solve(q, H, field))
    error = np.max(abs(table(q) - truth))
    if not error < 5e-11:
        raise ArithmeticError(f"Bad calibration simulator {error}")
    return table, error


def record(step, noise, gain, panels, epsilon, method):
    n = design(panels, epsilon, method)[-1]
    u, z, clean = np.empty((3, n))
    i = 0
    state = 0.0
    volume = 0.0

    def read(drive):
        nonlocal i, state, volume
        u[i], z[i] = drive, state
        end, mean = step(drive - state)
        state = drive - end
        speed = 1 + gain * (drive - mean)
        clean[i] = speed if volume >= 1 else max(0.0, volume + H * speed - 1) / H
        volume += H * speed
        i += 1
        return clean[i - 1] + noise[i - 1]

    trace = calibrate(read, panels, epsilon, method)
    assert i == n and len(noise) >= n
    trace.update(u=u, z=z, clean=clean, observed=clean + noise[:n])
    return trace


def affordable(method, budget, epsilon):
    def fits(n):
        return design(n, epsilon, method)[-1] <= budget

    low, high = 1, 2
    if not fits(low):
        raise ValueError("Not enough commands")
    while fits(high):
        low, high = high, high * 2
    while high > low + 1:
        mid = (high + low) // 2
        if fits(mid):
            low = mid
        else:
            high = mid
    return low


def evaluate(trace, x, target, r, truth):
    gain = trace["gain"]
    offset = trace["z"][trace["starts"]] - np.asarray(trace["offsets"])[:, 1]
    stats = dict(n=len(trace["u"]), gain=gain, gain_error=abs(gain - C), offset=np.max(abs(offset)))
    try:
        model = Clock(trace["pairs"], H, gain)
        trace.update(f=model.f, q=model.q)
        trace["one"] = np.stack(model.step(r, H))
        endpoint, mean = np.max(abs(truth - trace["one"]), 1)
        stats.update(endpoint=endpoint, mean=mean)
        values, history = score(x, target, speeds(model, x, gain))
        trace.update(history)
        stats.update(values)
    except (ValueError, ArithmeticError) as e:
        return dict(**stats, status=str(e))
    return dict(**stats, status="ok")


def run():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, inputs = [], {}
    r = np.linspace(-1, 1, 4097)
    x = histories(64)
    for law, field in {**LAWS, "ripple": ripple}.items():
        step, err = simulator(field)
        if law in LAWS:
            p = DEST / "raw" / f"{law}_64.npz"
            inputs[p.name] = file_hash(p)
            with np.load(p) as data:
                np.testing.assert_array_equal(x, data["x"])
                v, y = data["speed"], data["y"]
        else:
            v = system(x, law)
            y = flux(x, v)
        np.testing.assert_array_equal(flux(x, v), y)
        target = v, kernel(x[..., 2], v), y
        truth = np.stack(solve(r, H, field))
        np.savez_compressed(raw / f"{law}.npz", x=x, speed=v, y=y, r=r, reference=truth)
        settings = [(2**i, 0, 0) for i in range(1, 9)]
        settings.extend((m, e, d) for m, e in ((32, 7), (8, 5), (2, 3)) for d in range(13))
        for m, e, d in settings:
            eps = 10.0**-e if e else 0.0
            budget = design(m, eps, "hold")[-1]
            noise = eps * perturb((budget,), e, d)
            if d == 0:
                print(law, m, e, budget, flush=True)
            for method in ("hold", "coarse", "wash", "half"):
                panels = m if method in ("coarse", "hold") else affordable(method, budget, eps)
                trace = record(step, noise, C, panels, eps, method)
                values = evaluate(trace, x, target, r, truth)
                rows.append(
                    dict(
                        law=law,
                        panels=panels,
                        reference=m,
                        budget=budget,
                        method=method,
                        exponent=e,
                        draw=d,
                        simulation=err,
                        **values,
                    )
                )
                np.savez_compressed(raw / f"{law}_{m}_{e}_{d}_{method}.npz", **trace)
    write_csv(OUT / "scores.csv", rows)
    sources = (
        "single_record/__init__.py",
        "scripts/record_scores.py",
        "scripts/graded_scores.py",
        "scripts/pulse_scores.py",
        "scripts/volume_scores.py",
        "graded/__init__.py",
        "pulses/__init__.py",
        "pulses/systems.py",
        "volume/diagnostics.py",
        "volume/__init__.py",
        "notes/single_record.md",
        "notes/single_record_protocol.md",
    )
    write_json(
        OUT / "manifest.json",
        dict(
            upstream_pulses=file_hash(DEST / "manifest.json"),
            input_files=inputs,
            sources={p: file_hash(ROOT / p) for p in sources},
            files={
                str(p.relative_to(OUT)): file_hash(p) for p in sorted(OUT.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run()
