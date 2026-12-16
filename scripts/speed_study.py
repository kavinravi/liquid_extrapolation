"""Forecast held and switched motions with one fixed, unseen speed per system."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from harness.storage import require
from scripts import speed_forecast as s
from scripts.endpoint_study import Archive
from src.pilot import ROOT

DURATIONS = (1, 4, 16, 64)
ORDERS = (1, 2, 4, 8, 16, 32)
HEADS = ("fixed", "lift", "weighted")


def scores(p, mean, actual, start):
    floor, excess = s.risks(p, mean)
    y = (np.exp(1j * start) * p).real
    return dict(
        floor=floor.mean(),
        excess=excess.mean(),
        risk=(floor + excess).mean(),
        observed=np.mean((y - actual) ** 2),
    )


def calibrate(seed, arch):
    law = s.systems(seed)
    train, held = (s.generate(seed, n, k, split) for n, k, split in ((1024, law, 0), (256, law, 1)))
    tic = perf_counter()
    sensor, q, trace = s.fit(train)
    fit_s = perf_counter() - tic
    p, errors, ok = s.held(held, sensor, q)
    x, y = np.random.default_rng([53831, seed]).uniform(0, 2 * np.pi, (2, 256))
    arch.save("fit", train=train, held=held, predictions=p, x=x, y=y, law=np.array(law), **trace)
    return (
        law,
        x,
        y,
        sensor,
        q,
        dict(
            seed=seed,
            fit_s=fit_s,
            id_a=errors[0],
            id_b=errors[1],
            id_ok=ok,
            sensor_error=abs(law[0] - sensor),
            shear_error=abs(law[1] - q),
        ),
    )


def compare(y, sensor, q, a, b, n):
    d, w, L, mass = s.design(n, 512)
    tic = perf_counter()
    z = b * s.features(y, q, a, d)
    ready = perf_counter()
    values = sensor * np.exp(1j * z)
    fixed = values @ w
    mid = perf_counter()
    lift = sensor * (np.exp(1j * (z @ L.T)) @ mass)
    stop = perf_counter()
    weights, info = s.optimal(q, a, b, d)
    weighted = values @ weights
    done = perf_counter()
    _, _, L2, mass2 = s.design(n, 1024)
    check = sensor * (np.exp(1j * (z[:16] @ L2.T)) @ mass2)
    pred = dict(fixed=fixed, lift=lift, weighted=weighted)
    timing = dict(fixed=mid - ready, lift=stop - mid, weighted=done - stop + mid - ready)
    trace = pred | dict(z=z, weights=weights, check=check, **info)
    meta = dict(
        bank_s=ready - tic,
        quadrature=np.abs(lift[:16] - check).max(),
        rank=info["rank"],
        l1=np.abs(weights).sum(),
    )
    return pred, timing, trace, meta


def run(seed, replay, name="speed_pilot", protocol=None):
    arch = Archive(name, replay)
    law, x, y, sensor, q, cal = calibrate(seed, arch)
    g, v, speed = law
    rows = []
    for a, b in product(DURATIONS, repeat=2):
        actual = (g * np.exp(1j * (x + b * (v * np.exp(1j * (y + a * speed))).real))).real
        mean = s.spectral(y, g, v, a, b)
        start = perf_counter()
        spectral = s.spectral(y, sensor, q, a, b)
        timing = perf_counter() - start
        arch.save(f"truth_{a}_{b}", target=actual, mean=mean, spectral=spectral)
        key = dict(seed=seed, a=a, b=b, id_ok=cal["id_ok"])
        for method, p in (("spectral", spectral), ("zero", np.zeros_like(mean))):
            rows.append(
                key
                | dict(states=0, method=method, decode_s=timing if method == "spectral" else 0)
                | scores(p, mean, actual, x)
            )
        for n in ORDERS:
            pred, times, trace, meta = compare(y, sensor, q, a, b, n)
            arch.save(f"bank_{a}_{b}_{n}", **trace)
            for label, p in pred.items():
                rows.append(
                    key
                    | meta
                    | dict(states=2 * n, method=label, decode_s=times[label])
                    | scores(p, mean, actual, x)
                )
    require(
        len(rows) == 320
        and all(np.isfinite(r["risk"]) and np.isfinite(r["observed"]) for r in rows),
        "Invalid outcomes",
    )
    sources = [
        Path(__file__),
        Path(s.__file__),
        Path(s.decoder.__file__),
        Path(s.decoder.readout_paths.__file__),
        ROOT / "notes/speed_pilot.md",
    ]
    if protocol:
        sources += [ROOT / f"notes/{protocol}.md", ROOT / f"scripts/{protocol}.py"]
    arch.finish(dict(scores=rows, fit=[cal]), sources, seed=seed)
    print(seed, len(rows), cal["id_ok"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(53991, parser.parse_args().replay)
