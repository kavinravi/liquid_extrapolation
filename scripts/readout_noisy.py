"""Vary terminal command duration and the count of switched records at fixed scalar budget."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr

import readouts as r
from harness.storage import require
from scripts import readout_suffix as s
from scripts.endpoint_study import Archive
from src.pilot import ROOT
from study.run import configure

SIZE = 4096
NOISE = 0.25
DURATIONS = (1 / 32, 1 / 8, 1 / 2)
COUNTS = (4, 16, 64, 256, 1024, 2048)
RHO = (0.0, 1 / 512, 1 / 128, 1 / 32, 1 / 8)
BINARY = ("moment", "profile", "soft", "half", "oracle", "bayes")
REAL = ("moment", "profile", "rounded", "oracle")
PILOT = "readout_noisy"


def designs():
    yield 0.0, 0
    for b in DURATIONS:
        for m in COUNTS:
            yield b, m


def law(seed, rho, binary, sign):
    v, q, g = r.system(seed, "fullp")
    v[0, 1] = sign * (1.0 if binary else v[0, 1])
    g[1] *= rho / 0.8
    return v, q, g


def known(params):
    v, q, g = params
    psi = np.arctan2(g[0, 1], g[0, 0]) / r.TAU
    return np.r_[v[0, 0], psi, v[1], q[1, 0]], g[1], v[0, 1]


def sample(seed):
    rng = np.random.default_rng([52009, seed])
    a, b = rng.random((2, 3, SIZE))
    a[2] += 1
    b[2] += 1
    eps = rng.normal(scale=NOISE, size=(2, SIZE))
    query = r.generate(seed, "switch", 512)
    x, y, cmd, _, t = query[:, 0].T.astype(float)
    return a, b, eps, query, (x, y, 2 * t, cmd)


def after(data, j, param):
    x, y, t = data
    return r.step(np.column_stack((x, y)), np.full(len(t), j), t, *param[:2])


def measurements(a, b, eps, params):
    ob = r.observe(after(b, 1, params), params[2]) + eps[1]
    baseline = r.observe(after(a, 0, params), params[2]) + eps[0]
    x, y, t = a[:, : SIZE // 2]
    tables = {}
    for duration in DURATIONS:
        z = after((x, y, t - duration), 0, params)
        q = after((*z.T, np.full(len(t), duration)), 1, params)
        tables[duration] = r.observe(q, params[2]) + eps[0, : len(t)]
    return ob, baseline, tables


def choose(a, baseline, tables, b, m):
    z = baseline.copy()
    v = np.zeros_like(z)
    if m:
        v[:m] = b
        z[:m] = tables[b][:m]
    return *a, v, z


def compare(data, test, binary, param, oracle, coef):
    trace = s.moments(*data)
    d = s.clip_speed(s.moment_speed(trace), binary)
    moment = s.profiles(data, [d], param)[0]
    fitted, grid = s.fit(data, binary, param)
    control, fixed = s.fit(data, binary, oracle, coef)
    traces = dict(moments=trace, moment=moment, search=grid, known=fixed)
    output = {}
    for name, estimate, par in (
        ("moment", moment, param),
        ("profile", fitted, param),
        ("oracle", control, oracle),
    ):
        output[name] = estimate[0], s.predict(test, estimate[0], par, estimate[1:3])
    if binary:
        for name, path, par in (("soft", grid, param), ("bayes", fixed, oracle)):
            prediction, p = s.sign_average(test, par, path, NOISE)
            output[name] = 2 * p - 1, prediction
        output["half"] = 0.0, np.mean([s.predict(test, h[0], param, h[1:3]) for h in grid], axis=0)
    else:
        est = s.profiles(data, [np.sign(fitted[0])], param)[0]
        output["rounded"] = est[0], s.predict(test, est[0], param, est[1:3])
        traces["rounded"] = est
    return output, traces


def point(name, estimate, truth, d):
    speed, yhat = estimate
    err = (yhat - truth) ** 2
    require(np.isfinite(err).all() and np.isfinite(speed), "Unstable estimate")
    return dict(
        model=name,
        reported=speed,
        speed=(speed - d) ** 2,
        wrong=0.5 * (1 - np.sign(speed * d)),
        mse=np.mean(err),
        peak=np.max(err),
    )


def panel(arch, seed, idx, rho, binary, a, b, eps, query, test):
    keys = BINARY if binary else REAL
    tag = dict(seed=seed, rho=rho, binary=binary)
    rows, checks = [], []
    readings = {}
    pairs = {}
    for sign in (-1, 1):
        params = law(seed, rho, binary, sign)
        oracle, coef, d = known(params)
        answer = r.simulate(query, params)[1]
        np.testing.assert_allclose(s.predict(test, d, oracle, coef), answer, atol=3e-14, rtol=0)
        ob, base, tables = measurements(a, b, eps, params)
        require(np.array_equal(readings.setdefault("b", ob), ob), "B reveals the sign")
        tic = time.perf_counter()
        param, ca, cb = s.calibrate(np.vstack((a, base))[:, SIZE // 2 :], (*b, ob))
        calibration_s = time.perf_counter() - tic
        arrays = dict(
            oracle=oracle,
            coef=coef,
            d=d,
            answer=answer,
            B=ob,
            A=base,
            changed=np.stack(list(tables.values())),
            calibration_a=ca,
            calibration_b=cb,
        )
        trace = {}
        for h, m in designs():
            data = choose(a, base, tables, h, m)
            tic = time.perf_counter()
            results, steps = compare(data, test, binary, param, oracle, coef)
            elapsed = time.perf_counter() - tic
            common = tag | dict(
                sign=sign, d=d, duration=h, count=m, information=SIZE * rho**2 + m * h**2
            )
            for name in keys:
                rows.append(common | point(name, results[name], answer, d))
            steps["predictions"] = np.stack([results[name][1] for name in keys])
            steps["speeds"] = np.array([results[name][0] for name in keys])
            steps["timing"] = np.array([calibration_s, elapsed])
            if sign < 0:
                pairs[h, m] = (data[-1], answer, steps["predictions"], steps["speeds"])
            else:
                old, other, forecasts, speeds = pairs[h, m]
                size = np.linalg.norm(old - data[-1])
                if m == 0 and rho == 0:
                    np.testing.assert_array_equal(data[-1], old)
                    np.testing.assert_array_equal(steps["predictions"], forecasts)
                    np.testing.assert_array_equal(steps["speeds"], speeds)
                    if binary:
                        require(results["bayes"][0] == 0, "Oracle broke an exact tie")
                checks.append(
                    tag
                    | dict(
                        duration=h,
                        count=m,
                        information=common["information"],
                        kl=size**2 / (2 * NOISE**2),
                        sign_risk=ndtr(-size / (2 * NOISE)),
                        gap=np.mean(((answer - other) / 2) ** 2),
                    )
                )
            for k, q in steps.items():
                trace.setdefault(k, []).append(q)
        times = np.stack(trace.pop("timing"))
        for j, row in enumerate(rows[-len(keys) * len(times) :]):
            row.update(calibration_s=times[j // len(keys), 0], combined_s=times[j // len(keys), 1])
        arrays.update({k: np.stack(v) for k, v in trace.items()})
        arch.save(f"rho{idx}_{int(binary)}_{sign}", **arrays)
    return rows, checks


def run(name, seed, replay, protocol=None):
    configure()
    arch = Archive(name, replay)
    a, b, eps, query, test = sample(seed)
    arch.save("inputs", a=a, b=b, noise=eps, query=query, designs=np.array(list(designs())))
    rows, checks = [], []
    for i, rho in enumerate(RHO):
        for binary in (True, False):
            records, table = panel(arch, seed, i, rho, binary, a, b, eps, query, test)
            rows.extend(records)
            checks.extend(table)
        print(seed, rho, len(rows), flush=True)
    require(len(rows) == 1900 and len(checks) == 190, "Wrong design count")
    files = [
        Path(__file__),
        Path(r.__file__),
        Path(s.__file__),
        ROOT / "notes/readout_noisy.md",
        ROOT / "notes/readout_suffix.md",
    ]
    if protocol:
        files.append(ROOT / f"notes/{protocol}.md")
    arch.finish(
        dict(scores=rows, pairs=checks),
        files,
        seed=seed,
        binary=list(BINARY),
        continuous=list(REAL),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(PILOT, 51991, args.replay)
