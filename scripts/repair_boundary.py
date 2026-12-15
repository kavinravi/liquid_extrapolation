"""A two-pulse counterexample for each fixed number of repaired rounds."""

import math
import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def coefficients(rounds):
    """Sum one period acting on the discounted sum of all incoming power coefficients."""
    phi = (1 + mp.sqrt(5)) / 2
    alpha = mp.pi / 8
    ga = mp.pi * mp.cos(alpha)

    def period(p):
        p = mp.matrix(p)
        h = mp.zeros(rounds, 1)
        a, b = 3, 5
        for j in range(1, 13):
            c, s = mp.cos_sin((3 - 2 * a) * alpha)
            for r in range(1 if j % 2 else 2, rounds + 1, 2):
                h[r - 1] += phi ** (2 - j) * ga * s * p[r - 1] / mp.sqrt(5)
                p[r] += 2 * ga * c * p[r - 1]
            a, b = b, (a + b) % 8
        assert (a, b) == (3, 5)
        return p, h

    init = mp.zeros(rounds + 1, 1)
    init[0] = 2 * mp.cos(2 * alpha)
    matrix = mp.eye(rounds + 1)
    for j in range(rounds + 1):
        matrix[:, j] -= phi ** (-12) * period(mp.eye(rounds + 1)[:, j])[0]
    fixed = mp.lu_solve(matrix, init)
    return list(period(fixed)[1])


def series(rounds, steps):
    phi = (1 + mp.sqrt(5)) / 2
    alpha = mp.pi / 8
    ga = mp.pi * mp.cos(alpha)
    p = mp.zeros(rounds + 1, 2)
    p[0, 0] = 2 * mp.cos(2 * alpha)
    f, h = 3, 5
    result = mp.zeros(rounds, 1)
    for j in range(1, steps + 1):
        i = j % 2
        c, s = mp.cos_sin(((3 - 2 * f) % 16) * alpha)
        for r in range(1, rounds + 1):
            v = ga * p[r - 1, 1 - i]
            result[r - 1] += phi ** (2 - j) * s * v / mp.sqrt(5)
            p[r, i] += 2 * c * v
        f, h = h, h + f
    return list(result)


def labels(m):
    return [0, 0] + [j % 2 for j in range(1, m + 1)]


def initial(theta, d, m):
    q = [mp.mpf(1), mp.mpf(1), mp.mpf(0)]
    a = [theta, mp.pi / 8]
    values = [(mp.expj(a[0]), mp.expj(a[1]), 0, *a)]
    for j, i in enumerate(labels(m)):
        if j < 2:
            change = d * d * (q[2] - q[i])
            q[i] += change
            q[2] -= change
        a[i] += a[1 - i]
        values.append((mp.sqrt(q[0]) * mp.expj(a[0]), mp.sqrt(q[1]) * mp.expj(a[1]), 0, *a))
    return values


def trajectory(theta, d, m, prior=None, repair=False):
    """Run raw complex rotations. Independently carry real lifts of the two angles."""
    a = [theta, mp.pi / 8]
    z = [mp.expj(a[0]), mp.expj(a[1])]
    w = mp.mpc(0)
    u = [mp.mpc(1), mp.mpc(1)]
    values = [(*z, w, *a)]
    peak = mp.mpf(0)
    t = mp.acos(d)
    for j, i in enumerate(labels(m)):
        h = 1 - i
        f = z[h] if prior is None else prior[j][h]
        r = abs(f)
        v = f / r
        c, s = mp.cos_sin((t if j < 2 else mp.pi / 2) * r * (1 + r * r) / 2)
        old = z[i]
        z[i], w = s * v * old - c * w, c * old + s * mp.conj(v) * w
        injection = mp.arg(z[i] * mp.conj(v * old))
        if repair:
            # A product of phases implements exactly the same correction modulo one turn.
            extra = u[i] * u[h] * z[h] * mp.conj(v)
            u[i] = extra / abs(extra)
        other = a[h] if repair or prior is None else prior[j][h + 3]
        a[i] += other + injection
        peak = max(peak, abs(abs(z[0]) ** 2 + abs(z[1]) ** 2 + abs(w) ** 2 - 2))
        values.append((z[0] * u[0], z[1] * u[1], w, *a))
    return values, peak


def shoot(d, m):
    slope = int(mp.fibonacci(m + 2))
    theta = mp.mpf(0)
    log = []
    for _ in range(30):
        result, peak = trajectory(theta, d, m)
        y = result[-1]
        delta = mp.arg(y[0] * y[1])
        if log:
            jump = mp.arg(mp.expj(delta - log[-1][1]))
            slope = jump / (theta - log[-1][0])
        log.append((theta, delta))
        if abs(delta) < mp.mpf("1e-40"):
            return theta, log, result, peak
        theta -= delta / slope
    raise ArithmeticError(f"Could not set terminal phase to zero at m={m}")


def serialize(values):
    def row(state):
        z, v, w, p, q = state
        return [
            mp.nstr(t, mp.mp.dps) for t in (z.real, z.imag, v.real, v.imag, w.real, w.imag, p, q)
        ]

    return np.array([row(r) for r in values], dtype="S")


def sensor(x):
    return mp.re(x[0] * x[1])


def compute(m, r, coefficient):
    phi = (1 + mp.sqrt(5)) / 2
    d = mp.root(mp.pi / (abs(coefficient) * phi**m), r + 2)
    theta, log, true, peak = shoot(d, m)
    truth = sensor(true[-1])
    tags = dict(
        m=m,
        n=m + 2,
        rounds=r,
        dps=mp.mp.dps,
        d=mp.nstr(d, mp.mp.dps),
        theta=mp.nstr(theta, mp.mp.dps),
        shoots=len(log),
        truth=float(truth),
    )
    raw = dict(
        truth=serialize(true),
        shoot=np.array([[mp.nstr(x, mp.mp.dps) for x in pair] for pair in log], dtype="S"),
    )
    start = initial(theta, d, m)
    raw["initial"] = serialize(start)
    rows = []
    for repair in (True, False):
        prior = start
        step = 2 if repair else 1
        key = "repair" if repair else "ordinary"
        for depth in range(1, 2 * (r + 1) // step + 1):
            prior, p = trajectory(theta, d, m, prior, repair)
            peak = max(peak, p)
            head = min(depth + 2, m + 3)
            gap = max(
                abs(a - b)
                for i in range(head)
                for a, b in zip(prior[i][:3], true[i][:3], strict=True)
            )
            assert gap < mp.mpf("1e-48")
            raw[key + str(depth)] = serialize(prior)
            f = prior[-1]
            predicted = sensor(f)
            phase = f[3] + f[4] - true[-1][3] - true[-1][4]
            ratio = f[0] * f[1] * mp.conj(true[-1][0] * true[-1][1])
            assert abs(mp.expj(phase) - ratio / abs(ratio)) < mp.mpf("1e-48")
            rows.append(
                tags
                | dict(
                    method=key,
                    depth=depth,
                    scans=depth * step,
                    prediction=float(predicted),
                    error=float(abs(predicted - truth)),
                    phase=float(phase),
                    prefix=float(gap),
                    energy=float(p),
                )
            )
    assert peak < mp.mpf("1e-48")
    pivot, extra, base = rows[r - 1], rows[r], rows[-3]
    assert base["scans"] == pivot["scans"] == 2 * r
    return (
        tags
        | dict(
            error=pivot["error"],
            next=extra["error"],
            ordinary=base["error"],
            peak=float(peak),
            predicted=float(mp.sign(coefficient) * mp.pi),
            phase=pivot["phase"],
        ),
        rows,
        raw,
    )


def run():
    raw = ROOT / "results/local/repair_boundary/raw"
    dest = OUT / "repair_boundary"
    raw.mkdir(parents=True)
    dest.mkdir()
    rows, curve = [], []
    files = {}
    with mp.workdps(120):
        lead = coefficients(8)
        direct = series(8, 768)
        checks = [
            dict(r=i + 1, L=mp.nstr(c, 110), truncated=mp.nstr(s, 110), gap=float(abs(c - s)))
            for i, (c, s) in enumerate(zip(lead, direct, strict=True))
        ]
        assert max(t["gap"] for t in checks) < 1e-95 and min(abs(a) for a in lead) > 1
    for m in (144, 240, 384, 576):
        for r in range(1, 9):
            reference = None
            for plus in (0, 48) if r == 8 else (0,):
                with mp.workdps(91 + math.ceil(0.21 * m) + plus):
                    coef = coefficients(8)[r - 1]
                    result, depth, values = compute(m, r, coef)
                    if reference is not None:
                        for a, b in zip(reference, depth, strict=True):
                            assert abs(a["prediction"] - b["prediction"]) < 1.0e-12
                    else:
                        reference = depth
                    rows.append(result)
                    curve.extend(depth)
                    name = f"{m}-{r}-{plus}.npz"
                    np.savez_compressed(raw / name, **values)
                    files["raw/" + name] = file_hash(raw / name)
                    print(m, r, plus, result["error"], result["next"], result["phase"], flush=True)
    for name, block in (("summary.csv", rows), ("curve.csv", curve), ("constants.csv", checks)):
        write_csv(dest / name, block)
        files[name] = file_hash(dest / name)
    sources = {
        k: file_hash(ROOT / k) for k in ("scripts/repair_boundary.py", "notes/phase_repair_test.md")
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))


if __name__ == "__main__":
    run()
