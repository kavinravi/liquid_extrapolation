"""Orders of the complex Newton residuals on an exact three-command loop."""

import math

import mpmath as mp
import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def phi():
    return (1 + mp.sqrt(5)) / 2


def loop(m, t):
    delta = t * phi() ** (-m)
    alpha = (mp.pi - delta) / 3
    s = 1 / (2 * mp.cos(alpha))
    e = mp.sqrt(1 - s * s)
    v = mp.expj(alpha)
    z, w = mp.mpc(1), mp.mpc(0)
    for _ in range(3):
        z, w = s * v * z - e * w, e * z + s * mp.conj(v) * w
    assert max(abs(z + 1), abs(w), abs(z / v**3 - mp.expj(delta))) < mp.mpf("1e-60")
    return delta, alpha, e


def shift(a):
    """exp(-ia) minus 1, retaining both parts."""
    return mp.mpc(-2 * mp.sin(a / 2) ** 2, -mp.sin(a))


def reference(m, delta, rounds, project):
    """Relative error recurrence for diagnostics, including the product sensor."""
    p = [mp.mpc(0), mp.mpc(0)]
    a, b = 0, 1
    for _ in range(m):
        a, b = b, a + b
        p.append(shift(delta * b))
    for _ in range(rounds):
        q = [mp.mpc(0), mp.mpc(0)]
        for y, z in zip(p[:m], p[1 : m + 1], strict=True):
            q.append((1 + y) * q[-1] + (1 + z) * q[-2] - y * z)
        p = [shift(-mp.arg(1 + v)) for v in q] if project else q
        yield p, abs(p[-1] + p[-2] + p[-1] * p[-2])


def direct(m, delta, rounds, project):
    """Independent arithmetic on complex coordinates, without a reference path."""
    p = [mp.mpc(1), mp.expj(delta)] + [mp.mpc(1)] * m
    for _ in range(rounds):
        q = p[:2]
        for y, z in zip(p[:m], p[1 : m + 1], strict=True):
            q.append(z * q[-2] + y * q[-1] - y * z)
        p = [z / abs(z) for z in q] if project else q
        yield abs(p[-1] * p[-2] - mp.expj(delta * int(mp.fibonacci(m + 2))))


def constants(q, rounds):
    f = 1 / phi()
    c = phi() / mp.sqrt(5)
    d = 1
    for _ in range(rounds):
        a = f**d
        b = c * c * a**3 / (1 - a**2 - a**4)
        c = b if q == 2 else (a**4 + a**5) * (c * b + c**3 / 2) / (1 - a**3 - a**6)
        d *= q
        yield c * (1 + f**d)


def encode(seq):
    return np.array(
        [[[mp.nstr(z.real, 55), mp.nstr(z.imag, 55)] for z in row] for row in seq], dtype="S"
    )


def reduced(m, j):
    t = mp.mpf(2) ** -j
    delta, alpha, e = loop(m, t)
    scores = []
    data = {}
    for q in (2, 3):
        projected = q == 3
        prior = None
        if m in (24, 96) and j in (6, 16):
            with mp.workdps(750):
                d, _, _ = loop(m, t)
                prior = list(direct(m, d, 4, projected))
        results = []
        for r, ((residuals, error), coef) in enumerate(
            zip(reference(m, delta, 10, projected), constants(q, 10), strict=True), 1
        ):
            gap = ""
            assert all(z == 0 for z in residuals[: 2 * r + 2])
            assert error > 0
            if prior and r <= len(prior):
                gap = float(abs(error / prior[r - 1] - 1))
                assert gap < 1e-46
            scores.append(
                dict(
                    m=m,
                    j=j,
                    q=q,
                    r=r,
                    t=float(t),
                    e=mp.nstr(e, 52),
                    delta=mp.nstr(delta, 52),
                    log_error=mp.nstr(mp.log10(error), 36),
                    log_coefficient=mp.nstr(mp.log10(coef), 36),
                    log_ratio=mp.nstr(mp.log10(error / (t ** (q**r) * coef)), 36),
                    relative_gap=gap,
                )
            )
            results.append(residuals)
        data[str(q)] = encode(results)
    return scores, data


def full_case(m, t):
    delta, alpha, e = loop(m, t)
    start = (mp.mpc(1), mp.expj(alpha), mp.mpc(0))
    commands = [(0, mp.acos(e))] * 3 + [(1 - j % 2, mp.pi / 2) for j in range(m)]
    guess = [start]
    a = [mp.mpf(0), alpha]
    q = [mp.mpf(1), mp.mpf(1), mp.mpf(0)]
    for i, time in commands:
        mix = mp.cos(time) ** 2 * (q[2] - q[i])
        q[i] += mix
        q[2] -= mix
        a[i] += a[1 - i]
        guess.append((mp.sqrt(q[0]) * mp.expj(a[0]), mp.sqrt(q[1]) * mp.expj(a[1]), mp.mpc(0)))
    exact, _ = sweep(commands, guess, "truth")
    np.testing.assert_equal(len(exact), m + 4)
    assert abs(exact[3][2]) < mp.mpf("1e-64")
    product = exact[-1][0] * exact[-1][1]
    angle = sum(a) + delta * int(mp.fibonacci(m + 2))
    assert abs(product - mp.expj(angle)) < mp.mpf("1e-62")
    rows = []
    data = {"truth": encode(exact), "start": encode(guess)}
    for kind in ("ordinary", "repair", "newton", "normalized"):
        previous = guess
        step = 2 if kind == "repair" else 1
        for scans in range(step, 7, step):
            values, peak = sweep(commands, previous, kind)
            data[kind + str(scans)] = encode(values)
            good = len(values) == len(guess) and peak < mp.mpf("1e30")
            z = values[-1][0] * values[-1][1]
            rows.append(
                dict(
                    m=m,
                    t=float(t),
                    method=kind,
                    scans=scans,
                    e=mp.nstr(e, 65),
                    true=mp.nstr(product.real, 55),
                    prediction=mp.nstr(z.real, 55) if good else "",
                    gap=mp.nstr(abs(z - product), 40) if good else "",
                    peak=mp.nstr(peak, 21),
                    steps=len(values) - 1,
                    ok=good,
                )
            )
            if not good:
                break
            previous = values
    return rows, data


def sweep(commands, prior, method):
    """Full complex trajectory or direct action of the Fréchet derivative."""
    path = [prior[0]]
    z = list(prior[0])
    d = [mp.mpc(1), mp.mpc(1)]
    peak = mp.mpf(1)
    for k, (i, time) in enumerate(commands):
        j = 1 - i
        f = z[j] if method == "truth" else prior[k][j]
        r = abs(f)
        g = time * (1 + r * r) / 2
        c, s = mp.cos_sin(r * g)
        b = s / r
        if method in ("newton", "normalized"):
            x, w = prior[k][i], prior[k][2]
            dx, dy, dw = z[i] - x, z[j] - f, z[2] - w
            dp = 2 * mp.re(dy * mp.conj(f))
            dc = -b * (g + time * r * r) / 2 * dp
            db = (c * time / 2 + (c * g - b) / (2 * r * r)) * dp
            z[i] = b * f * (x + dx) - c * (w + dw) + (db * f + b * dy) * x - dc * w
            z[2] = c * (x + dx) + b * mp.conj(f) * (w + dw) + dc * x + mp.conj(db * f + b * dy) * w
        else:
            z[i], z[2] = b * f * z[i] - c * z[2], c * z[i] + b * mp.conj(f) * z[2]
            if method == "repair":
                u = d[i] * d[j] * z[j] * mp.conj(f)
                d[i] = u / abs(u)
        value = (d[0] * z[0], d[1] * z[1], z[2])
        path.append(value)
        peak = max(peak, *map(abs, value))
        if not mp.isfinite(peak) or peak >= mp.mpf("1e30"):
            return path, peak
    if method == "normalized":
        path = [
            tuple(v * mp.sqrt(2 / sum(abs(y) ** 2 for y in state)) for v in state) for state in path
        ]
    return path, peak


def run():
    raw = ROOT / "results/local/cartesian/raw"
    raw.mkdir(parents=True)
    dest = OUT / "cartesian"
    dest.mkdir()
    rows, complete = [], []
    files = {}

    def save(name, block):
        np.savez_compressed(raw / name, **block)
        files["raw/" + name] = file_hash(raw / name)

    for m in (24, 48, 96, 192, 384, 768):
        with mp.workdps(102 + math.ceil(0.21 * m)):
            for j in (6, 7, 8, 10, 12, 16):
                scores, data = reduced(m, j)
                save(f"reduced-{m}-{j}.npz", data)
                rows.extend(scores)
            if m <= 192:
                for j in (-6, -1, 1, 3):
                    scores, data = full_case(m, mp.mpf(2) ** j)
                    save(f"full-{m}-{j}.npz", data)
                    complete.extend(scores)
            print(m, len(rows), len(complete), flush=True)
    for name, block in (("reduced.csv", rows), ("full.csv", complete)):
        write_csv(dest / name, block)
        files[name] = file_hash(dest / name)
    sources = {k: file_hash(ROOT / k) for k in ("scripts/cartesian.py", "notes/cartesian_test.md")}
    write_json(dest / "manifest.json", dict(sources=sources, files=files))


if __name__ == "__main__":
    run()
