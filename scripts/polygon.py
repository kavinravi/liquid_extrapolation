"""Population performance and arithmetic sensitivity of polygon memories on weak observations."""

import math

import mpmath as mp
import numpy as np

from harness.storage import require
from scripts.bridges import CASES
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def periods(target, degree):
    """Coprime sizes and their modular inverses. Each step acts by a permutation."""
    sizes = []
    m = max(3, int(mp.nint(target ** (mp.mpf(1) / degree) - mp.mpf(degree - 1) / 2)))
    total = 1
    while len(sizes) < degree:
        if math.gcd(m, total) == 1:
            sizes.append(m)
            total *= m
        m += 1
    angles = [pow(total // m, -1, m) for m in sizes]
    require(sum(x * (total // m) for x, m in zip(angles, sizes)) % total == 1, "Bad phases")
    return sizes, angles, total


def phase_error(sizes, angles, count, dtype):
    require(count > 0 and count & (count - 1) == 0, "Expected a power of two")
    period = math.prod(sizes)
    expected = complex(mp.expjpi(2 * mp.mpf(count % period) / period))
    complex_type = np.complex64 if dtype == np.float32 else np.complex128

    def phase(n):
        a = np.array([(n * x) % m / m for x, m in zip(angles, sizes)], dtype=dtype)
        return np.exp(complex_type(1j) * (dtype(math.tau) * a))

    z = phase(1)
    for _ in range(count.bit_length() - 1):
        z = z * z
        z /= np.abs(z)
    require(z.dtype == complex_type, "Unexpected arithmetic")
    return abs(complex(z.prod()) - expected), abs(complex(phase(count).prod()) - expected)


def moments(n, k, q, alpha, radius):
    # Track E cos(total angle) and E sign * sin(total angle).
    stay = mp.exp(-mp.mpf(k) / n)
    bias = mp.erf(mp.sqrt(mp.mpf(q) / (2 * n)))

    def characteristic(angle):
        c, s = mp.cos_sin(angle)
        t = bias * s
        return mp.matrix([[c, -stay * t], [t, stay * c]]) ** n

    amp = radius**n
    signal = amp * characteristic(alpha)[1, 0]
    power = amp**2 * (1 - characteristic(2 * alpha)[0, 0]) / 2
    require(power > 0 and signal**2 <= power, "Impossible second moment")
    scale = min(1, max(0, signal / power))
    return dict(
        signal=signal,
        power=power,
        risk=1 - 2 * signal + power,
        scale=scale,
        benefit=scale * (2 * signal - scale * power),
    )


def designs(n):
    target = mp.mpf("0.7") / mp.sqrt(n)
    unit = mp.mpf(1)
    yield "disk", target, unit, dict()
    for vertices in (8, 32, 128):
        d = 2 * mp.pi / vertices
        k = mp.floor(target / d)
        p = target / d - k
        z = mp.expj(k * d) * (1 - p + p * mp.expj(d))
        yield "chord", mp.arg(z), abs(z), dict(vertices=vertices)
    for r in range(1, 5):
        sizes, angles, total = periods(2 * mp.pi / target, r)
        extra = dict(degree=r, sizes=sizes, angles=angles, period=total, vertices=sum(sizes))
        for t, dtype in (("32", np.float32), ("64", np.float64)):
            extra["power_" + t], extra["residue_" + t] = phase_error(
                sizes, angles, math.isqrt(n), dtype
            )
        yield "product", 2 * mp.pi / total, unit, extra


def panel(n):
    for kind, angle, radius, detail in designs(n):
        for k, q in CASES:
            yield dict(
                n=n,
                k=k,
                q=q,
                rule=kind,
                angle=angle,
                radius=radius,
                amplitude=radius**n,
                **detail,
                **moments(n, k, q, angle, radius),
            )


def run():
    rows = []
    for j in range(2, 41):
        n = 4**j
        with mp.workdps(64):
            first = list(panel(n))
        with mp.workdps(96):
            for a, b in zip(first, panel(n), strict=True):
                require(a.keys() == b.keys(), "Changing output columns")
                errors = []
                for k, v in b.items():
                    if isinstance(v, mp.mpf):
                        errors.append(abs(a[k] - v))
                        b[k] = mp.nstr(v, 25)
                    else:
                        require(a[k] == v, f"Different design for {k}")
                require(max(errors) < mp.mpf("1e-32"), "Precision discrepancy")
                rows.append(b | dict(discrepancy=mp.nstr(max(errors), 8)))
        print(n, len(rows), flush=True)
    require(len(rows) == 39 * 8 * 5, "Incomplete polygon grid")
    dest = OUT / "polygon"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/polygon.py"),
            sources={
                k: file_hash(ROOT / k) for k in ("notes/polygon_test.md", "scripts/bridges.py")
            },
            files={"scores.csv": file_hash(dest / "scores.csv")},
        ),
    )


if __name__ == "__main__":
    run()
