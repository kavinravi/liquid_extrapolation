"""Evaluate all iterative depths in coordinates relative to the nominal angles."""

from math import ceil

import mpmath as mp
import numpy as np
from scipy.special import ndtr

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

REAL = np.longdouble
PHI = (1 + np.sqrt(REAL(5))) / 2
MU = 1 / np.sqrt(REAL(5))
SD = np.sqrt(4 * MU / 5)
T = np.arccos(REAL(0))


def coefficients(n):
    """Sum the two terminal path polynomials over positions 2 mod 6."""
    previous = np.zeros(n, REAL)
    current = np.zeros(n, REAL)
    current[0] = 1
    total = np.zeros(n, REAL)
    for length in range(n - 1):
        if (n - length) % 6 == 2:
            total += previous + current
        previous[1:] += current[:-1]
        previous, current = current, previous
    return total


def unit(angle):
    return np.cos(angle) + 1j * np.sin(angle)


def solve(n, lam):
    if n < 7 or n % 6 != 1:
        raise ValueError("Expected n = 1 mod 6")
    e = PHI ** (-REAL(n) / 3)
    assert e**3 > 0 and np.finfo(REAL).nmant >= 63 and np.finfo(REAL).minexp <= -4096
    # At step two the selected coordinate is v and the spectator is z.
    px = np.zeros(n, REAL)
    py = np.full(n, -(e**2), REAL)
    w = np.full(n, e, np.clongdouble)
    dx, dy = np.zeros(n, REAL), np.zeros(n, REAL)
    ix = iy = 1
    full = np.empty((n, 6), REAL)
    full[0] = px[-1], py[-1], dx[-1], dy[-1], w[-1].real, w[-1].imag
    worst = REAL(0)
    for j in range(2, n + 1):
        # In pass p the spectator field is the actual incoming y of pass p-1.
        p = np.empty_like(py)
        p[0] = -(e**2) if j % 2 == 0 else 0
        p[1:] = py[:-1]
        angle = dx.copy()
        angle[1:] += dy[:-1]
        r = np.sqrt(1 + p)
        off = -T * p * (1 / (1 + r) + lam * r)
        c, s = np.sin(off), np.cos(off)
        ax = np.sqrt(1 + px)
        u = w * unit(-angle) * unit(-((ix + iy) % 8) * T / 2)
        injection = np.arctan2(-c * u.imag, s * ax - c * u.real)
        updated = px + c * c * (w.real**2 + w.imag**2 - 1 - px) - 2 * c * s * ax * u.real
        w = unit(dx) * unit(ix * T / 2) * (c * ax + s * u)
        ix, iy = iy, (ix + iy) % 8
        px, py = py, updated
        dx, dy = dy, angle + injection
        full[j - 1] = px[-1], py[-1], dx[-1], dy[-1], w[-1].real, w[-1].imag
        worst = max(worst, np.max(abs(px + py + w.real**2 + w.imag**2)) / e**2)
    assert (ix + iy) % 8 == 2
    phase = dx + dy
    amplitude = np.sqrt((1 + px) * (1 + py))
    return e, phase, amplitude, -amplitude * np.sin(phase), full, worst


def direct(n, lam, passes=1):
    """Independent complex iteration. The last column always uses its own spectator."""
    with mp.workdps(65 + ceil(n * 0.21)):
        e = mp.phi ** (-mp.mpf(n) / 3)
        v = mp.expj(mp.pi / 4)
        z = mp.sqrt(1 - e**2) * v
        x, y, w = [v] * passes, [z] * passes, [mp.mpc(e)] * passes
        ix = iy = 1
        for i in range(2, n + 1):
            f = mp.expj(iy * mp.pi / 4) * (mp.sqrt(1 - e**2) if i % 2 == 0 else 1)
            fields = ([f] + y[:-2] if passes > 1 else []) + [y[-1]]
            for t, value in enumerate(fields):
                a = abs(value)
                angle = mp.pi / 2 * a * (1 + lam * (a * a - 1))
                c, s = mp.cos_sin(angle)
                u = s * value / a
                x[t], w[t] = u * x[t] - c * w[t], c * x[t] + u.conjugate() * w[t]
            ix, iy = iy, (ix + iy) % 8
            x, y = y, x
        return [str((a * b).real) for a, b in zip(x, y, strict=True)]


def needed(errors, tolerance):
    indices = np.flatnonzero(errors >= tolerance)
    return 1 if not len(indices) else int(indices[-1]) + 2


def run():
    raw = ROOT / "results/local/scan_cutoff/raw"
    dest = OUT / "scan_cutoff"
    raw.mkdir(parents=True)
    dest.mkdir()
    summaries, curves = [], []
    for j in range(1, 10):
        n = 6 * 2**j + 1
        coeff = coefficients(n)
        p = np.arange(1, n + 1)
        standardized = (p - MU * n) / (SD * np.sqrt(REAL(n)))
        gaussian = ndtr(np.asarray(standardized, float))
        for lam in (0.0, 0.5, 1.0):
            e, angle, r, value, path, norm = solve(n, lam)
            reference = direct(n, lam)
            gap = abs(value[-1] - REAL(reference[-1]))
            assert gap < 1.0e-13 and norm < 1.0e-13 and np.isfinite(path).all()
            tags = dict(n=n, lam=lam)
            final = T * (lam + 0.5) / np.sqrt(REAL(5)) / (1 - PHI**-6)
            finite = T * (lam + 0.5) * e**3 * np.cumsum(coeff)
            approx = -np.sin(finite[-1])
            err = np.abs(value - value[-1])
            frac = angle / angle[-1]
            summaries.append(
                tags
                | dict(
                    e=str(e),
                    direct=reference[-1],
                    value=value[-1],
                    angle=angle[-1],
                    limit=final,
                    stable_error=gap,
                    scaled_norm_error=norm,
                    two_scan=approx,
                    two_scan_error=abs(approx - value[-1]),
                    finite_error=np.max(abs(finite - angle)),
                    cdf_error=np.max(abs(frac - gaussian)),
                    fraction_error=np.max(abs(frac - finite / finite[-1])),
                    halfway=needed(1 - frac, 0.5),
                    at2=err[1],
                    at4=err[3],
                    at8=err[7],
                    passes=needed(err, 0.01),
                )
            )
            for i in range(n):
                curves.append(
                    tags
                    | dict(
                        depth=i + 1,
                        z=standardized[i],
                        phase=angle[i],
                        fraction=frac[i],
                        gaussian=gaussian[i],
                        finite=finite[i],
                        weight=coeff[i],
                        magnitude=r[i],
                        value=value[i],
                        error=err[i],
                    )
                )
            np.savez_compressed(
                raw / f"{n}_{lam:g}.npz",
                full=path,
                e=e,
                lam=lam,
                phase=angle,
                amplitude=r,
                value=value,
                finite=finite,
                weight=coeff,
            )
            print(
                n,
                lam,
                "direct err",
                float(gap),
                "relative norm err",
                float(norm),
                "passes",
                needed(err, 0.01),
                flush=True,
            )
    write_csv(dest / "summary.csv", summaries)
    write_csv(dest / "curve.csv", curves)
    files = {"raw/" + p.name: file_hash(p) for p in raw.iterdir()}
    files.update({p.name: file_hash(p) for p in dest.iterdir()})
    sources = {
        p: file_hash(ROOT / p) for p in ("scripts/scan_cutoff.py", "notes/scan_cutoff_test.md")
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))
    print(len(summaries), "settings", len(curves), "pass counts")


if __name__ == "__main__":
    run()
