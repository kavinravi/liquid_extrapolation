"""Check the phase experiment against exact grid spectra and continuous-time quadrature."""

import math

import numpy as np
from scipy.special import roots_legendre

from phase import OMEGA, SLOPE, simulate
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

A, B = 0.25, 0.75
WIDTHS = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def controls(e, t):
    e, t = np.broadcast_arrays(e, t)
    x = np.zeros((*e.shape, 3, 2))
    x[..., 0, 0] = 0.5
    x[..., 0, 1] = np.arccos(1 - 2 * e) / (OMEGA + SLOPE / 4)
    x[..., 1, 1] = np.arccos(np.sqrt(e)) / (OMEGA + SLOPE * e)
    x[..., 2, 1] = t
    return x


def grid(m):
    if not isinstance(m, int) or m < 2 or m % 2:
        raise ValueError("An even number of energies is required")
    e = A + np.arange(m) / (2 * m)
    t = np.arange(4 * m) + 0.5
    return e, t, np.sqrt(e)[:, None] * np.cos(np.outer(OMEGA + SLOPE * e, t))


def lower(m, rank):
    k = max(m - rank, 0)
    return np.sqrt(k * (m + k - 1) / (8 * m * m))


def digits(index, t, count, degree, spacing):
    """Choose one complex coordinate from each bank and multiply their rotations."""
    base = math.ceil(count ** (1 / degree))
    while (base - 1) ** degree >= count:
        base -= 1
    if base**degree < count:
        base += 1
    turn = np.ones((len(index), len(t)), complex)
    for pos in range(degree):
        place = base**pos
        omega = np.arange(base) * spacing * place + (OMEGA + SLOPE * A if pos == 0 else 0.0)
        bank = np.exp(1j * np.outer(omega, t))
        turn *= bank[index // place % base]
    return 2 * degree * base, turn.real


def interpolate(e, t, count, degree):
    spacing = (B - A) / (count - 1)
    z = np.clip((e - A) / spacing, 0, count - 1)
    lo = np.minimum(z.astype(int), count - 2)
    f = z - lo
    size, left = digits(lo, t, count, degree, SLOPE * spacing)
    _, right = digits(lo + 1, t, count, degree, SLOPE * spacing)
    return 2 * size, np.sqrt(e)[:, None] * ((1 - f[:, None]) * left + f[:, None] * right)


def continuous(horizon, n):
    """Gauss quadrature in energy only. Integrate time exactly using the cosine product."""
    nodes, weights = roots_legendre(n)
    e = (A + B) / 2 + (B - A) * nodes / 2
    f = (OMEGA + SLOPE * e) * horizon / np.pi
    s = np.sqrt(e * weights / 2)
    gram = (np.sinc(np.subtract.outer(f, f)) + np.sinc(np.add.outer(f, f))) * np.outer(s, s) / 2
    vals = np.linalg.eigvalsh(gram)
    assert vals[0] > -1e-12
    return np.maximum(vals[::-1], 0)


def continuum_lower(horizon, rank):
    c = 1 / (2 * (OMEGA + SLOPE * A) * horizon)
    length = min(B - A, np.pi * rank / ((1 + c) * SLOPE * horizon))
    captured = (1 + c) * (B * B - (B - length) ** 2) / (4 * (B - A))
    return np.sqrt(max(0.0, (1 - c) * (A + B) / 4 - captured))


def evidence(m):
    e, t, target = grid(m)
    T = len(t)
    x = controls(e[:, None], t).reshape(-1, 3, 2)
    exact = simulate(x, "spin")[:, -1].reshape(target.shape)
    np.testing.assert_allclose(exact, target, atol=2e-12, rtol=0)
    rounded = simulate(x.astype(np.float32), "spin")[:, -1].astype(np.float32).reshape(target.shape)
    xi = np.mean((rounded - target) ** 2) ** 0.5
    assert xi < 2**-24 * (4 + SLOPE * (T + 2) * (OMEGA + SLOPE / 4) / 2)
    gram = target @ target.T / T
    np.testing.assert_allclose(gram, np.diag(e / 2), atol=2e-13, rtol=0)
    centered = target - target.mean(0)
    eta = np.linalg.eigvalsh(centered @ centered.T / (m * T))[1:]
    # Interlacing on the subspace perpendicular to the constant vector.
    assert np.all((eta >= e[:-1] / (2 * m) - 1e-13) & (eta <= e[1:] / (2 * m) + 1e-13))
    lam = continuous(T, 2 * m + 40)
    fine = continuous(T, 2 * m + 96)
    np.testing.assert_allclose(lam, fine[: len(lam)], atol=1e-11, rtol=0)
    assert fine[len(lam) :].sum() < 1e-11
    modes = [
        dict(
            m=m,
            mode=j + 1,
            grid=e[-j - 1] / (2 * m) if j < m else 0,
            centered=eta[-j - 1] if j < m - 1 else 0,
            continuous=z,
        )
        for j, z in enumerate(lam)
    ]
    rows = []
    for d in WIDTHS:
        affine = eta[: max(0, m - 1 - d)].sum() ** 0.5
        rms = np.sqrt(lam[d:].sum())
        assert lower(m, d + 1) - 1e-10 <= affine <= lower(m, d) + 1e-10
        assert rms >= continuum_lower(T, d) - 1e-10
        rows.append(
            dict(
                m=m,
                T=T,
                width=d,
                zero=lower(m, 0),
                linear=lower(m, d),
                affine_bound=lower(m, d + 1),
                affine_exact=affine,
                rounded_rms=xi,
                rounded_bound=max(lower(m, d + 1) - xi, 0),
                quadratic_bound=lower(m, math.comb(d + 2, 2)),
                continuous=rms,
                continuous_bound=continuum_lower(T, d),
                limit=np.sqrt((max(A, B - np.pi * d / (T * SLOPE)) ** 2 - A**2) / (4 * (B - A))),
            )
        )
    checks = []
    rng = np.random.default_rng(81142 + m)
    u = rng.uniform(A, B, 67)
    times = rng.uniform(0, T, 311)
    truth = simulate(controls(u[:, None], times).reshape(-1, 3, 2), "spin")[:, -1].reshape(
        len(u), -1
    )
    for degree in (1, 2, 3, 4):
        size, val = digits(np.arange(m), t, m, degree, SLOPE / (2 * m))
        gap = abs(np.sqrt(e)[:, None] * val - target).max()
        assert gap < 1e-12
        n = 8 * m + 1
        width, y = interpolate(u, times, n, degree)
        envelope = np.sqrt(B) * (SLOPE * T * (B - A) / (n - 1)) ** 2 / 8
        error = abs(y - truth).max()
        assert error < envelope + 1e-12
        checks.append(
            dict(
                m=m,
                T=T,
                degree=degree,
                coordinates=size,
                maximum=gap,
                nodes=n,
                continuous_coordinates=width,
                interpolation=error,
                bound=envelope,
            )
        )
    return rows, checks, modes


def main():
    out = OUT / "phase_rank"
    out.mkdir(exist_ok=True)
    files = {}
    batches = [evidence(m) for m in (4, 8, 16, 32, 64, 128, 256, 512)]
    for name, sets in zip(("scores", "construction", "spectrum"), zip(*batches), strict=True):
        path = out / f"{name}.csv"
        write_csv(path, [r for batch in sets for r in batch])
        files[path.name] = file_hash(path)
    write_json(
        out / "manifest.json",
        dict(
            files=files,
            sources={
                p: file_hash(ROOT / p) for p in ("scripts/phase_rank.py", "phase/__init__.py")
            },
        ),
    )
    print("Checked", len(batches), "grids through", batches[-1][0][0]["T"])


if __name__ == "__main__":
    main()
