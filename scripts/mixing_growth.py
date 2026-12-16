"""Estimate the two growth constants by Poisson equations on the projective circle."""

import numpy as np
from scipy.special import roots_gegenbauer

from harness.storage import require


def directions(theta, count):
    """Two shear orientations, integrating the sphere marginal exactly for low polynomials."""
    nodes, weight = roots_gegenbauer(count, 2)
    z = 3 * nodes
    x, y = np.cos(theta[:, None]), np.sin(theta[:, None])
    u, v = np.broadcast_arrays(x, y + z * x)
    a, b = np.broadcast_arrays(x + z * y, y)
    xx, yy = np.hstack([u, a]), np.hstack([v, b])
    return (
        np.arctan2(yy, xx),
        0.5 * np.log(xx * xx + yy * yy),
        np.tile(weight / (2 * weight.sum()), 2),
    )


def equations(theta, modes, count):
    angle, gain, w = directions(theta, count)
    base = np.cos(4 * np.outer(theta, np.arange(modes)))
    lhs = base.copy()
    for j in range(1, modes):
        lhs[:, j] -= np.cos((4 * j) * angle) @ w

    def variance(h):
        diff = gain - h[0] - (base[:, 1:] @ h[1:])[:, None]
        for j in range(1, modes):
            diff += h[j] * np.cos((4 * j) * angle)
        return (diff**2) @ w

    return lhs, gain @ w, variance


def estimate(modes, count, check):
    require(modes > 1 and count >= modes and check >= 2 * modes, "Insufficient collocation")
    theta = (np.arange(modes) + 0.5) * (np.pi / (4 * modes))
    lhs, mean, var = equations(theta, modes, count)
    h = np.linalg.solve(lhs, mean)
    g = np.linalg.solve(lhs, var(h))
    require(0 < h[0] < np.arcsinh(1.5) and g[0] > 0, "Invalid growth")
    grid = np.linspace(0, np.pi / 4, check + 1)
    lhs, mean, var = equations(grid, modes, count + 33)
    residual = np.stack([lhs @ h - mean, lhs @ g - var(h)])
    effect = np.log(2) / h[0]
    row = dict(
        modes=modes,
        count=count,
        check=check,
        rate=h[0],
        spread=np.sqrt(g[0]),
        commands_per_bit=effect,
        bit_rate=2 / effect,
        rate_residual=abs(residual[0]).max(),
        variance_residual=abs(residual[1]).max(),
    )
    return row, dict(h=h, g=g, grid=grid, residual=residual)


def uniform_residual(h, g, n=4608, p=5120):
    """Independently integrate z=3 cos(phi) and bound the angular residual via a cosine series."""
    from scipy.fft import dct

    require(len(h) == len(g) and max(abs(h).sum(), abs(g).sum()) < 1, "Coefficient limits")
    require(n >= 2 and p >= 4 and p % 2 == 0, "Invalid Fourier grid")
    theta = np.linspace(0, np.pi / 4, n + 1)
    phi = np.linspace(0, np.pi, p // 2 + 1)
    z = 3 * np.cos(phi)
    weight = (8 / 3) * np.sin(phi) ** 4 / p
    weight[1:-1] *= 2
    require(abs(weight.sum() - 1) < 1e-14, "Quadrature defect")
    residual = np.zeros((2, len(theta)))
    for i in range(0, len(theta), 16):
        sub = slice(i, i + 16)
        v = theta[sub]
        x, y = np.cos(v)[:, None], np.sin(v)[:, None]
        for a, b in ((x, y + z * x), (y, x + z * y)):
            norm2 = a * a + b * b
            fourth = 1 - 8 * (a * b / norm2) ** 2
            mean, var = (
                np.polynomial.chebyshev.chebval(fourth, coef)
                - np.polynomial.chebyshev.chebval(np.cos(4 * v), coef)[:, None]
                - coef[0]
                for coef in (h, g)
            )
            diff = mean + 0.5 * np.log(norm2)
            residual[0, sub] += 0.5 * (diff @ weight)
            residual[1, sub] += 0.5 * ((diff**2 + var) @ weight)

    coeff = dct(residual, type=1) / n
    coeff[:, [0, -1]] *= 0.5
    power = 128 * (1.12 / 0.88) ** (4 * (len(h) - 1))
    angular = 4 * power * np.exp(-0.04 * (n + 1)) / (1 - np.exp(-0.04))
    pulse = 4 * (n + 1) * power / np.expm1(0.036 * p)
    err = abs(coeff).sum(axis=1) + angular + pulse
    common = 0.45 * 0.5 * 0.64 * (8 / (9 * np.pi)) * (1 - 0.75**2) ** 1.5
    return dict(
        modes=len(h),
        n=n,
        p=p,
        angular=angular,
        pulse=pulse,
        rate_error=err[0],
        moment_error=err[1],
        common=common,
        spread_error=err[0] * (1 + 2 / common) + err[1] / np.sqrt(g[0]),
    ), dict(residual=residual, coeff=coeff)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from time import perf_counter

    import scipy

    from scripts.endpoint_study import Archive
    from src.pilot import ROOT, environment
    from study.run import configure

    name = "mixing_growth"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    archive = Archive(name, args.replay)
    fits, checks = [], []
    for r in (4, 8, 16, 32, 64, 96, 128, 192):
        tic = perf_counter()
        row, fitted = estimate(r, 8 * r, 2 * r)
        archive.save(f"fit_{r}", **fitted)
        if r in (64, 128, 192):
            bounds, probe = uniform_residual(
                fitted["h"], fitted["g"], n=36 * r + 512, p=40 * r + 512
            )
            archive.save(f"check_{r}", **probe)
            checks.append(bounds)
        fits.append(dict(**row, elapsed_s=perf_counter() - tic))
        print(fits[-1], flush=True)
    require(checks[-1]["rate_error"] < 2e-9 and checks[-1]["spread_error"] < 5e-7, "Resolution")
    env = (
        json.loads((archive.out / "manifest.json").read_text())["environment"]
        if args.replay
        else environment("cpu") | dict(scipy=scipy.__version__, precision="float64")
    )
    require(env["scipy"] == scipy.__version__ and env["numpy"] == np.__version__, "Environment")
    archive.finish(
        dict(growth=fits, errors=checks),
        [Path(__file__), ROOT / f"notes/{name}.md"],
        environment=env,
    )
