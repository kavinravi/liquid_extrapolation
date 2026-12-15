"""A single perturbation followed by nominal rotations. Carry the exact tangent in lambda."""

import mpmath as mp

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

BITS = (8, 12, 16, 24, 32)
COEFS = (0, 0.25, 0.5, 0.75, 1)


def lengths(d, j):
    k = int(mp.ceil((2 * d + 1) * j * mp.log(2) / mp.log(mp.phi)))
    cross = next(x for x in range(2, k + 1) if mp.phi**x >= 2**j * x)
    grid = {2, 3, 4, 8, k // 2, 3 * k // 4, cross - 4, cross, cross + 4}
    grid.update(k + v for v in (-20, -12, -8, -4, -2, 0, 3, 8))
    return k, cross, sorted(grid)


def flow(d, j, n, theta, psi, gain, middle):
    e = mp.mpf(2) ** -j
    z = mp.sqrt(1 - e * e) * mp.expj(theta + psi)
    v = mp.expj(psi)
    w = e * mp.expj(theta)
    dz = dv = dw = mp.mpc(0)
    for pos in range(2, n + 1):
        if pos % 2 == 0:
            z, v, dz, dv = v, z, dv, dz
        a = abs(v)
        da = (v.conjugate() * dv).real / a
        u = v / a
        du = (dv - u * da) / a
        p = a * a - 1
        g = 1 + gain * p**d
        dg = p**d + gain * d * p ** (d - 1) * 2 * a * da
        t = mp.pi / (4 if middle and pos == n else 2)
        c, s = mp.cos_sin(t * a * g)
        delta = t * (a * dg + da * g)
        dc, ds = -s * delta, c * delta
        dz, dw = (
            s * u * dz + (ds * u + s * du) * z - c * dw - dc * w,
            c * dz + dc * z + s * u.conjugate() * dw + (ds * u + s * du).conjugate() * w,
        )
        z, w = s * u * z - c * w, c * z + s * u.conjugate() * w
        if pos % 2 == 0:
            z, v, dz, dv = v, z, dv, dz
    return z * v, dz * v + z * dv, w, abs(z) ** 2 + abs(v) ** 2 + abs(w) ** 2 - 2


def prepare(d, j, n):
    theta = mp.mpf(0)
    trace = []
    for _ in range(24):
        f = flow(d, j, n, theta, mp.pi / 4, 0, False)[0]
        err = mp.arg(-1j * f)
        trace.append(dict(theta=str(theta), residual=str(err)))
        if abs(err) < mp.mpf("1e-23"):
            return theta, trace
        theta -= err / mp.fibonacci(n + 1)
    raise RuntimeError(f"Unresolved quadrature at {d},{j},{n}")


def measure(d, j, n, middle, theta, check):
    tags = dict(d=d, j=j, n=n, read="mid" if middle else "end")
    if middle:
        theta = psi = mp.mpf(0)
    else:
        psi = mp.pi / 4
    samples = []
    for g in COEFS:
        f, df, w, norm = flow(d, j, n, theta, psi, g, middle)
        assert abs(norm) < mp.mpf("1e-130")
        if check and g == 0.5:
            with mp.workdps(224):
                h = mp.mpf("1e-55")
                a, b = (flow(d, j, n, theta, psi, g + u * h, middle)[0] for u in (1, -1))
                assert abs((a + b) / 2 - f) < mp.mpf("1e-90")
                assert abs((a - b) / (2 * h) - df) < mp.mpf("1e-85")
        samples.append(
            tags
            | dict(
                g=g,
                theta=str(theta),
                value=str(f.real),
                imag=str(f.imag),
                w_re=str(w.real),
                w_im=str(w.imag),
                derivative=str(df.real),
                phase=str((df / f).imag),
                conservation=str(norm),
            )
        )
    return samples


def run():
    assert __debug__
    dest = OUT / "timing_horizon"
    raw = ROOT / "results/local/timing_horizon/raw"
    dest.mkdir()
    raw.mkdir(parents=True)
    summary, probes, angles = [], [], []
    files = {}
    for d in (1, 2, 3):
        for j in BITS:
            k, cross, grid = lengths(d, j)
            samples = []
            e = mp.mpf(2) ** -j
            for n in grid:
                common = dict(d=d, j=j, n=n)
                theta, trace = prepare(d, j, n)
                angles.extend(common | dict(step=i) | r for i, r in enumerate(trace))
                for middle in (False, True):
                    rows = measure(d, j, n, middle, theta, n in (k, cross, grid[-1]))
                    samples.extend(rows)
                    y = [mp.mpf(r["value"]) for r in rows]
                    grad = [mp.mpf(r["derivative"]) for r in rows]
                    fscale = e ** (2 * d + 1) * mp.phi**n
                    mscale = n * e ** (2 * d)
                    summary.append(
                        common
                        | dict(
                            K=k,
                            cross=cross,
                            read=rows[0]["read"],
                            scale=float(mscale if middle else fscale),
                            gap=float(abs(y[-1] - y[0])),
                            reference=float(abs(grad[0])),
                            lo=float(min(grad)),
                            hi=float(max(grad)),
                            minimum=float(min(map(abs, grad))),
                            maximum=float(max(map(abs, grad))),
                            norm_error=float(max(abs(mp.mpf(r["conservation"])) for r in rows)),
                        )
                    )
                    if not middle:
                        for b in sorted({24, 53, 96, int(mp.ceil(n * mp.log(mp.phi, 2))) + 8}):
                            f = flow(d, j, n, theta + mp.mpf(2) ** -b, mp.pi / 4, 0, False)[0]
                            probes.append(common | dict(bits=b, shift=str(f.real - y[0])))
            path = raw / f"{d}_{j}.csv"
            write_csv(path, samples)
            files["raw/" + path.name] = file_hash(path)
            print(d, j, k, cross, len(samples), flush=True)
    for name, rows in [("summary", summary), ("probes", probes), ("angles", angles)]:
        table = dest / (name + ".csv")
        write_csv(table, rows)
        files[table.name] = file_hash(table)
    sources = {
        p: file_hash(ROOT / p)
        for p in ("scripts/timing_horizon.py", "notes/timing_horizon_test.md")
    }
    write_json(dest / "manifest.json", dict(files=files, sources=sources))


if __name__ == "__main__":
    with mp.workdps(165):
        run()
