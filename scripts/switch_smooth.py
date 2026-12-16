"""A finite-sample check of the rough-feature lower bound on the shortest orders."""

from mpmath import mp

from scripts.compare import write_csv
from scripts.sweep_summary import OUT

LEVELS = (*range(1, 13), 16, 24, 32, 48, 64, 80, 96, 128, 160)


def tents(x):
    """Positive-power terms of the tent integral, separated by parity."""
    q = (36 * x) ** 2
    assert 0 <= q <= 2
    factor, even, odd = mp.mpf(1), mp.mpf(0), mp.mpf(0)
    for k in range(1, 1000):
        factor *= q / k
        term = factor / (2 * k + 1) ** 4
        if k % 2:
            odd += term
        else:
            even += term
        if k >= 4 and factor < mp.eps:
            return even, odd
    raise ArithmeticError("Tent expectation did not converge")


def terms(d, j):
    assert d >= 2 and j >= 1
    h = 2 ** (3 * j)
    n = 2 ** ((8 + 6 * (d - 2)) * j)
    cells = 2 ** (8 * j)
    w = mp.mpf(2) ** (-1 - j)
    nu = w / 4
    scale = mp.sqrt(1 - nu**2)
    w2 = w / scale
    prefix = mp.sin(mp.mpf(1) / (2 * h)) ** (d - 2)
    near = prefix * (mp.cos(w) - mp.cos(w2))
    far = prefix * (mp.sin(w) - scale * mp.sin(w2))
    bump = prefix * nu * mp.sin(w2)
    assert min(near, far, bump) > 0
    # One of two orders reaches the last edge. Each occupied box has volume 1/16.
    even, odd = tents(bump)
    common = (sum(tents(near)) + sum(tents(far)) + even) / 32
    signed = odd / 32
    reach = mp.sin(mp.mpf(1) / (4 * (d - 2))) ** (d - 2) if d > 2 else mp.mpf(1)
    a, b = h * w / 2, h * w2 / 2
    separation = reach * mp.sqrt(
        (mp.cos(a) - mp.cos(b)) ** 2 + (mp.sin(a) - scale * mp.sin(b)) ** 2
    )
    return h, n, cells, w, nu, common, signed, separation


def examples():
    # The two cosines at the largest level differ by less than 10^-190.
    with mp.workdps(300):
        for d in (2, 3, 4):
            for j in LEVELS:
                h, n, cells, w, nu, a, b, gap = terms(d, j)
                exponent = n * a + (n * b) ** 2 / (2 * cells)
                tv = mp.sqrt(mp.expm1(exponent)) / 2
                assert 0 < tv < 0.5 and gap > 0
                yield dict(
                    d=d,
                    level=j,
                    horizon=h,
                    n=n,
                    cells=cells,
                    last_rate=float(w),
                    bump_norm=float(nu),
                    known_rate=float(h ** (d - 1) / mp.sqrt(n)),
                    shape=float((h ** (d - 1) / mp.sqrt(n)) ** mp.mpf(".2")),
                    scale=float(h * (h ** (d - 2) / mp.sqrt(n)) ** mp.mpf(".75")),
                    common=float(n * a),
                    signs=float((n * b) ** 2 / (2 * cells)),
                    log_bound=float(exponent),
                    variation=float(tv),
                    difference=float(gap),
                    lower=float(gap * mp.sqrt((1 - tv) / 8)),
                )


if __name__ == "__main__":
    rows = list(examples())
    assert len(rows) == 3 * len(LEVELS) and all(r["scale"] == 1 for r in rows)
    write_csv(OUT / "switch_smooth.csv", rows)
