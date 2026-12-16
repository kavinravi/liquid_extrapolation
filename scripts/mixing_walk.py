"""A deterministic square truncation of the Fourier energy walk on signed integer modes."""

import numpy as np
from scipy.fft import dct, idct, next_fast_len
from scipy.special import jv

from harness.storage import require


def characteristic(x):
    y = np.ones_like(x, dtype=float)
    np.divide(8 * jv(2, x), x**2, where=x != 0, out=y)
    return y


def width(r):
    return 4 * r * (r + 1)


def start(r):
    require(r >= 1, "Empty square")
    p = np.zeros((r + 1, r + 1))
    p[0, 1] = p[1, 0] = 0.25
    return p


def mass(p):
    """Input is invariant under sign changes and exchange of axes, with no constant."""
    return 4 * p[1:, :].sum()


def retained(q):
    a = q[:, : q.shape[0]]
    return (a + a.T) * 0.5


class Square:
    def __init__(self, r, A=3.0, extra=1.0):
        require(r >= 1 and A > 0 and extra >= 1, "Unsupported grid")
        self.r = r
        self.half = next_fast_len(int(np.ceil(extra * (r + 2 * A * r + 64))), real=True)
        b = self.half - r
        self.alias = 2 * (np.e / 4) ** (2 * b) / (1 - (np.e / 4) ** 2)
        t = np.arange(self.half + 1) * np.pi / self.half
        self.multiplier = characteristic((2 * A * np.arange(r + 1)[:, None]) * np.sin(t / 2))

    def forward(self, p):
        """Unaveraged orientation. Rows are held modes. Columns are moving modes."""
        require(
            p.shape == (self.r + 1,) * 2
            and np.array_equal(p, p.T)
            and p[0, 0] == 0
            and p.min() >= 0,
            "Invalid signed-frequency mass",
        )
        f = dct(p, type=1, n=self.half + 1)
        f *= self.multiplier
        q = idct(f, type=1, overwrite_x=True)
        q[0, : p.shape[1]] = p[0]
        q[0, p.shape[1] :] = 0
        clipped = -4 * q[q < 0].sum()
        np.maximum(q, 0, out=q)
        expected = 2 * p.sum(1) - p[:, 0]
        observed = 2 * q.sum(1) - q[:, 0] - q[:, -1]
        gap = 2 * abs(expected - observed).sum()
        require(gap < 1e-11 and clipped < 1e-11, "FFT mass defect")
        return q, gap, clipped


def top_four(a, ranks):
    """Total top-rank power when every entry occurs four times."""
    ks = np.asarray(ranks, dtype=int)
    require(np.all((ks > 0) & (ks % 4 == 0)), "Ranks must be multiples of four")
    ks = np.minimum(ks // 4, a.size)
    size = int(ks.max())
    x = np.partition(a.ravel(), -size)[-size:]
    x.sort()
    return 4 * np.cumsum(x[::-1])[ks - 1]


def first_exit(q, ranks):
    """Sorted powers of discarded signed modes for both orientations."""
    right = q[1:, q.shape[0] :]
    # A period's final bin is its own negative. All other columns have two signs.
    ks = np.asarray(ranks, dtype=int) // 4
    require(np.all(ks > 0) and np.all(ks * 4 == ranks), "Incompatible ranks")
    regular = right[:, :-1].ravel()
    take = min((int(ks.max()) + 1) // 2, regular.size)
    keep = np.partition(regular, -take)[-take:]
    groups = np.concatenate([keep, keep, right[:, -1]])
    return 0.5 * top_four(groups, ranks)


def square_power(r, steps, archive=None, extra=1.0, ranks=None):
    operator = Square(r, extra=extra)
    p = start(r)
    exit_top = None if ranks is None else np.zeros_like(ranks, dtype=float)
    for t in range(steps + 1):
        if t:
            q, gap, clipped = operator.forward(p)
            p = retained(q)
            if archive is not None:
                archive(t, q)
            if ranks is not None:
                exit_top = exit_top + first_exit(q, ranks)
        else:
            gap = clipped = 0.0
        row = dict(
            radius=r,
            rank=width(r),
            t=t,
            half=operator.half,
            survival=mass(p),
            gap=gap,
            clipped=clipped,
            alias=t * operator.alias,
        )
        if ranks is not None:
            row.update(top=top_four(p[1:], ranks), exit=exit_top)
        yield row
