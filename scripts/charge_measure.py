"""Per-device tests of a scalar fixed rate at four observed times."""

import numpy as np

from capacitance.data import HOLD, TIMES, PROBES, pulses
from harness.storage import require
from scripts.rate_cone import bank
from scripts.rate_floor import quartet


def limits(x, y):
    require(
        np.shape(y) == (len(x),) and len(x) > 0 and len(y) % 8 == 0,
        "Require paired quartets",
    )
    n = len(y) // 8
    w = np.asarray(x)
    require(
        w.shape == (8 * n, PROBES + 1, 6)
        and np.array_equal(w[:, PROBES:], pulses(n))
        and np.all(w[:, :PROBES].reshape(8, n, PROBES, 6) == w[:n, :PROBES])
        and TIMES == (0, 1, 4, 64)
        and np.array_equal(
            np.float32(HOLD) * np.array(TIMES), (HOLD * np.array(TIMES)).astype("f")
        ),
        "Quartet context or time ratios changed",
    )
    z = np.asarray(y, dtype=float).reshape(2, 4, n)
    q = np.array(
        [
            [
                [tuple(map(float, method(t, 4, 64))) for t in direction.T]
                for direction in z
            ]
            for method in (quartet, bank)
        ]
    )
    require(
        np.all(q[..., 0] <= q[..., 1])
        and np.max(q[..., 1] - q[..., 0]) < 1e-12
        and np.all(q[1, ..., 0] <= q[0, ..., 1]),
        "Unresolved bounds",
    )
    return np.nextafter(q[..., 0], 0)


def check(pred, target, floor, passed):
    require(
        np.shape(pred) == np.shape(target) == (floor.shape[-1] * 8,),
        "Bad pulse dimensions",
    )
    delta = np.asarray(pred, float) - np.asarray(target, float)
    e = np.abs(delta.reshape(2, 4, -1)).max(axis=1)
    require(np.isfinite(e).all() and e.shape == floor.shape, "Unmatched test devices")
    crossed = (e + 1e-5 < floor) & bool(passed)
    return e, crossed


def scores(long, pulses, truth, floors, passed):
    """Return all denominators, including unqualified fits and immovable floors."""
    y, t = truth
    pred = np.asarray(pulses).T.ravel()
    single, wide = floors
    e, a = check(pred, t, single, passed)
    _, b = check(pred, t, wide, passed)
    rmse = np.mean((long - y.astype(float)) ** 2, axis=1) ** 0.5
    require(np.isfinite(rmse).all() and not (b & ~a).any(), "Inconsistent crossings")
    return dict(
        rmse=float(np.mean(rmse**2) ** 0.5),
        up=float(e[0].mean()),
        down=float(e[1].mean()),
        single_up=int(a[0].sum()),
        single_down=int(a[1].sum()),
        single_both=int(a.all(0).sum()),
        bank_up=int(b[0].sum()),
        bank_down=int(b[1].sum()),
        bank_any=int(b.any(0).sum()),
        bank_both=int(b.all(0).sum()),
    )
