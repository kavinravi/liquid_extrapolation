"""Independent step and mixture checks for the finite-duration certificate."""

from decimal import Decimal, localcontext
import numpy as np

from scripts.gain_probe import P, Q, SCALE, decay, difference, proof, step
from scripts.context_controls import candidates


def test_steps_against_decimal():
    with localcontext() as ctx:
        ctx.prec = 70
        for rate in [0, 1, 79, 961, 128 * 11]:
            v = (-Decimal(rate) / 11).exp() * SCALE
            lo, hi = decay(rate, 11)
            assert lo <= v <= hi
        for a, b in [
            (400, 1000),
            (3490, 3600),
            (2764, 2764),
            (2764, 2765),
            (6000, 0),
            (6000, 3600),
        ]:
            for num, den in [
                (0, 1),
                (13, 40 * 128),
                (13, 40),
                (39, 40),
                (12, 5),
                (20, 1),
            ]:
                x, y = (Decimal(t) * num / (1000 * den) for t in (a, b))
                r = (-x).exp()
                if x == y:
                    r *= 1 + x
                elif b:
                    r = (y * r - x * (-y).exp()) / (y - x)
                lo, hi = step(a, b, num, den)
                assert lo <= (1 - r) * SCALE <= hi


def test_four_commands_on_every_original_filter():
    x = np.array([[[u, 0, 0.325] for u in (1.0, 1.0, -0.69, 0.365)]])
    final = candidates("dictionary", x)[0, :, -1]
    assert final.min() - 0.005 > 0.09
    assert (final.max() - final.min()) / 2 + 0.005 < 0.09
    assert all(
        400 <= a <= 6000 and (b == 0 or 1000 <= b <= 3600) and c > 0
        for c, a, b in P + Q
    )
    assert difference(12, 5)[0] > 0.237 * SCALE
    certificate = proof()
    assert certificate["short"][-1]["upper"] < 0.00766 * SCALE
    assert certificate["lag"]["lower"] >= SCALE / 10
    assert certificate["forecast_error_upper"] < 0.00056 * SCALE
