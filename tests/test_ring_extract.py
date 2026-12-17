from io import BytesIO

import numpy as np
import pytest

from scripts.ring_extract import SAMPLES, sample


def test_indices_units_and_repeated_endpoint():
    n = 1307
    t = np.linspace(0, 0.01, n + 1)
    w = 200 * np.pi
    b, h, v = np.sin(w * t), np.cos(w * t) * 57, w * np.cos(w * t)

    def packed(*args):
        s = BytesIO()
        np.savetxt(
            s,
            np.stack(args, 1),
            delimiter=",",
            comments="",
            header="t_s,B_T,H_Aperm,dBdt_Tpers",
        )
        s.seek(0)
        return s

    x, p, a, count = sample(packed(t, b, h, v))
    assert count == n + 1 and p == 0.01
    assert a == pytest.approx(57 * np.pi, rel=1e-5)
    np.testing.assert_array_equal(
        x, np.stack((t, b, h), 1)[np.arange(SAMPLES) * n // SAMPLES]
    )
    with pytest.raises(ValueError, match="flux units"):
        sample(packed(t, h, b, v))
    with pytest.raises(ValueError, match="derivative"):
        sample(packed(t, b, h, -v))
    with pytest.raises(ValueError, match="unordered"):
        sample(packed(-t, b, h, v))
    with pytest.raises(ValueError, match="columns"):
        sample(BytesIO(b"t,H,B,V\n"))
