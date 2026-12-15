import numpy as np
import pytest

from scripts.spacing import K, compressed, locations, panel


def test_discrete_cuts_and_transfer():
    n = 511
    x = np.random.default_rng(1314).normal(size=(n, 5))
    for gain in (0.01, 2, 20):
        for d in (8, 32, 128):
            cuts = locations(n, gain**2, d, 8, d)
            assert len(cuts) == min(n - cuts[0], d // 2) + 1
            result = compressed(x, gain, cuts)
            v = np.array([-1, 1])
            state = np.full((2, x.shape[1]), 0.5)
            for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
                t = K * np.arange(1, stop - start + 1) / n
                scale = gain / np.sqrt(n) / np.sinh(t[-1])
                means = scale * (
                    v[:, None, None] * np.sinh(t[-1] - t) + v[None, :, None] * np.sinh(t)
                )
                logp = means @ x[start:stop] - np.sum(means**2, axis=-1, keepdims=True) / 2
                probs = (1 + np.outer(v, v) * np.exp(-t[-1])) / 2
                matrix = probs[:, :, None] * np.exp(logp - logp.max((0, 1)))
                state = np.einsum("ijt,it->jt", matrix, state)
                state /= state.sum(0)
            np.testing.assert_allclose(result["out"], state[1] - state[0], atol=2e-13)
    with pytest.raises(ValueError):
        locations(n, 3, 32, 0, 32)


def test_fresh_panel():
    rng = np.random.default_rng(2060)
    z = rng.normal(size=(256, 8))
    bank, rows = panel(z, rng.random(z.shape), rng.normal(size=(2, 2)), 0.5, 1200)
    assert len(rows) == 25 * 3 * 8
    assert all(r["rank"] <= r["d"] and r["excess"] >= 0 for r in rows)
    assert bank["c0_8_out"].shape == (8, 8)
    assert all(r["full"] == 0 for r in rows if r["kind"] == "known")
