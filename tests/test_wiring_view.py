"""The offline controls must preserve the exact ordered comparisons."""

import numpy as np
import pytest

from scripts.wiring_view import margins, pack


def test_packed_curve_matches_arbitrary_angles_and_continuous_gain():
    rng = np.random.default_rng(31415)
    a, b = rng.normal(size=(2, 32, 20, 3, 2))
    model, ref = [(z.swapaxes(-1, -2) @ z)[..., [0, 0, 1], [0, 1, 1]] for z in (a, b)]
    raw = margins(model, ref)
    fits = [{k: str(x[i]) for k, x in raw.items()} for i in range(32)]
    d = np.array(pack(model, ref, fits))
    v = rng.normal(size=(2,))
    v /= np.linalg.norm(v)
    errors = [np.mean(np.sum((z @ v) ** 2, axis=2), axis=1) for z in (a, b)]
    np.testing.assert_allclose(
        d[:, :3] @ [v[0] ** 2, 2 * v[0] * v[1], v[1] ** 2],
        (errors[1] - errors[0]) / raw["scale"],
    )
    small = np.linalg.eigvalsh(b.swapaxes(-1, -2) @ b - a.swapaxes(-1, -2) @ a)[..., 0]
    gamma = 1.37
    exact = np.mean(np.where(small < 0, small * gamma**2, small), axis=1) / raw["scale"]
    np.testing.assert_allclose(d[:, 4] + (gamma**2 - 1) * d[:, 5], exact)
    fits[7]["double"] = "0.0"
    with pytest.raises(AssertionError):
        pack(model, ref, fits)
