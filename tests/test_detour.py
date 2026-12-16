"""Check the physical equivalences independently, plus fit pairing and scoring."""

from itertools import product
import numpy as np
import pytest

from scripts import detour_contrasts as c
from scripts.detour import CHANNELS, PATHS, histories


@pytest.mark.parametrize("view", CHANNELS)
def test_histories_are_physically_equivalent(view):
    paths = dict(histories(view, 815223, 47))
    assert tuple(paths) == PATHS
    for tag, item in paths.items():
        x = item["x"]
        u = x[..., 1]
        ref = paths["large" if tag.startswith("large") else "small"]
        np.testing.assert_allclose(item["state"], ref["state"], rtol=0, atol=2e-13)
        np.testing.assert_array_equal(item["truth"], ref["truth"])
        np.testing.assert_array_equal(x[..., 8, :], paths["large"]["x"][..., 8, :])
        assert np.all(abs(u) <= 1)
        # Sum all changes in level times the step response at their ages.
        t = item["rate"] * np.cumsum(x[..., ::-1, 2], axis=-1)[..., ::-1]
        a = np.exp(-t)
        y = (
            np.stack((1 - a, 1 - a * (1 + t), 1 - a * (1 + t + t * t / 2)), axis=-1)
            @ CHANNELS[view]
        )
        np.testing.assert_allclose(
            (np.diff(u, axis=-1, prepend=0) * y).sum(-1),
            item["truth"],
            rtol=0,
            atol=2e-13,
        )
        if tag.endswith("noise"):
            diff = u - paths[tag.removesuffix("_noise")]["x"][..., 1]
            np.testing.assert_allclose(abs(diff).max(axis=-1), 0.32, rtol=0, atol=1e-14)
        gap = np.diff(item["truth"], axis=-1)[..., 0]
        assert np.all((gap[0] * gap[1] < 0) == [True, False])
        if tag == "shared":
            assert np.ptp(u[..., -2], axis=(2, 3)).max() == 0

    def delta(p):
        return np.diff(paths[p]["truth"], axis=-1)[..., 0]

    ratio = paths["small"]["scale"] / paths["large"]["scale"]
    assert np.all((ratio > 0) & (ratio < 1))
    np.testing.assert_allclose(
        delta("large") * ratio[None, :, None], delta("small"), rtol=0, atol=1e-13
    )


def test_short_long_change_and_eligibility():
    assert len(set(c.contrasts())) == 3120
    d = {
        ("t", m, s, p, g): dict(
            passed=1, wrong=0.2 if m == "a" or g == "ordinary" else 0.4
        )
        for m, s, p, g in product(("a", "b"), c.SEEDS, PATHS, c.GRIDS)
    }

    def decision(b, h):
        r = c.contrast(d, "t", "a", "large", h, b, "large", h, "wrong")
        c.holm([r])
        return c.direction(r)

    assert decision("threshold", "ordinary") == 1
    assert decision("b", "change") == 1
    assert decision("b", "ordinary") == 0
    d["t", "a", c.SEEDS[7], "large", "equal"]["passed"] = 0
    assert decision("b", "change") == 0
