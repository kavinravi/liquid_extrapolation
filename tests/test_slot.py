import numpy as np
import pytest

from scripts import sector_transfer as s, slot_export as slot
from scripts.spin_export import choices


@pytest.mark.parametrize("method", ("second", "midpoint"))
def test_known_geometry_is_indifferent_to_the_virtual_timestamp(method):
    u, mid = s.programs(9181)
    gain, c = s.policy(method, u, mid, "raw")
    direct = choices(gain, c, gain.argmax(-1))
    for name, (g, v) in zip(slot.METHODS, slot.variants(gain, c), strict=True):
        rows = choices(g, v, g.argmax(-1))
        if name == "wrong":
            assert rows != direct
        else:
            assert rows == direct
            np.testing.assert_allclose(v, c, atol=2e-15, rtol=0)


def test_angle_change_preserves_physical_joint_measurement():
    u, _ = s.programs(63610)
    # The equivalent experiment rotates the gain and future program together.
    rng = np.random.default_rng(900)
    for i in range(3):
        for a in range(3):
            t = np.pi * (a - i) / 3
            rot = s.unit(np.array([t, t + np.pi / 2]))
            gain = rng.normal(size=2)
            np.testing.assert_allclose(
                (gain @ rot) @ s.LINES[a], gain @ s.LINES[i], atol=2e-15
            )
            m = slot.transform(
                np.broadcast_to(np.arange(360).repeat(2)[:, None, None], (720, 2, 3)), a
            )
            j = m[:, 0, i] * 2 + np.arange(len(m)) % 2
            np.testing.assert_allclose(
                u[j] @ (gain @ rot), u @ gain, atol=4e-15, rtol=1e-14
            )


def test_intervention_separates_temporal_distortion():
    u, mid = s.programs(815)
    g, c = s.policy("midpoint", u, mid, "raw")
    reference = choices(g, c, g.argmax(-1))
    shifted = g * [1, 250, 0.01]
    assert choices(shifted, c, shifted.argmax(-1)) != reference
    for a, v in list(slot.variants(shifted, c))[:4]:
        assert choices(a, v, a.argmax(-1)) == reference


def test_reject_negative_variance():
    g = np.ones((720, 2, 3))
    with pytest.raises(ValueError):
        next(slot.variants(-g, g))


@pytest.mark.parametrize("method", ("second", "midpoint"))
def test_deterministic_guarantee_survives_rounding(method):
    from scripts import slot_contrasts as q

    u, mid = s.programs(9944)
    gain, coeff = s.policy(method, u, mid, "raw")
    lines = q.spin.decode(choices(gain, coeff, gain.argmax(-1)))
    x = q.deterministic(lines, q.spin.center(9944, 0.25))
    delta = np.exp(1j * np.array([q.spin.HALF, -q.spin.HALF]))
    centers = q.spin.center(9944, 0.25)[..., None] * delta
    directions = np.stack((centers.real, centers.imag), -1)
    rho = s.worst(lines[0, ..., None, :], directions)
    assert x == pytest.approx((1 - rho.min()) / 2, abs=1e-12)
    assert bool(x < q.BLIND_LOSS) == (method == "midpoint")
