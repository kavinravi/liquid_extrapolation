from itertools import product

import numpy as np
import pytest

from scripts import sector_transfer as s
from scripts import spin_contrasts as c
from scripts.spin_export import choices


def test_table_ties_coins_and_bounds():
    gain = np.broadcast_to([2.0, 1.0, 2.0], (720, 2, 3))
    coefficient = np.broadcast_to([0.0, -1.0, 1.0], gain.shape)
    f = choices(gain, coefficient, np.zeros((720, 2)))
    assert f == [k * 1440 for k in "2922"]
    a = c.decode(f)
    assert not a[[0, 2, 3]].any()
    np.testing.assert_array_equal(a[1], np.broadcast_to(s.LINES[-1], a[1].shape))
    with pytest.raises(ValueError, match="Unavailable"):
        c.decode([f[0]] * 4)
    with pytest.raises(ValueError, match="shape"):
        c.decode(f[:-1])


def test_mixture_arc_has_no_missing_worst_direction():
    angles = np.linspace(0, 2 * np.pi, 130)
    z = np.concatenate((np.exp(1j * angles), [0, -1, 0.1j]))
    for b in (0.25, 0.5, 1.0):
        h = s.arc(b) / 2
        grid = np.exp(1j * np.linspace(-h, h, 4097))
        np.testing.assert_allclose(
            c.minimum(z, h), (z[:, None] * grid).real.min(1), atol=2e-8, rtol=0
        )
        _, mid = s.programs(7122)
        if b == 0.25:
            assert c.center(7122, b)[0, 0, 0] == complex(*mid[0, 0])


@pytest.mark.parametrize("b", (0.25, 0.5))
def test_physical_rotation_and_actual_delay_choices(b):
    seed = 71415
    u, mid = s.programs(seed)
    g, coef = s.policy("midpoint", u, mid, "raw")
    table = c.decode(choices(g, coef, g.argmax(-1)))
    signed = table[..., 0] + 1j * table[..., 1]
    cert, witness = c.correlations(signed * c.center(seed, b).conj(), s.arc(b) / 2)
    np.testing.assert_array_equal(cert, witness)

    observed = np.ones((2, 4))
    j = np.arange(360)
    spin = np.exp(1j * np.deg2rad(j))
    for turn, request, residual in product(
        range(2), range(2), np.linspace(-c.HALF, c.HALF, 9)
    ):
        command = complex(*u[2 * 77, 0, 0]) * np.exp(1j * residual)
        other = (2 * turn - 1) * 1j * command
        contrast = (1j**request) * np.array([other, b * command + (1 - b) * other])
        # For these controls all selected lines lie < 90 degrees from the center.
        physical = signed[:, (77 - j) % 360, turn, request] * spin
        rho = s.R * (physical[:, :, None] * (contrast / abs(contrast)).conj()).real
        scores = np.stack([rho.mean(1).min(1), rho.min(2).mean(1)])
        observed = np.minimum(observed, scores)
    np.testing.assert_allclose(observed, cert, rtol=0, atol=3e-14)


def test_endpoint_bracket_including_inverted_signs():
    rng = np.random.default_rng(55)
    for x in (rng.normal(0.2, 0.5, (4, 360, 2, 2)), np.zeros((1, 360, 1, 1))):
        z = -np.exp(1j * x)
        h = 0.39
        lo, hi = c.correlations(z, h)
        assert (hi - lo <= 2 * 0.00002).all()
        for d in np.linspace(-c.HALF, c.HALF, 49):
            v = z * np.exp(1j * d)
            scores = np.stack((c.minimum(v.mean(1), h), c.minimum(v, h).mean(1)))
            assert (s.R * scores.min((2, 3)) >= lo - 1e-13).all()


def test_sufficient_tangent_and_tight_passive_threshold():
    rho = np.linspace(-1, 1, 10001)
    for x in np.linspace(2**-0.5, 0.99, 41):
        tangent = np.arccos(x) - (rho - x) / np.sqrt(1 - x * x)
        assert (np.arccos(rho) <= tangent + 1e-14).all()
    assert not c.passive_ok(c.BLIND_LOSS)
    assert c.passive_ok(c.BLIND_LOSS - 1e-8)


@pytest.mark.parametrize("varying,deleted", product((False, True), repeat=2))
def test_continuous_spin_matches_the_design_limit(varying, deleted):
    count = 180000
    theta = (np.arange(count) + 0.5) * np.pi / count
    nearest = np.arccos(
        np.clip(np.abs(s.unit(theta) @ s.LINES[int(deleted) :].T).max(1), 0, 1)
    )
    for b in (0.25, 0.50, 1.0):
        h = s.arc(b) / 2
        rho = s.R * (
            np.maximum(0, np.cos(nearest + h))
            if varying
            else np.cos(nearest) * np.cos(h)
        )
        assert c.optimal(b, varying, deleted) == pytest.approx(rho.mean(), abs=3e-10)
    assert c.optimal(0.25, varying, deleted) > 2**-0.5
    assert bool(c.optimal(0.5, varying, deleted) < 2**-0.5) == (deleted and varying)
