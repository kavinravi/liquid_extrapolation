import numpy as np
import pytest

from scripts import peer_scale as p
from shares import responses


@pytest.mark.parametrize("group", p.GROUP)
def test_peer_draws_match_original_continuous_family(group):
    z = p.draw(np.random.default_rng(4438), group, 256)
    k, d, s, f, c = (z[m][:, 0] for m in "kdsfc")
    (cf, diff), (cs, stable) = responses(
        k[:, None], d, s, f, c, novel=group == "novel", train=False
    )
    for name, ref in (("cs", cs), ("cf", cf)):
        np.testing.assert_allclose(z[name][:, 0] - z["e"][:, 0], ref[:, 1], atol=1e-15)
    np.testing.assert_allclose(z["gap"][:, 0], diff[:, 1], atol=1e-15)
    assert (diff[:, 3] < 0).all() and (stable[:, 3] > 0).all()
    risks, computed = p.evaluate(z)
    assert len(risks) == 31 and p.RADIUS < 0.0064
    _, scaled = p.evaluate(
        z | {m: z[m] * np.exp(np.linspace(-5, 5, 256)[:, None]) for m in ("cf", "cs")}
    )
    for name in p.RULES:
        np.testing.assert_array_equal(computed[name], scaled[name])
    # Test both orientations against a direct target and independent lower-median count.
    for j in range(9):
        ref = np.where(z["coin"][j] < 0.5, z["cf"][j, 1:], z["cs"][j, 1:])
        peer = z["w"][j, 1:] * z["gap"][j, 1:] + z["h"][j, 1:]
        v = ref / abs(peer)
        errors = []
        for state in ("cf", "cs"):
            for sign in [1, -1]:
                reading = z["gap"][j, 0] * sign + z["h"][j, 0]
                below = (v < z[state][j, 0] / abs(reading)).sum()
                late = np.sign(reading) * (-1 if below >= 64 else 1)
                errors.append(late != sign * (-1 if state == "cf" else 1))
        assert risks["rank127_late"][j] == np.mean(errors)


def test_gain_prior_overlap_and_ties():
    a = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 0.0, 1.0])
    b = np.array([1.0, 2.0, 4.0, 8.0, -2.0, 1.0, -1.0])
    np.testing.assert_allclose(p.lower(a, b, 4), [0.5, 0.25, 0.0, 0.0, 0.25, 0.0, 0.0])
    c = np.ones((5, 128))
    choices = p.decisions(c, c, c[:, :2], c[:, 1:], c[:, 1:] * 0.3)
    assert not any(x.any() for x in choices.values())
