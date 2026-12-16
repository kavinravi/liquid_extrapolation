import numpy as np
import pytest

from scripts import flow_rates as fr


def test_switching_clocks_are_smooth_area_preserving_flows():
    # The lower bound in notes/flow_transfer.md in unwrapped coordinates.
    rng = np.random.default_rng(42994)
    x, y = rng.random((2, 512))
    for j in (1, 3, 49):
        w = 0.035 / j**2

        def flow(x, y, t):
            return x + t, y + w * (np.sin(2 * np.pi * j * (x + t)) - np.sin(2 * np.pi * j * x))

        a, b = rng.uniform(0, 3, 2)
        np.testing.assert_allclose(flow(x, y, a + b), flow(*flow(x, y, b), a), atol=2e-15)
        _, y1 = flow(x, y, 1)
        np.testing.assert_allclose(y1, y, atol=1e-15)
        p = np.arange(127) / 127
        _, d = flow(p, 0, b)
        np.testing.assert_allclose(np.mean(d**2), 2 * w * w * np.sin(np.pi * j * b) ** 2)
        v = (flow(p, 0, 1e-7)[1] - flow(p, 0, -1e-7)[1]) / 2e-7
        np.testing.assert_allclose(np.mean(v**2), 2 * (np.pi * j * w) ** 2, rtol=4e-9)


@pytest.mark.parametrize("m,q", [(1, 33), (2, 9), (3, 6), (4, 4)])
def test_divisibility_and_distance(m, q):
    j = np.arange(1, q**m + 1)
    B = fr.matrix("state", q, m, j)
    np.testing.assert_allclose(
        B, abs(np.exp(2j * np.pi * j / q ** np.arange(1, m + 1)[:, None]) - 1) ** 2, atol=1e-12
    )
    assert np.all(B[:, -1] == 0)
    d = B.mean(0) / 4
    assert d[:-1].min() >= 4 / (m * q * q) - 1e-15
    assert np.all(d[: len(j) // 2] >= 4 * j[: len(j) // 2] ** 2 / (m * q ** (2 * m)) - 1e-15)


def fractions(name, q, m):
    if name == "golden":
        return np.array([fr.GOLD])
    if name == "uniform":
        return (np.arange(41) + 0.5) / 41
    if name == "quarters":
        return np.arange(1, 4) / 4
    return 1.0 / q ** np.arange(1, m + 1)


def test_rates_against_exact_phase_integration():
    # Integrate the single-observation complex estimator on a fine periodic grid.
    n, s = 768, 2
    x = np.arange(193) / 193
    for name, q, m in fr.schedules(n, s, "labels"):
        times = fractions(name, q, m)
        for r in list(fr.curve(n, s, name, q, m))[:6]:
            j = np.arange(1, r["cut"] + 1)
            a = np.exp(2j * np.pi * times[:, None] * j) - 1
            denom = np.mean(abs(a) ** 2, axis=0)
            for metric, power in (("state", 0), ("velocity", 2)):
                k = int(r[metric + "_mode"])
                assert k <= 20
                y = (
                    np.sqrt(2)
                    / k**s
                    * (
                        np.cos(2 * np.pi * k * (x[None, :] + times[:, None]))
                        - np.cos(2 * np.pi * k * x)
                    )
                )
                F = (np.exp(-2j * np.pi * j[:, None] * x) * a.conj()[:, :, None]) / denom[:, None]
                term = F * y[:, None, :]
                var = term.var(axis=-1) + np.mean(abs(F) ** 2, axis=-1)
                noise = 2 * j**power @ var.mean(0) / n
                total = noise + (k ** (power - 2 * s) if k > len(j) else 0)
                np.testing.assert_allclose(total, r[metric], rtol=2e-13)


def test_population_upper_tail_and_design_choice():
    for s in (2, 3):
        n = 6 * 2**16
        for args in fr.schedules(n, s, "population"):
            name, q, m = args
            stat = fr.population(n, s, *args)
            j = np.arange(1, 3 * stat["limit"] + 1)
            t = fractions(name, q, m)
            d = (np.sin(np.pi * t[:, None] * j) ** 2).mean(0) if m else np.full(len(j), 0.5)
            v = np.minimum(j.astype(float) ** (-2 * s), 1 / n / np.maximum(d, 1e-30))
            np.testing.assert_allclose(
                [stat["state"], stat["velocity"]], [v.max(), (v * j * j).max()]
            )
            if name in ("half", "quarters"):
                assert stat["state_mode"] == stat["velocity_mode"] == q
