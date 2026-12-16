import numpy as np
import pytest

from scripts import request_scores as r
from scripts import request_contrasts as c
from scripts.request_regions import regions


def test_fixed_requests_can_miss_the_entire_attainable_interval():
    for offset, width, fraction in [
        (0, 0.5, 1),
        (0, 0.15, 0.5),
        (0.8, 0.1, 0),
        (-0.8, 0.1, 0),
        (0.3, 0.3, 0.5),
    ]:
        y = offset + np.linspace(-width, width, 6)[None, :]
        p = -y
        r = regions(y, p)
        assert r["inside_mass"] == pytest.approx(fraction)
        goals = np.linspace(-0.3, 0.3, 200001)
        goals = (goals[:-1] + goals[1:]) / 2
        err = abs(goals[:, None] - y)
        chosen = abs(goals[:, None] - p).argmin(1)
        regret = (err[np.arange(len(goals)), chosen] - err.min(1)) / (2 * width)
        within = (y.min() <= goals) & (goals <= y.max())
        for k, mask in (("inside", within), ("outside", ~within)):
            assert r[k] == pytest.approx((regret * mask).mean(), abs=2e-5)
        assert regions(y, y)["outside"] == 0
    with pytest.raises(ValueError, match="Flat"):
        regions(y * 0, p)


def test_dense_quadrature_for_exact_risk_and_ties():
    rng = np.random.default_rng(5332)
    p = rng.normal(size=(8, 6))
    p[0] = 0
    p[1, 0:3] = 0.1
    p[2, 1::2] = p[2, 0]
    p[3] = p[3, ::-1].copy()
    y = rng.uniform(-1, 1, p.shape)
    perfect = r.score(y, y)
    assert all(x == 0 for x in perfect.values())
    for lo, hi in (
        (np.full((8, 1), -0.3), np.full((8, 1), 0.3)),
        (y.min(1, keepdims=True), y.max(1, keepdims=True)),
    ):
        exact = r.risk(y, p, lo, hi)
        for i in range(8):
            g = np.linspace(lo[i, 0], hi[i, 0], 120001)
            g = (g[:-1] + g[1:]) / 2
            choice = np.abs(p[i] - g[:, None]).argmin(-1)
            assert abs(np.mean(abs(y[i, choice] - g)) - exact[i]) < 1e-4
    assert r.score(y, np.zeros_like(y))["disagreement"] == 0.5
    assert r.score(y, -y)["disagreement"] == 1
    with pytest.raises(ValueError, match="Flat"):
        r.score(np.ones_like(y), p)


def test_correcting_common_shift_and_affine_scale():
    rng = np.random.default_rng(81397)
    y = rng.normal(size=(7, 6))
    common = y + np.arange(7)[:, None]
    x = r.score(y, common)
    assert x["within"] > 0 and x["centered"] < 1e-13 and x["residual"] < 1e-13
    assert x["disagreement"] == 0 and x["offset"] == pytest.approx(x["rmse"])
    p = rng.normal(size=y.shape)
    raw = r.score(y, p)
    transformed = r.score(2 * y + 1, 2 * p + 1)
    for k in raw.keys() - {"fixed"}:
        assert raw[k] == pytest.approx(transformed[k])
    assert raw["rmse"] ** 2 == pytest.approx(raw["offset"] ** 2 + raw["residual"] ** 2)


def test_extreme_forecast_and_known_integral():
    y = np.array([[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]])
    x = r.score(y, np.full_like(y, 3.0))
    assert x["within"] == pytest.approx(0.25)
    assert x["fixed"] == pytest.approx(0.075)
    p = y + 0.2
    assert r.score(y, p)["within"] == pytest.approx(0.01)
    p[0, 0] = np.inf
    with pytest.raises(ValueError, match="Invalid"):
        r.score(y, p)


def test_contrasts_use_all_different_seeds_and_withhold_failed_pairs():
    grid = list(c.cases())
    assert len(grid) == len(set(grid)) == 1220 and len(set(c.SEEDS)) == 32
    t, a, b, k, ref = grid[0]
    d = {
        (t, m, s): dict(passed=1, within_id=float(m == b))
        for s in c.SEEDS
        for m in (a, b)
    }
    result = c.evaluate(d, t, a, b, k, ref)
    assert result["n"] == result["wins"] == 32 and result["benefit"] == 1
    d[t, a, c.SEEDS[-1]]["passed"] = 0
    assert c.evaluate(d, t, a, b, k, ref)["p"] == 1


def test_explorer_uses_all_draws_and_the_exact_action_order(tmp_path):
    from itertools import permutations, product
    from scripts.request_view import build, payload, SEEDS

    means = [
        dict(task=t, model=m, n=32, passed=31, within_id=0.11, within_longer=0.2)
        for t, m in product(r.TASKS, r.METHODS)
    ]
    ex = [
        dict(
            task=t,
            grid=g,
            seed=s,
            order=i,
            u1=u,
            u2=v,
            u3=w,
            truth=i / 6,
            **{m: 0.1 for m in r.METHODS},
        )
        for t, g, s in product(r.TASKS, r.GRIDS, SEEDS)
        for i, (u, v, w) in enumerate(permutations((-1, 0, 1)))
    ]
    out = tmp_path / "test.html"
    data = payload(ex, means)
    assert len(data["series"]) == 20 and all(
        len(p["cases"]) == 32 for p in data["series"]
    )
    assert data["series"][1]["means"][0] == [0.2, 31]
    build(data, out)
    assert "__PAYLOAD__" not in out.read_text()
    ex[1]["order"], ex[2]["order"] = 2, 1
    with pytest.raises(ValueError, match="six valid"):
        payload(ex, means)
