from itertools import product

import numpy as np
import pytest

from scripts import switch_acquisition_summary as sc
from scripts.switch_acquisition_continuation import LIMIT, restart
from scripts.motifs_fit import project


@pytest.mark.parametrize("skew", [False, True])
def test_restart_has_same_certified_objective_on_isotropic_design(skew):
    y = np.random.default_rng(77).normal(size=(4, 4))
    x = np.eye(4) * 0.7
    fit, info = restart(x, y, skew, 2e-6)
    optimum = project(y / 0.7, skew)
    assert info[2] > LIMIT and info[3] <= 4e-12
    assert info[-1] ** 2 <= np.linalg.norm(optimum @ x - y) ** 2 + info[3] + 1e-13
    np.testing.assert_allclose(fit, optimum, atol=5e-6)
    with pytest.raises(ValueError, match="SVD"):
        restart(y, x, skew, 2e-6)


def test_paired_directions_and_joint_gate():
    data = {}
    for p, setting, s in product(sc.PANELS, sc.SETTINGS, sc.SEEDS):
        t, n, m = setting
        x = dict(
            probe=0.2,
            repeat=0.1,
            chain=0.3,
            far=0.5,
            difference=0.3,
            probe_floor=0.6,
            clock_floor=0.02,
            clock=0.18,
            ok=True,
        )
        if p == "sign" and m == "active_full":
            x.update(probe=0.05, repeat=0.07)
        if p == "damping" and m == "weighted" and s == sc.SEEDS[-1]:
            x["ok"] = False
        data[p, t, n, m, s] = x
    tests, draws = sc.compute(data)
    assert len(tests) == 6240 and len(draws) == (234 * 5 + 60 * 4 + 144) * len(sc.SEEDS)
    table = {
        (r["kind"], r["panel"], r["model"], r["control"], r["metric"]): r
        for r in tests
        if r["step"] == r["base_step"] == 1 and r["budget"] == r["base_budget"] == 484
    }
    key = ("paired", "sign", "active_full", "fork_full")
    assert table[*key, "probe"]["direction"] == 1
    assert table[*key, "margin"]["both"]
    assert table[*key, "margin"]["benefit"] == pytest.approx(0.12)
    assert table[*key, "far"]["p"] == 1.0
    assert table["dense", *key[1:], "interaction"]["benefit"] == pytest.approx(0.15)
    assert table["paired", "sign", "weighted", "active_full", "probe"]["direction"] == -1
    for panel, method in (("sign", "weighted"), ("grid_sign", "active_skew")):
        assert table["floor", panel, method, "floor", "probe"]["direction"] == 1
        assert table["floor", panel, method, "floor", "clock"]["direction"] == -1
    unqualified = table["floor", "damping", "weighted", "floor", "probe"]
    assert unqualified["qualified"] == 31 and unqualified["p"] == 1 and not unqualified["direction"]
