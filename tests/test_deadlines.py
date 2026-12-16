"""Cross-check the matched histories using the step response integrated from rest."""

import numpy as np
import pytest

from scripts.deadlines import cases, CHANNELS


def response(view, k, u, dt):
    age = k * np.cumsum(dt[..., ::-1], axis=-1)[..., ::-1]
    a = np.exp(-age)
    state = np.stack((1 - a, 1 - a * (1 + age), 1 - a * (1 + age + 0.5 * age**2)), -1)
    return (np.diff(u, axis=-1, prepend=0) * (state @ CHANNELS[view])).sum(-1)


@pytest.mark.parametrize("view", CHANNELS)
@pytest.mark.parametrize("tail", (0, 1))
def test_histories_agree_at_both_times_then_split(view, tail):
    pair = cases(view, 910324, tail, count=25)
    a = pair["x"]
    y = pair["truth"]
    expected = response(view, pair["rate"], a[..., 1], a[..., 2])
    np.testing.assert_allclose(y, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        response(view, pair["rate"], a[..., :-1, 1], a[..., :-1, 2]),
        a[..., -1, 0],
        atol=1e-13,
        rtol=0,
    )
    for i in (0, 1):
        np.testing.assert_array_equal(a[:, :, 0, i, -1, :], a[:, :, 1, 1 - i, -1, :])
        np.testing.assert_allclose(
            expected[0, :, 0, i], expected[0, :, 1, i], rtol=0, atol=1e-13
        )
    first, second = np.diff(y, axis=-1)[..., 0]
    assert np.all(first[:, 0] * second[:, 0] < 0)
    assert np.all(first[:, 1] * second[:, 1] > 0)
    if tail:
        assert np.all(np.ptp(a[..., -2, 1], axis=(2, 3)) == 0)
    assert np.all((0.175 <= a[..., :-1, 2]) & (a[..., :-1, 2] <= 0.325))
    assert np.all(np.abs(a[..., 1]) <= 1)


def test_any_shared_rule_for_short_endpoints_is_at_chance_on_longer_order():
    from scripts.deadlines import measure

    y = cases("third", 910327, 0, count=23)["truth"]
    fixed = measure(y[1], y[0])
    assert fixed["wrong"] == 0.5 and fixed["stable"] == 0 and fixed["reverse"] == 1
    assert fixed["either"] == 1
    ties = measure(y[1], np.zeros_like(y[0]))
    assert ties["wrong"] == 0.5 and ties["either"] == 0.75 and ties["distance"] == 1
    for g in y:
        r = measure(g, g)
        assert r["wrong"] == r["distance"] == r["regret"] == r["either"] == 0


def test_two_calls_use_the_prediction_and_keep_the_command():
    import json
    import torch
    from chains import installed
    from harness import build_model
    from scripts.deadlines import report, TASKS
    from scripts.deadlines_transfer import forecasts
    from src.pilot import ROOT

    cfg = json.loads((ROOT / "configs/chain_a.json").read_text())
    d = cases("third", 910325, 1, count=3)
    with installed(), torch.inference_mode():
        for spec in cfg["models"].values():
            net = build_model(TASKS[0], spec, 32).eval().double()
            pred, half = forecasts(net, d["x"])
            assert len(report(d["truth"], pred)) == 3
            a = torch.from_numpy(d["x"][1, 1, 0, 1]).clone().unsqueeze(0)
            torch.testing.assert_close(net(a)[0, -1, 0], torch.tensor(pred[1, 1, 0, 1]))
            a[0, -1, -1] *= 0.5
            y = net(a)[0, -1, 0]
            torch.testing.assert_close(y, torch.tensor(half[1, 0, 1]))
            b = torch.cat((a, a[:, -1:]), 1)
            b[0, -1, 0] = y
            torch.testing.assert_close(net(b)[0, -1, 0], torch.tensor(pred[2, 1, 0, 1]))


def test_filters_and_training_digest_reproduce(tmp_path):
    from chains import installed
    from harness import TASKS as registry
    from scripts.deadlines import TASKS
    from scripts.deadlines_controls import controls, bank_id, fit
    from study.run import put_data

    with installed():
        a, b = registry[TASKS[0]].batches(910329, 4, 96)["train"]
    assert bank_id(a, b) == put_data(tmp_path, {"train": (a, b)})["train"]["key"]
    coef = fit(a.numpy(), b.numpy())
    p = controls(coef, cases("third", 910329, 0, count=9))
    assert p.shape == (3, 9, 2, 2, 2)
    np.testing.assert_allclose(p[1], p[2], rtol=0, atol=1e-11)


def test_contrasts_include_both_directions_and_penalize_a_failed_fit():
    from itertools import product
    from scripts import deadlines_contrasts as stats

    names = ("a", "b", "c", "d", "e", "f", "g", "h", *stats.ARMS)
    comp = list(stats.comparisons(names))
    assert len(comp) == len(set(comp)) == 1480
    data = {
        ("sensor", 1, m, g, s): {
            "passed": 1,
            "wrong": 0.1 if m == "a" or g == "ordinary" else 0.35,
        }
        for m, g, s in product(names, stats.GRIDS, stats.SEEDS)
    }

    def check(a, g, b, h, expected):
        r = stats.comparison(data, "sensor", 1, a, g, b, h, "wrong")
        stats.holm([r])
        assert stats.direction(r) == expected

    check("a", "ordinary", "threshold", "ordinary", 1)
    check("b", "change", "a", "change", -1)
    check("a", "longer", "a", "equal", 0)
    check("a", "longer", "b", "longer", 1)
    data["sensor", 1, "b", "ordinary", stats.SEEDS[0]]["passed"] = 0
    check("a", "longer", "b", "longer", 0)
