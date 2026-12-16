import numpy as np
import pytest
import torch

from early import Predictor, installed, population, summary, TRAIN, SLOPE
from harness import TASKS, evaluation
from harness.tasks import validate_bank
from scripts.early_controls import controls, linear_minimum
from scripts.crossover import LAWS, panel


def test_no_reversal_and_no_extrapolation_examples_in_training():
    assert max(TRAIN) <= 0.4
    with installed():
        a = TASKS["early_test"].batches(91183, 64, 4096)
        b = TASKS["early_dev"].batches(91183, 64, 4096)
        assert set(b) == {"id", "short", "train"}
        validate_bank(TASKS["early_test"], a)
        for k in b:
            for x, y in zip(a[k], b[k], strict=True):
                assert torch.equal(x, y)
        x, y = a["train"]
        assert x[:, :, -1].sum(1).max() <= 0.4
        assert (y[:, 0, 0] * y[:, 1, 0] >= 0).all()
        assert (y[:, 1, 0] != 0).all()
        f = a["id"][1][:, -1, 0] * a["long"][1][:, -1, 0]
        assert (f < 0).float().mean() == 0.5
        for k, c in (("half_", 0.5), ("double_", 2.0)):
            for grid in ("id", "long"):
                q, z = a[k + grid]
                assert torch.equal(q[:, :, 0], a[grid][0][:, :, 0] * c)
                assert torch.equal(z, a[grid][1] * c)
        with pytest.raises(ValueError):
            TASKS["early_test"].batches(5, 10)


def test_known_laws_sign_assignment_and_two_reading_acquisition():
    seed, n = 98009, 32
    rng = np.random.default_rng([959204, seed])
    params = (
        rng.uniform(1.1, 2, n),
        rng.uniform(2.8, 4.6, n),
        rng.uniform(0.43, 0.57, n),
        rng.normal(size=(n, 2)),
    )
    x, first, y = population(seed, n)
    expected = []
    for law in LAWS:
        for target, pulse, _ in panel(law, params):
            for sign in (1, -1):
                expected.append((pulse[:, :2] * sign, target[:, [0, 1, 2]] * sign))
    obs, ans = (np.concatenate(v) for v in zip(*expected, strict=True))
    np.testing.assert_allclose(
        x, obs + 0.005 * np.tile(params[-1], (16, 1)), atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(first[:, 0], obs[:, 0], atol=1e-14)
    np.testing.assert_allclose(y[:, [0, 2, 3], 0], ans)
    np.testing.assert_allclose(y[:, 1, 0], obs.sum(1), atol=1e-14)
    np.testing.assert_allclose(
        y[:, 1, 1],
        (y[:, 1, 0] - population_at_375(params, n)) * (SLOPE / 0.025),
        atol=1e-13,
    )
    np.testing.assert_array_equal(
        x.reshape(4, 2, 2, n, 2)[3, 0], x.reshape(4, 2, 2, n, 2)[3, 1]
    )


def population_at_375(params, n):
    from scripts.crossover import branch

    out = []
    for law in LAWS:
        for order in ("flip", "stable"):
            a, b = branch(law, params, order, [0.375])
            out.extend(((a - b).reshape(n), (b - a).reshape(n)))
    return np.concatenate(out)


@pytest.mark.parametrize(
    "arm", ["mlp", "liquid", "affine", "gru", "swiglu", "cfc", "liquid_const", "delta"]
)
def test_model_symmetry_causality_and_learning(arm):
    with installed():
        t = TASKS["early_test"]
        x, y = t.batches(98111, 32, 16)["train"]
        torch.manual_seed(777)
        net = Predictor(t, 16, arm=arm, odd=True)
        evaluation.check_model(net, t, x)
        evaluation.check_training(net, t, x)
        q = x.clone()
        q[:, :, 0] *= -1
        torch.testing.assert_close(net(q), -net(x), rtol=0, atol=1e-7)
        (net(x) - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
        )


def test_linear_limit_with_ties_zero_duplicate_and_opposite_readings():
    rng = np.random.default_rng(999)
    g = np.arange(-42, 43)
    w = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    for _ in range(10):
        q = rng.integers(-4, 5, (30, 2)).astype("f")
        q[:6] = [[0, 0], [0, 1], [0, -1], [2, 2], [1, 1], [-3, -3]]
        y = rng.choice([1, -1], len(q))
        loss = 0.5 * (1 - np.sign(q @ w.T) * y[:, None])
        assert linear_minimum(q, y) == loss.mean(0).min()
    with pytest.raises(ValueError):
        linear_minimum(q, np.zeros(len(q)))


def test_reference_and_horizon_decisions():
    with installed():
        bank = TASKS["early_test"].batches(94123, 256, 2048)
    target = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
    models, limits = controls(bank)
    assert limits["linear"] >= 0.125
    for name, raw in models.items():
        s = summary(raw, target)
        if name != "nearest":
            assert s["project_long"]["error"] >= limits["linear"]
        assert s["long"]["transport"] == 0.5
        assert s["project_long"]["order"] == s["long"]["order"]
        assert s["project_long"]["rmse"] == pytest.approx(s["long"]["rmse"])
    s = summary(target, target)
    assert s["long"]["order"] == s["long"]["either"] == 0
    assert s["id"]["rmse"] == 0
    p = target["id"][:, -1, 0].astype(float) + 0.4 / SLOPE * target["id"][:, -1, 1]
    assert s["project_long"]["error"] == np.mean(
        np.sign(p) != np.sign(target["long"][:, -1, 0])
    )


def test_bounds_cases_and_fields():
    from scripts.early_contrasts import BASELINES, FIELDS, hypotheses, direction

    cases = list(hypotheses(tuple("model" + str(i) for i in range(16))))
    assert len(cases) == len(set(cases)) == 3832
    assert not any(a in BASELINES and k == "long_error" for a, b, k, j in cases)
    with installed():
        t = TASKS["early_test"]
        small = t.batches(815, 4, 4)
        validate_bank(t, small)
        target = {k: y.numpy() for k, (_, y) in small.items() if k != "train"}
        results = summary(target, target)
    assert set(FIELDS) == {(g, k) for g, r in results.items() for k in r}
    r = dict(
        n=32,
        qualified=32,
        wins=31,
        ties=0,
        metric="project_long_error",
        reference_metric="linear",
        low=0.01,
        high=0.02,
        p_holm=0.01,
        benefit=0.015,
    )
    assert direction(r) == 1
    assert not direction(r | {"qualified": 31})
    assert not direction(r | {"reference_metric": "chance"})
    assert (
        direction(r | {"wins": 0, "high": -0.01, "low": -0.02, "benefit": -0.015}) == -1
    )
