import numpy as np
import pytest

import mixing
from scripts import mixing_response as r


def test_pairing_and_replacements():
    x, ids = r.sample(17, 0.75, n=64)
    np.testing.assert_array_equal(x[:, 0, :, :2], x[:, 1, :, :2])
    np.testing.assert_array_equal(x[:, 0, :, 8:], x[:, 1, :, 8:])
    w = r.swap(x, ids)
    for t, pos in ids.items():
        changes = np.any(w[f"one{t}"] != x[:, 0, :t], axis=-1)
        np.testing.assert_array_equal(changes.sum(1), 1)
        np.testing.assert_array_equal(changes.argmax(1), pos)
    cube = w["cube"].reshape(len(x), 16, 4, 12)
    for k in range(16):
        for t in range(4):
            np.testing.assert_array_equal(cube[:, k, t], x[:, (k >> t) & 1, t])


def test_averaging_and_main_effects():
    for amp in (0.75, 3.0):
        theta = mixing.phases(123)
        x, _ = r.sample(14, amp, 32)
        a = x[:, 0]
        results = r.predict(a, amp, theta)
        # One observed command leaves no interaction remainder.
        np.testing.assert_allclose(
            results["additive"][:, 0], mixing.observe(a[:, :1], theta), atol=1e-14
        )
        # Average the unknown first displacement in a two-command forecast independently.
        v = a[:, :2].copy()
        zero = v.copy()
        zero[:, 0, 6:8] = 0
        first = mixing.observe(a[:, :1], theta)
        q = (1 + float(r.characteristic(np.array(amp)))) / 2
        # Spherical marginal via Gauss-Chebyshev with the extra factor 1-z^2.
        node, weight = np.polynomial.chebyshev.chebgauss(80)
        mean = np.zeros(len(a))
        for axis in range(2):
            for z, w in zip(node, weight, strict=True):
                y = zero.copy()
                y[:, 0, axis] += amp * z
                mean += mixing.observe(y, theta) * (1 - z * z) ** 2 * w * 4 / (3 * np.pi)
        np.testing.assert_allclose(
            q * first + mean - results["start"][:, 1], results["additive"][:, 1], atol=1e-13
        )
        assert np.isfinite(results["radii"]).all()


def test_unbiased_walsh_conversion():
    # Average the full design over all independent abscissa pairs for Rademacher inputs.
    digits = np.arange(256)[:, None] >> np.arange(8) & 1
    input_pair = 2 * digits.reshape(256, 2, 4) - 1
    choice = (np.arange(16)[:, None] >> np.arange(4)) & 1
    values = input_pair[np.arange(256)[:, None, None], choice, np.arange(4)]
    a = values.prod(2) + 2 * values[:, :, 0] + 3
    b = 2 * values.prod(2) - values[:, :, 0] + 1
    np.testing.assert_allclose(r.spectrum(a, b), [3, -2, 0, 0, 2])
    np.testing.assert_allclose(r.spectrum(a, a), [9, 4, 0, 0, 1])
    with pytest.raises(ValueError):
        r.walsh(a[:, :4])


def test_end_only_and_paired_metrics():
    import torch
    from scripts import mixing_twins as experiment
    from study.run import configure

    configure()
    torch.manual_seed(48)
    x, ids = r.sample(1409, 3.0, 12)
    words = r.swap(x, ids)
    theta = mixing.phases(191)
    y = {k: experiment.targets(v, theta) for k, v in words.items()}
    for t in r.LENGTHS:
        z = mixing.prefix(words["pair"], t)
        np.testing.assert_array_equal(y["pair"][:, t - 1], mixing.observe(z, theta))
    for kind in experiment.models.MODELS:
        model = (
            (
                experiment.models.General
                if kind in experiment.models.GENERIC
                else experiment.models.Motion
            )(32, kind)
            .double()
            .eval()
        )
        many = experiment.forecasts(model, words["pair"])
        end = experiment.forecasts(model, mixing.prefix(words["pair"], 16))
        np.testing.assert_allclose(many[:, 15], end[:, -1], atol=1e-8)
    good, parts = r.measurements({}, y, y)
    assert all(g["fraction"] == 1 for g in good) and all(g["residual"] == 0 for g in parts)
    blind, _ = r.measurements(
        {}, y, {k: r.predict(v, 3.0, theta)["start"] for k, v in words.items()}
    )
    assert all(g["fraction"] == g["predicted"] == 0 for g in blind)


def test_command_decisions_do_not_require_the_original_gate_at_four():
    from scripts import mixing_twins_summary as comp

    scores, grades = {}, {}
    seeds = tuple(range(20))
    for panel in comp.TASKS:
        for model in comp.t.NAMES:
            for seed in seeds:
                key = seed, panel, model
                grades[key] = (model != "field" or seed > 0, model != "gru")
                for kind, steps in comp.KEYS:
                    scores[(*key, kind, steps)] = {
                        "fraction": 0.9 if model in ("tied", "additive") else 0.01
                    }
    results, comparisons = comp.tests(scores, grades, seeds)
    assert len(results) == 588 and len(comparisons) == 588 * len(seeds)
    full = {(r["candidate"], r["control"], r["t"]): r for r in results if r["changed"] == "pair"}
    assert full["liquid", "minimum", 4]["direction"] == -1
    assert full["tied", "gru", 4]["direction"] == 1
    assert full["tied", "gru", 16]["qualified"] == 0
    assert full["tied", "field", 4]["qualified"] == 19
    assert full["tied", "field", 4]["direction"] == 0
