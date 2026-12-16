from itertools import product

import numpy as np
import pytest

import turns
from scripts.turn_reference import estimate, ideal, predict


def test_reference_recovers_signed_rate_and_winding():
    for order, schedule in product(turns.ORDERS, turns.SCHEDULES):
        train = turns.generate(43, order, schedule, "train", 3072)
        test = turns.generate(43, order, schedule, "chain", 32)
        for family, world in product(turns.FAMILIES, turns.WORLDS):
            law = turns.system(43, family, world)
            y = turns.simulate(train, law).astype(np.float32)
            fit, trace = estimate(train, y)
            assert abs(fit[0] - law[1]) < 1e-8
            assert fit[-1] == (law[-1] if schedule == "stagger" else 0.5)
            assert trace["b_trace"].shape == (4, 2)
            assert trace["a_trace"].shape == ((6, 6) if order == "shown" else (0, 6))
            np.testing.assert_allclose(predict(train, fit), y, atol=1e-7, rtol=0)
            if order == "shown":
                expected = predict(test, ideal(law, order, schedule))
                np.testing.assert_allclose(predict(test, fit), expected, atol=5e-6, rtol=0)


def test_exact_ideal_mean_and_reused_ambiguity():
    test = turns.generate(55, "shown", "grid", "chain", 24)
    for family in turns.FAMILIES:
        laws = [turns.system(55, family, w) for w in turns.WORLDS]
        targets = np.stack([turns.simulate(test, v) for v in laws])
        for (o, t), idx in [
            (("hidden", "grid"), [0, 1, 2, 3]),
            (("shown", "grid"), [0, 2]),
            (("hidden", "stagger"), [0, 1]),
            (("shown", "stagger"), [0]),
        ]:
            param = ideal(laws[0], o, t)
            ref = targets[idx].mean(0)
            np.testing.assert_allclose(predict(test, param), ref, atol=1e-13)
            err = abs(predict(test, param, local=True) - ref).max()
            assert (err < 1e-10) == (len(idx) == 1)


def test_reference_rejects_unseen_training_order():
    x = turns.generate(15, "shown", "grid", "random", 24)
    with pytest.raises(ValueError, match="order"):
        estimate(x, np.zeros((24, 4, 1)))
    x = turns.generate(15, "shown", "grid", "train", 24)
    with pytest.raises(ValueError, match="Insufficient A"):
        estimate(x, np.zeros((24, 4, 1)))
    x[:, 0, -1] = 2
    with pytest.raises(ValueError, match="Insufficient B"):
        estimate(x, np.zeros((24, 4, 1)))
