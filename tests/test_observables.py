import numpy as np
import pytest
import torch

import plants
from harness import TASKS
from harness.tasks import validate_bank
from observables import installed, rates, simulate, DESIGNS


@pytest.mark.parametrize("law", ["lag", "valve"])
def test_observation_preserving_reset_and_true_cancellations(law):
    g = np.random.default_rng(2)
    seed = 194
    u = g.uniform(-1, 1, (14, 7))
    u[:, 2] = u[:, 1]
    dt = g.uniform(0.16, 0.68, u.shape)
    a, b = rates(seed)
    assert a == 2 * b
    for pct in (0, 25, 50, 75, 100):
        _, keep = simulate(law, "keep" + str(pct), seed, u, None, dt)
        _, reset = simulate(law, "reset" + str(pct), seed, u, None, dt)
        assert torch.equal(keep[:, 0], reset[:, 0])
        if not pct or (law == "lag" and pct == 50):
            torch.testing.assert_close(keep, reset, atol=1e-7, rtol=0)
        else:
            assert (keep - reset).abs().max() > 0.002
        # Either one long hold or two identical successive commands.
        for j in (1, 2):
            w = reset[:, 0, 0].numpy().astype(float)
            y, z = plants.advance(law, w, w, u[:, 1], 0, dt[:, 1 : j + 1].sum(1), a, b)
            np.testing.assert_allclose(
                reset[:, j, 0].numpy(), (pct * y + (100 - pct) * z) / 100, atol=1e-7
            )


def test_unobservable_extra_mode_is_exactly_first_order():
    original = plants.simulate
    with installed():
        assert len(TASKS) == len(DESIGNS) == 17
        seed = 69516
        for name, task in TASKS.items():
            bank = task.batches(seed, 18, 16)
            validate_bank(task, bank)
            for k in ("id", "longer", "equal", "uneven"):
                x, y = bank[k]
                if name in ("mixsensor_lag_keep50", "mixsensor_lag_keep0"):
                    a, b = rates(seed)
                    old, drive, dt = x.double().unbind(-1)
                    rate = b if name.endswith("keep50") else a
                    expected = drive + (old - drive) * torch.exp(-rate * dt)
                    torch.testing.assert_close(
                        expected, y[..., 0].double(), atol=1e-7, rtol=0
                    )
                if k in ("equal", "uneven"):
                    torch.testing.assert_close(y[:, 1::2], bank["longer"][1])
    assert plants.simulate is original
    with pytest.raises(ValueError):
        simulate("lag", "keep101", 0, None, None, None)
