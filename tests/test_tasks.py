import math

import pytest
import torch

from src.tasks import CONDITIONS, DIMS, LENGTH, generate, pendulum_step, switching_step


@pytest.mark.parametrize("task", DIMS)
def test_streams_are_local_reproducible_and_separate(task):
    rng = torch.get_rng_state()
    train = generate(task, "train", 16, 42)
    for a, b in zip(train, generate(task, "train", 16, 42), strict=True):
        assert torch.equal(a, b)
    assert torch.equal(rng, torch.get_rng_state())
    assert not torch.equal(train[0], generate(task, "train", 16, 43)[0])
    assert not torch.equal(train[0], generate(task, "id", 16, 42)[0])
    with pytest.raises(ValueError):
        generate(task, "test", 16, 42)
    for split in ("train", *CONDITIONS[task]):
        x, y = generate(task, split, 32, 42)
        assert x.size(-1) == DIMS[task][0]
        assert (x[..., -1] > 0).all()
        if task != "register":
            torch.testing.assert_close(x[:, 1:, : y.size(2)], y[:, :-1], atol=0, rtol=0)


def test_register_labels_and_gaps():
    for split, extra in (("train", 0), ("id", 0), ("gap1", 12), ("gap2", 24)):
        x, y = generate("register", split, 128, 42)
        events = x[..., :-1].argmax(-1)
        assert (x[..., :-1].sum(-1) == 1).all() and (x[..., -1] == 1).all()
        assert events.size(1) == LENGTH + extra
        assert (events[:, 0] < 2).all() and (events[:, LENGTH:] >= 2).all()
        value = events[:, 0]
        for t, event in enumerate(events.unbind(1)):
            value = torch.where(event < 2, event, value)
            assert torch.equal(value, y[:, t])


def test_pendulum_support_and_integrator():
    for split, lo, hi in (("train", 0.75, 1.25), ("k1", 1.5, 1.75), ("k2", 2, 2.25)):
        x, _ = generate("pendulum", split, 64, 1)
        k = x[..., 3]
        assert (k >= lo).all() and (k <= hi).all() and (k == k[:, :1]).all()
        assert (x[..., 4] == 0.1).all() and (x[..., 2].abs() <= 1).all()
    state = torch.tensor([1.0, -0.7], dtype=torch.float64)
    # At zero torque and stiffness, speed decays exponentially under damping alone.
    decay = math.exp(-0.15 * 0.1)
    exact = torch.tensor([1 - 0.7 * (1 - decay) / 0.15, -0.7 * decay], dtype=torch.float64)
    torch.testing.assert_close(pendulum_step(state, 0, 0), exact, atol=1e-12, rtol=0)
    coarse = pendulum_step(state, 0.9, 2.25)
    fine = pendulum_step(state, 0.9, 2.25, substeps=8)
    torch.testing.assert_close(coarse, fine, atol=5e-9, rtol=0)


def test_switching_support_and_censoring():
    bounds = {
        "train": (0.15, 0.35, 2, 4),
        "dt1": (0.4, 0.5, 2, 4),
        "dt2": (0.55, 0.65, 2, 4),
        "dwell1": (0.15, 0.35, 5, 6),
        "dwell2": (0.15, 0.35, 7, 8),
    }
    for split, (low, high, short, long) in bounds.items():
        x, y = generate("switching", split, 32, 42)
        assert (x[:, 0, 0] == 0).all() and (y.abs() <= 1).all()
        assert (x[..., -1] >= low).all() and (x[..., -1] <= high).all()
        for mode in x[..., 2]:
            _, counts = mode.unique_consecutive(return_counts=True)
            assert (counts[:-1] >= short).all() and (counts <= long).all()


@pytest.mark.parametrize("mode,rate", [(0, 0.5), (1, 4.0)])
def test_switching_solution_against_matrix_exponential(mode, rate):
    dt = torch.tensor(0.61, dtype=torch.float64)
    # Matrix exponential of the augmented (y,z,u) system, independent of the scalar formula.
    matrix = torch.tensor([[-2, 2, 0], [0, -rate, rate], [0, 0, 0]], dtype=dt.dtype)
    state = torch.tensor([0.25, -0.1, 0.8], dtype=dt.dtype)
    exact = torch.matrix_exp(matrix * dt) @ state
    observed = torch.stack(switching_step(*state, mode, dt))
    torch.testing.assert_close(observed, exact[:2], atol=1e-12, rtol=0)
