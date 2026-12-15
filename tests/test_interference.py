from collections import Counter

import numpy as np
import pytest
import torch
from exchange import simulate as previous
from harness import TASKS
from harness.evaluation import check_model, check_training
from harness.tasks import validate_bank
from interference import HALF, calibration, installed, parameters, simulate
from interference.models import Model, first_switch, motion, rollout


@pytest.mark.parametrize("k", (4, 6, 8, 16, 24))
def test_identical_windows_and_distinct_information(k):
    blind, cross = (
        calibration(np.random.default_rng(5), 120, key, k) for key in ("blind", "cross")
    )
    for i in range(0, len(blind), 4):
        for length in (k - 3, k - 2):
            for j in range(k + 2 - length):
                a, b = (
                    Counter(row[j : j + length].tobytes() for row in x[i : i + 4])
                    for x in (blind, cross)
                )
                assert (a != b) == (length == k - 2 and j == 1)
    u, v = np.triu_indices(k, 1)
    # The unknown long pairs lie in the null space of their incidence matrix.
    for length, nullity in ((k - 2, 0), (k - 3, 2 if k == 4 else 1)):
        unseen = (np.eye(k)[u] + np.eye(k)[v])[v - u >= length]
        assert len(unseen) - np.linalg.matrix_rank(unseen) == nullity
    assert np.array_equal(np.sort(blind[..., 5], axis=1), np.sort(cross[..., 5], axis=1))
    assert not np.array_equal(blind, cross)
    beta, _ = parameters("anchor", 0)
    for x, rank in [(blind, 2), (cross, 3)]:
        y, terms, path = simulate(x, (beta, 0))
        assert np.array_equal(terms[:, :-1], np.zeros_like(terms[:, :-1]))
        np.testing.assert_allclose((abs(path) ** 2).sum(-1), 2, atol=1.0e-12, rtol=0)
        assert (np.linalg.matrix_rank(terms[:, -1].reshape(-1, 4, 3), tol=1.0e-12) == rank).all()
        foil = simulate(x, (beta * [-1, 1, 1], 0))[0]
        assert np.array_equal(y, foil) == (rank == 2)
        w = torch.tensor(beta, requires_grad=True)
        obs = motion(torch.from_numpy(x).double(), w.expand(*x.shape[:2], 3))
        np.testing.assert_allclose(obs.detach()[..., 0].numpy(), y, atol=1.0e-12, rtol=0)
        obs.square().sum().backward()
        assert (w.grad[0].item() == 0) == (rank == 2)


@pytest.mark.parametrize("design", ("blind", "cross", "random"))
def test_banks_and_special_cases(design):
    with installed():
        t = TASKS["interference_mix_" + design]
        bank = t.batches(221, 16, 64, case_seed=123)
        validate_bank(t, bank)
        beta, bend = parameters("mix", 221)
        for example in ("train", "wide", "small8", "large16", "nominal", "large_repeat"):
            x = bank[example][0].double()
            y, _, _ = simulate(x.numpy(), (beta, bend))
            b = torch.tensor(beta).expand(*x.shape[:2], 3)
            np.testing.assert_allclose(motion(x, b).numpy()[..., 0], y, rtol=0, atol=2.0e-11)
            z = x.numpy().copy()
            z[:, 0, :2] *= HALF
            for i, clock in enumerate(("state", "power", "local")):
                law = (np.zeros(2), -0.52, 1.05)
                ref = previous(z, law, clock=clock)
                yy, terms, path = simulate(x.numpy(), (np.eye(3)[i] * law[1], law[2]))
                for a, r in zip((yy, terms[..., i] + 1, path), ref, strict=True):
                    np.testing.assert_allclose(a, r, rtol=0, atol=1.0e-11)


@pytest.mark.parametrize("k", (1, 2, 3, 4, 5, 6, 19))
def test_optimized_path_and_gradient(k):
    rng = np.random.default_rng(k)
    x = calibration(rng, 64, "cross")[:, np.r_[np.zeros(k, int), -1]].astype(float)
    x[..., 4:] = rng.uniform(0.2, 1.0, x[..., 4:].shape)
    x = torch.tensor(x)
    beta = torch.tensor(rng.uniform(-0.9, 0.9, (*x.shape[:2], 3)), requires_grad=True)
    y, ref = first_switch(x, beta), rollout(x, beta)
    torch.testing.assert_close(y, ref, atol=1.0e-11, rtol=0)
    dy, dr = (torch.autograd.grad(u.sum(), beta)[0] for u in (y, ref))
    torch.testing.assert_close(dy, dr, atol=1.0e-10, rtol=0)


@pytest.mark.parametrize(
    "kind",
    (
        "plain_gru",
        "plain_liquid",
        "swiglu",
        "cfc",
        "scan_affine",
        "shared",
        "memory",
        "state",
        "power",
        "local",
    ),
)
def test_controls(kind):
    with installed():
        t = TASKS["interference_anchor_cross"]
        model = Model(t, 16, kind=kind)
        batch = t.batches(9, 16, 16)
        check_training(model, t, batch["train"][0])
        for key in ("id", "large8"):
            check_model(model, t, batch[key][0])
        y = model(batch["train"][0])
        y.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_invalid():
    with pytest.raises(ValueError):
        calibration(np.random.default_rng(), 7, "cross", 2)
    with pytest.raises(ValueError):
        parameters("bad", 17)
