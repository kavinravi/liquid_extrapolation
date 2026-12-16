from itertools import product

import numpy as np
import pytest
import torch

import surfaces as sf
from harness import TASKS
from harness.plan import load_config
from harness.runner import initialize


def test_surface_fields_labels_and_short_paths():
    seed = 35558
    shape, r, p = sf.system(seed)
    assert sf.system(seed + 1) != sf.system(seed)
    x, sign, z, flips = sf.generate(seed, 12, "train")
    key, _, _, _, u, v, h = x[0].astype(float).T
    np.testing.assert_allclose(sf.field(shape, u, -v), -sf.field(shape, u, v), atol=1e-14)
    assert sorted(x[:, 0, -1]) == [sf.H0] * 6 + [2 * sf.H0] * 6
    raw = sf.field(shape, *(2 * z[:2] - 1))
    shift = sf.G * np.sqrt(sf.H0) * (x[..., -1].astype(float) / sf.H0) ** p * raw
    np.testing.assert_array_equal(x[..., 0], np.where(2 * z[2] - 1 < sign * np.tanh(shift), 1, -1))
    for old, new in zip((x, sign, z, flips), sf.generate(seed, 12, "train"), strict=True):
        np.testing.assert_array_equal(old, new)
    assert not np.array_equal(z, sf.generate(seed, 12, "id")[2])
    y = sf.posterior(seed, x)[0]
    for n in range(1, 7):
        paths = np.array(list(product([-1, 1], repeat=n)))
        mass = np.prod(1 + np.exp(-r * h[1:n]) * paths[:, 1:] * paths[:, :-1], axis=1)
        amount = sf.G * np.sqrt(sf.H0) * (h[:n] / sf.H0) ** p * sf.field(shape, u[:n], v[:n])
        mass *= np.prod(1 + key[:n] * paths * np.tanh(amount), axis=1)
        np.testing.assert_allclose(y[n - 1], mass @ paths[:, -1] / mass.sum(), atol=1e-14)


@pytest.mark.parametrize(
    "models",
    [
        ("scalar", "fixed", "pivot", "high", "thirds", "fast_pivot", "rms", "fast_rms"),
        ("mlp", "mlp_pivot", "mlp_rms", "mlp_fixed"),
        ("pivot_linear", "rms_linear"),
        ("pivot_learn", "rms_learn"),
    ],
)
def test_identical_initial_predictions(models):
    with sf.installed():
        task = TASKS["surfaces_random"]
        cfg = load_config("configs/surface_pilot.json")
        x = task.batches(35871, 4)["uneven"][0]
        outputs = [initialize(task, cfg["models"][m], 32, 473, "cpu")(x).detach() for m in models]
        for y in outputs[1:]:
            torch.testing.assert_close(y, outputs[0], rtol=0, atol=2e-6)
        with pytest.raises(ValueError):
            task.batches(77, 4, case_seed=14)


def test_rms_energy_and_tangent():
    p = torch.linspace(0.25, 0.75, 11, dtype=torch.double, requires_grad=True)
    weight = sf.anchor(p, "rms")
    val = weight**2 * (1 + 2 ** (2 * p))
    torch.testing.assert_close(val, torch.full_like(val, 3))
    torch.testing.assert_close(
        torch.autograd.grad(val.sum(), p, retain_graph=True)[0], torch.zeros_like(p)
    )
    delta = weight - sf.anchor(p, 2 / 3)
    assert abs(torch.autograd.grad(delta.sum(), p)[0][5]) < 1e-12


@torch.no_grad()
def test_reference_after_power_moves():
    with sf.installed():
        task = TASKS["surfaces_random"]
        original = load_config("configs/surface_replication.json")
        corrected = load_config("configs/surface_midpoint.json")
        for key in ("training", "seeds", "eval_size", "tasks"):
            assert original[key] == corrected[key]
        for arm, old, strength in (
            ("pivot", "scalar", 1),
            ("mid_linear", "pivot_linear", 0),
            ("mid_learn", "pivot_learn", "learn"),
        ):
            x = torch.tensor([[0.4, 0.6], [-0.9, 0.32]], dtype=torch.double)
            values = []
            for cfg, model in [(original, old), (corrected, arm)]:
                net = initialize(task, cfg["models"][model], 32, 415, "cpu").double()
                assert net.base.strength == strength
                net.score.exponent.fill_(0.21)
                values.append(net.score(x))
            assert not torch.allclose(*values)
            torch.testing.assert_close(values[1], values[0] * sf.anchor(net.score.power(), 0.5))
