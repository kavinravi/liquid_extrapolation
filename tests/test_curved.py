"""Check the two additional sensors independently of the training and replay loops."""

from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
import torch

import curved
import feature
import harmonic
from harness import TASKS
from scripts import feature_scores, harmonic_scores


@pytest.mark.parametrize("law", ("local", "poly"))
def test_marginals_sampler_and_posterior(law):
    nodes, weights, score = harmonic_scores.grid(law, 64)
    x0, y0 = nodes.numpy().T
    target = (
        7
        * np.polynomial.legendre.legval(x0, [0, 0, 0, 1])
        * np.polynomial.legendre.legval(y0, [0, 0, 0, 1])
        if law == "poly"
        else 5**1.5 * x0 * y0 * np.exp(-(x0**2 + y0**2))
    )
    np.testing.assert_allclose(score, target, atol=1e-14)
    dep = weights * np.tanh(0.5 * target)
    for axis in (0, 1):
        np.testing.assert_allclose(dep.reshape(len(np.unique(x0)), -1).sum(axis), 0, atol=1e-14)
    assert ((weights * target) @ (x0 * y0) > 0.05) == (law == "local")

    with curved.installed():
        task = TASKS["feature_" + law]
        bank = task.batches(189, 6, 8)
        inputs, sign, z, _ = curved.generate(law, 189, 8, "train")
        np.testing.assert_array_equal(inputs, bank["train"][0].numpy())
        np.testing.assert_array_equal(sign, bank["train"][1][..., 0].numpy())
        assert z.shape == (3, *sign.shape)
        u, v, t = z
        u, v = (u, 2 * v - 1) if law == "poly" else (abs(u), v)
        a = (inputs[..., :4] @ np.array(feature.GAINS)) * np.sqrt(inputs[..., -1].astype(float))
        p = 1 / (1 + np.exp(-2 * sign * a * curved.score(law, u, v)))
        np.testing.assert_array_equal(inputs[..., 4], np.where(t < p, u, -u).astype("f"))
        np.testing.assert_array_equal(inputs[..., 5], v.astype("f"))

        x = inputs[:, :5].astype(float)
        h = x[..., -1]
        a = (x[..., :4] @ feature.GAINS) * np.sqrt(h)
        path = np.array(list(product((-1, 1), repeat=x.shape[1])))
        corr = path[:, 1:] * path[:, :-1]
        transition = 1 + np.exp(-2 * h[:, None, 1:]) * corr
        tilt = np.tanh(a * curved.score(law, *x[..., 4:6].transpose(2, 0, 1)))
        mass = transition.prod(-1) * (1 + path * tilt[:, None]).prod(-1)
        answer = (mass @ path[:, -1]) / mass.sum(1)
        np.testing.assert_allclose(feature.posterior(law, x)[:, -1], answer, atol=1e-13)
        torch.manual_seed(901)
        net = harmonic.model(task, 8, kind="cosine")
        assert net.score.net.square == (law == "poly")
        # The table starts at zero. First learn a gain, then gradients reach the features.
        optim = torch.optim.SGD(net.parameters(), lr=0.001)
        xb, yb = bank["train"]
        (net(xb) - yb).square().mean().backward()
        optim.step()
        optim.zero_grad()
        (net(xb) - yb).square().mean().backward()
        assert net.score.net.features.weight.grad.abs().max() > 0
        with patch.object(feature_scores, "grid", harmonic_scores.grid):
            moments = feature_scores.moments(law, net.double(), 64)
            assert abs(moments["mean"]) < 1e-12
    assert feature.generate is curved.base_inputs and feature.increment is curved.base_increment
    assert feature_scores.grid is harmonic_scores.base_grid


@pytest.mark.parametrize("law", ("radial", "wave"))
def test_original_inputs_and_initialization(law):
    reference = feature.generate(law, 980, 7, "id")
    with curved.installed():
        for a, b in zip(reference, feature.generate(law, 980, 7, "id"), strict=True):
            np.testing.assert_array_equal(a, b)
        task = TASKS["feature_" + law]
        x = torch.from_numpy(reference[0])
        for kind, table in product(("raw", "stein"), (False, True)):
            models = []
            for factory in (feature.model, harmonic.model):
                torch.manual_seed(93)
                models.append(factory(task, 8, rule="feedback", kind=kind, table=table))
            torch.testing.assert_close(models[0](x), models[1](x), atol=0, rtol=0)
