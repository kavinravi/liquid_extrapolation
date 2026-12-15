import numpy as np
import torch
import pytest

from harness import TASKS
from keyed import commands, LOOKUP
from recall import installed, model
from scripts.read_scale import parts, counterfactual, fit, motion
from scripts.recall_scores import weights


@pytest.mark.parametrize("mode", ["sharp", "soft"])
def test_attention_decomposition(mode):
    with installed(), torch.inference_mode():
        task = TASKS["recall_spin"]
        net = model(task, 32, kind="basis", read=mode).eval().double()
        net.score.copy_(torch.eye(4)[LOOKUP] * 0.05)
        x = task.batches(112, 32)["change"][0].double()
        w = weights(net)[1]
        h, s, b = parts(x, w)
        np.testing.assert_array_equal(h.numpy(), commands(x.numpy())[..., 0])
        torch.testing.assert_close(s + b, net.read(x)[..., 0])
        data = counterfactual(net.net, x, w, 1.0)
        torch.testing.assert_close(data["mean"], data["own"])
        torch.testing.assert_close(data["hard"], data["tuned"])
        torch.testing.assert_close(data["soft"], net(x)[..., 0])
        clean = counterfactual(net.net, x, torch.eye(4, dtype=w.dtype)[LOOKUP], 1.0)
        for t in clean.values():
            torch.testing.assert_close(t, data["hard"])


def test_frequency_shift():
    with installed(), torch.inference_mode():
        task = TASKS["recall_spin"]
        net = model(task, 32, kind="single", read="soft").eval().double().net
        net.raw.copy_(torch.tensor([[0.1], [0.08]]))
        x = task.batches(131, 64)["id"][0].double()
        w = torch.eye(4, dtype=x.dtype)[LOOKUP]
        h = parts(x, w)[0]
        a = 0.978
        truth = motion(net, x, h * a) / a
        scale, _ = fit(net, x, truth, w)
        assert abs(a - scale) < 1e-7
        net.raw[1] = ((0.65 + 4 * net.raw[1]) * a * a - 0.65) / 4
        torch.testing.assert_close(motion(net, x, h), truth, rtol=0, atol=1e-12)
