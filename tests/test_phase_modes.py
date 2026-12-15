import numpy as np
import pytest
import torch
from scipy.integrate import quad
from harness import TASKS
from phase import installed
from phase.models import Event, Direct
from scripts.phase_modes import modes, signal, target, power


def test_cosine_gram_and_cancellation():
    w = np.array([[0.0, 1.2, -1.8], [0.0, 0.7, 0.7]])
    a = np.array([[0.4, 0.9 + 0.3j, -0.6j], [0.0, 1.0j, -1.0j]])
    ref = quad(lambda t: signal(a, w, t)[0] ** 2, 32, 64, epsabs=1e-11)[0] / 32
    np.testing.assert_allclose(power(a, w, 32, 64), [ref, 0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("rule", ["input", "energy", "scan"])
@torch.inference_mode()
def test_frequency_representation_valid_at_other_times(rule):
    with installed():
        task = TASKS["phase_spin"]
        bank = task.batches(91, 5)
        x = bank["change"][0].double()
        z, f = target("spin", x)
        y = bank["change256"][0].double()
        t = y[:, -1, 1:].numpy()
        np.testing.assert_allclose(
            signal(z[:, None], f[:, None], t), bank["change256"][1][:, -1, 0], atol=1e-7, rtol=0
        )
        for net in (
            Event(task, 8, rule=rule),
            Direct(task, 8, rule=rule, saturate=True),
            Direct(task, 8, rule=rule, bank=True),
        ):
            net.eval().double()
            a, w = modes(net, x)
            np.testing.assert_allclose(
                signal(a, w, t), net(y)[:, -1, 0].numpy(), atol=5e-12, rtol=0
            )
