import numpy as np
import torch

from harness import TASKS
from keyed import LOOKUP, commands, installed
from keyed.models import model
from scripts.keyed_reads import intervene


def test_replacing_and_restoring_the_read():
    with installed(), torch.no_grad():
        task = TASKS["keyed_spin"]
        bank = {"change": task.batches(70, 13)["change"]}
        net = model(task, 32, kind="single", rule="energy").eval()
        x = bank["change"][0]
        for key in (np.arange(4), LOOKUP):
            net.score.copy_(0.1 * torch.eye(4)[key])
            old = net(x).numpy()
            raw = intervene(net, task, bank, 7)
            np.testing.assert_array_equal(net(x).numpy(), old)
            np.testing.assert_array_equal(raw["chosen"], key)
            np.testing.assert_allclose(raw["soft_change"], old, atol=1e-5)
            np.testing.assert_array_equal(raw["oracle_change_command"], commands(x.numpy())[..., 0])
            same = np.array_equal(raw["hard_change"], raw["oracle_change"])
            assert same == np.array_equal(key, LOOKUP)
            assert not np.array_equal(raw["soft_change"], raw["hard_change"])
