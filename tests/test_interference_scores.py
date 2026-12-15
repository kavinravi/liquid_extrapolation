import numpy as np
import torch

from harness import TASKS
from interference import installed, parameters
from interference.models import Model
from scripts.interference_scores import measure, reference


def test_known_rates_and_hidden_direction():
    with installed(), torch.no_grad():
        for d in ("blind", "cross"):
            task = TASKS["interference_anchor_" + d]
            params = parameters("anchor", 19601)
            bank = task.batches(19601, 16, 16)
            ref = reference(bank, params)
            net = Model(task, 32, kind="shared").double()
            net.weight.copy_(torch.tensor(params[0]) / 4)
            pred = {k: net(x.double()).numpy() for k, (x, y) in bank.items() if k != "train"}
            score, arrays = measure(net, bank, ref, pred)
            assert score["rank"] == (2 if d == "blind" else 3)
            assert score["large8_terminal"] < 1.0e-7
            assert score["large8_ablated"] > 0.01
            assert score["large8_ambiguity"] > 0.01
            assert score["large8_rate_rmse"] < 1.0e-13
            assert score["id_double"] < 1.0e-13
            assert (score["id_ablated"] < 1.0e-13) == (d == "blind")
            np.testing.assert_array_equal(arrays["wide_double"][:, -1], pred["wide"][:, -1, 0])
