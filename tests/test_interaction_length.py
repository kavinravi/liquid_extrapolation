import numpy as np
import pytest
import torch

import feature
import interactions
from scripts import interaction_length as diagnostic
from scripts.interaction_scores import midpoint


@pytest.mark.parametrize("law", interactions.LAWS)
def test_canonical_and_changed_inputs(law):
    data = diagnostic.sample(law, 30611, 16, "equal", 5)
    with interactions.installed():
        task = interactions.TASKS["feature_" + law]
        cfg = diagnostic.load_config(diagnostic.ROOT / "configs/interaction_replication.json")
        nets = {}
        for m in diagnostic.MODELS[1:]:
            net = diagnostic.initialize(task, cfg["models"][m], 32, 3, "cpu").double()
            with torch.no_grad():
                net.base.table.uniform_(-0.15, 0.15)
            nets[m] = net.eval()
        diagnostic.deploy(law, data, nets)
        for j in diagnostic.SEGMENTS:
            x = data["x"].transpose(1, 0, 2)
            if j:
                x = midpoint(x, j)
                np.testing.assert_array_equal(
                    x, diagnostic.mid(data[f"rank{j}"], 16 // j).transpose(1, 0, 2)
                )
            inputs = np.concatenate(
                (np.eye(4)[data["ids"].T], x, np.full((5, 16, 1), 1 / 16)), axis=-1
            )
            np.testing.assert_allclose(
                feature.posterior(law, inputs)[:, -1], data[f"out{j}"][:, 0], atol=1e-12
            )


def test_sensor_balance_and_rank_limits():
    g = np.array(feature.GAINS)
    p = np.stack(list(diagnostic.MIX.values()))
    np.testing.assert_array_equal(p @ g, [3 / 8, 0])
    np.testing.assert_array_equal(p @ g**2, [41 / 16] * 2)
    data = [diagnostic.sample("single", 31010, 65536, mix, 1) for mix in diagnostic.MIX]
    for k in ("key", "flips", "z", "shift"):
        np.testing.assert_array_equal(data[0][k], data[1][k])
    x, shift = data[0]["x"], data[0]["shift"]
    rank = diagnostic.ranking(x, shift, 1)
    np.testing.assert_array_equal(np.sort(rank[:, 0, 0]), np.arange(65536))
    with pytest.raises(ValueError, match="Tied"):
        diagnostic.ranking(x * 0, shift, 16)
