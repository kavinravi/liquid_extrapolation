"""Choice ties, physical gate failures and layout are checked before opening the study."""

import numpy as np
import torch
from torch import nn

from scripts.varactor import TIMES, features, simulate
from scripts.varactor_export import predict
from scripts.varactor_summary import choose, probes


def test_oracle():
    p = np.array(
        [[12.0, 5.0, 1.0, 0.5], [70.0, 65.0, 26.0, 4.0], [3.0, 0.65, 0.7, 0.12]]
    )
    x, y = simulate(p)
    floors = probes(features(x[0]), y)
    exact, idx = choose(y, y, floors, True)
    assert idx.shape == (len(p), 2, 4)
    assert exact["excess"] == 0 and exact["agree"] == 1
    assert exact["mae"] == exact["reversed"] == 0
    assert exact["absolute"] == exact["optimal"]
    assert exact["single_both"] > 0
    assert choose(y, y, floors, False)[0]["single_both"] == 0
    tied, ch = choose(y, np.full_like(y, 0.5), floors, True)
    assert not ch.any()
    assert tied["excess"] > 0 and tied["absolute"] > 0.4 and tied["within"] == 0
    assert choose(y, -y, floors, True)[0]["reversed"] > 0.5


def test_features():
    class Copy(nn.Module):
        def forward(self, x):
            return x[..., -1:] + 2 * x[..., :1] + x[:, 0:1, 2:3]

    p = np.array([[4.0, 5.0, 1.0, 0.45], [18.0, 6.0, 1.0, 0.35]])
    obs, _ = simulate(p)
    rows = torch.from_numpy(np.concatenate([features(a) for a in obs]))
    y = predict(Copy(), rows)
    truth = (
        TIMES[None, None, None, :]
        + np.array([2.0, 0.0])[None, None, :, None]
        + obs[:, :, 0, 2, None, None]
    )
    np.testing.assert_allclose(y, truth, atol=2e-6)
