import json

import numpy as np
import pytest
import torch

from feature import LAWS, Learned, posterior
from scripts import feature_length as panel


@pytest.mark.parametrize("law", LAWS)
def test_deployment(law):
    torch.manual_seed(812)
    raw = Learned(32, "feedback", "raw", law == "wave", True)
    with torch.no_grad():
        raw.base.table.uniform_(-0.35, 0.35)
    nets = {}
    stats = dict(law=law)
    for kind in panel.KINDS:
        net = Learned(32, "feedback", kind, law == "wave", True)
        net.base.load_state_dict(raw.base.state_dict())
        weights = json.dumps({k: v.tolist() for k, v in net.state_dict().items()})
        nets[kind] = panel.rebuild(weights, kind, law)
        stats[kind] = panel.moments(law, nets[kind], 64)
    a = panel.sample(law, 17, 33, 7)
    b = panel.sample(law, 17, 33, 7)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    cal = panel.calibration(law, 18, nets["raw"])
    tags, kinds, _ = panel.infer(a, nets, stats, cal["means"])
    panel.check(a, tags, nets)
    assert len(tags) == 9 and kinds.count("raw") == 5
    x = np.concatenate((np.eye(4)[a["ids"]], a["x"], np.full((33, 7, 1), 1 / 33)), axis=-1)
    ref = posterior(law, x.transpose(1, 0, 2))[:, -1]
    np.testing.assert_allclose(a["out"][:, 0], ref, atol=1e-13)
    assert a["bias"][tags.index("population")] == 0
    if law != "radial":
        np.testing.assert_array_equal(a["out"][:, 0], a["out"][:, 1])
    with torch.no_grad():
        net = nets["raw"]
        net.score.out.bias.sub_(cal["means"][1])
        y = net(torch.from_numpy(x.transpose(1, 0, 2)))[:, -1, 0]
        np.testing.assert_allclose(a["out"][:, tags.index("estimated_4096")], y.numpy(), atol=1e-12)
