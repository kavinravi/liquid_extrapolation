import numpy as np
import torch
from extension.flow import PathModel
from extension.paths import controls, subdivide
from scripts.grid_probes import predictions


def test_probes_only_modify_designated_channels():
    x = controls(6, 3, 8, 74).float()
    fine = subdivide(x, 8)
    original = x.clone()
    net = PathModel("token_affine", 16).eval()
    result = predictions(net, x, fine, "cpu")
    torch.testing.assert_close(x, original)
    np.testing.assert_array_equal(net(x).detach().numpy(), result["coarse"])
    assert not np.allclose(result["clip"], result["mean"])
    frozen = x.clone()
    frozen[..., -1] = 0.24
    assert not np.allclose(result["mean"], net(frozen).detach().numpy())
    event = PathModel("event_spiral", 16).eval()
    result = predictions(event, x, fine, "cpu")
    np.testing.assert_allclose(result["coarse"], result["fine"], atol=1e-6)
    assert not np.allclose(result["coarse"], result["repeat"])
    assert not np.allclose(result["coarse"], result["frozen"])
