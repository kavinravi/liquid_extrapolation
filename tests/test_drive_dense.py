import numpy as np
import torch
import pytest

from ced import Drive, TASK, encode
from scripts.drive_dense import FRACTIONS, NODES, basis, branch, classical, dense, neural


@pytest.mark.parametrize("name", ["gru", "liquid", "damped", "swiglu"])
def test_no_future_and_whole_step(name):
    torch.manual_seed(584)
    u = torch.randn(5, 11)
    x = encode(u.repeat_interleave(5, 1))
    net = Drive(TASK, 12, kind=name, readout="odd").eval()
    z = neural(net, x)
    changed = x.clone()
    changed[:, 6:, 0] += 1
    np.testing.assert_allclose(z[:, :6], neural(net, changed)[:, :6], atol=2e-6)
    y = net(x).detach().numpy()[..., 0]
    np.testing.assert_allclose(np.abs(z[..., 2]), y, atol=1e-7)
    for i in (1, 4, 9):
        prefix = torch.cat((x[:, :i], x[:, i : i + 1].repeat(1, 3, 1)), 1)
        expected = net.signed(prefix).detach().numpy()[:, -3:, 0]
        np.testing.assert_allclose(z[:, i, 2:], expected, atol=2e-6)


def test_polynomial_anchors_and_sensor_order():
    for nodes in NODES.values():
        for p in range(len(nodes)):
            np.testing.assert_allclose(
                np.array(nodes) ** p @ basis(nodes, FRACTIONS), FRACTIONS**p, atol=1e-12
            )
    z = np.array([[[-1.5, -0.5, 0.5, 1.5, 2.5]]])
    prediction = dense(z, True)
    np.testing.assert_allclose(prediction["measured_linear"], 0.5)
    np.testing.assert_allclose(prediction["signed_quadratic"].ravel(), np.abs(FRACTIONS - 0.5))
    np.testing.assert_array_equal(
        dense(z, False)["signed_cubic"], dense(z, False)["measured_cubic"]
    )
    signals = np.arange(20.0).reshape(2, 10)
    a = classical("linear", np.array([0, 1, 0]), signals)
    np.testing.assert_array_equal(a[..., 4], signals)
    with pytest.raises(ValueError):
        branch(signals, z)
