"""Map a generic two-band velocity estimate to the physical PyTorch predictor."""

import numpy as np
import torch

from harness.storage import require
from planar.models import Field
from scripts import readout_fit as fit


@torch.no_grad()
def assign(beta, kind, dtype=torch.float32):
    require(
        beta.shape == (2, 5, 5, 2) and kind in ("field", "refined", "euler", "frozen"),
        "Wrong basis",
    )
    np.testing.assert_allclose(beta, beta[:, ::-1, ::-1].conj(), atol=1e-11, rtol=0)
    net = Field(None, 32, kind).to(dtype=dtype).eval()
    np.testing.assert_array_equal(net.k.numpy(), fit.e.waves(2)[13:])
    mode = beta.reshape(2, 25, 2)[:, 13:]
    param = 2 * np.concatenate((mode.real, -mode.imag), axis=1)
    net.coef.copy_(torch.from_numpy(param) * net.scale[:, None])
    net.offset.copy_(torch.from_numpy(beta[:, 2, 2].real) - net.base)
    return net


@torch.no_grad()
def estimate(beta, kind, inputs, y):
    net = assign(beta, kind)
    ends = np.concatenate(
        [net.states(u)[:, -1].double().numpy() for u in torch.from_numpy(inputs).split(2048)]
    )
    sensor = fit.sensor(ends)
    alpha, _, rank, s = np.linalg.lstsq(sensor, y, rcond=None)
    require(rank == 6 and np.isfinite(alpha).all(), "Unstable calibration")
    net.sensor.copy_(torch.from_numpy(alpha.reshape(3, 2) / 2))
    trace = {k: v.numpy() for k, v in net.state_dict().items()}
    trace.update(ends=ends, singular=s, residual=y - sensor @ alpha)
    return net, trace


@torch.inference_mode()
def predict(net, x):
    z = torch.from_numpy(x)
    return net.states(z)[:, -1].double().numpy(), net(z)[:, -1, 0].double().numpy()
