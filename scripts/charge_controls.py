"""Identify a device from the same calibration readings as the learned branches."""

import numpy as np
from scipy.optimize import nnls
import torch

from capacitance.clock import Clock
from capacitance.data import PROBES, move
from capacitance.models import prior, read
from harness.storage import require


def design(cal):
    """Exact integrals of the four Bernstein basis functions over each calibration."""
    x, y, end = cal[..., :3].transpose(2, 0, 1)
    r, u = np.abs(x - y), np.abs(x - end)
    require(np.all((u > 0) & (r > u)), "Invalid motion")
    w, a, b, c = np.log(r / u), r - u, (r**2 - u**2) / 2, (r**3 - u**3) / 3
    t = np.stack([w - 3 * a + 3 * b - c, 3 * (a - 2 * b + c), 3 * (b - c), c], -1)
    return np.where(x[..., None] == 0, t, t[..., ::-1])


def identify(cal):
    # Positive Bernstein coefficients give a positive clock everywhere.
    a = design(cal)
    return np.array(
        [
            nnls(m, t - 1.0e-4 * m.sum(-1))[0] + 1.0e-4
            for m, t in zip(a, cal[..., 5], strict=True)
        ]
    )


def run(p, cmd):
    y = cmd[:, 0, 1]
    out = []
    for x, _, _, _, _, t in cmd.transpose(1, 2, 0):
        y = move(y, x, t, p)
        out.append(y)
    return np.stack(out, -1)


def interpolate(cal, n):
    grid = (np.arange(n) + 0.5) / n
    pos = cal[..., 1:3].mean(axis=-1)
    log = np.log(cal[..., 3])
    table = []
    for x, y in zip(pos, log, strict=True):
        i = x.argsort()
        table.append(np.interp(grid, x[i], y[i]))
    return torch.from_numpy(np.exp(table))


def controls(x):
    v = x.double()
    cal, commands = v[:, :PROBES], v[:, PROBES:]
    p = cal.numpy()
    yield "cubic", run(identify(p), commands.numpy())
    for n in (1, 16, 256):
        flow = Clock(n, "flow").double()
        if n == 1:
            methods = [("constant", cal[..., 3].log().mean(1, keepdim=True).exp())]
        else:
            methods = [("linear" + str(n), interpolate(p, n))]
        if n == 16:
            methods.append(("prior", prior(cal, flow.positions).exp()))
        for label, c in methods:
            for rule in ("flow", "smooth") if n > 1 else ("flow",):
                clock = flow if rule == "flow" else Clock(n, rule).double()
                yield (
                    label + "_" + rule,
                    read(c[:, None], commands, clock)[..., 0].numpy(),
                )
