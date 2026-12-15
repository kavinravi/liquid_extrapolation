from torch import nn

from dynamics.clock import Paired
from extension.structured import StateReadout


def local(task, width, *, kind):
    if task.name != "silverbox_dev" or kind not in ("damped", "paired", "nonlinear"):
        raise ValueError("Expected a Silverbox state-only reference")
    net = StateReadout("local_damped" if kind == "damped" else "local_spiral", width)
    net.embed = nn.Linear(task.input_dim - 1, width)
    if kind != "damped":
        net.cell = Paired(width, shear="none" if kind == "paired" else "tanh", clock=1.0)
    return net
