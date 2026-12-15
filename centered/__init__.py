"""A softmax attention read with a fixed uniform head and a signed output projection."""

import torch

from keyed import SIZE
from keyed.models import Retrieve
from routing import model as routed


class Centered(Retrieve):
    def __init__(self, net, strength):
        super().__init__(net)
        self.strength = strength

    def weights(self):
        lam = self.strength
        p = (32 / (1 + lam) * self.score).softmax(-1)
        return (1 + lam) * p - lam / SIZE

    def read(self, x):
        if x.size(1) <= SIZE:
            return torch.zeros_like(x[..., :1])
        keys = x[:, :SIZE, :SIZE]
        values = x[:, :SIZE, SIZE : SIZE + 1]
        memory = keys.transpose(1, 2) @ values
        amp = x[:, SIZE:, :SIZE] @ (self.weights() @ memory)
        return torch.cat((torch.zeros_like(x[:, :SIZE, :1]), amp * x[:, SIZE:, -2:-1]), 1)


def model(task, width, *, kind, strength):
    if kind not in ("basis", "single", "warp") or strength not in (0.25, 1, 4):
        raise ValueError("Unrecognized head or motion")
    return Centered(routed(task, width, kind=kind, projected=False).net, strength)
