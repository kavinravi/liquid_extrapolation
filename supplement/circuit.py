"""Causal, finite-context controls for the measured circuit."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.measured import WARM, datasets as datasets, model as original, summarize as summarize


class DelayMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WARM, 4 * d),
            nn.SiLU(),
            nn.Linear(4 * d, round(4.55 * d)),
            nn.SiLU(),
            nn.Linear(round(4.55 * d), 1),
        )

    def forward(self, x):
        return self.net(F.pad(x[..., 0], (WARM - 1, 0)).unfold(1, WARM, 1))


class TemporalConv(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.start = nn.Conv1d(1, d, 1)
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, 3, dilation=2**i), nn.SiLU(), nn.Conv1d(d, d, 1))
            for i in range(5)
        )
        self.out = nn.Conv1d(d, 1, 1)

    def forward(self, x):
        z = self.start(x[..., 0:1].transpose(1, 2))
        for i, block in enumerate(self.stages):
            z = z + block(F.pad(z, (2 ** (i + 1), 0))) * (5**-0.5)
        return self.out(z).transpose(1, 2)


class ParallelFilters(nn.Module):
    """Sum of FIR -> tanh -> FIR branches. Unconstrained branch coefficients."""

    def __init__(self, d):
        super().__init__()
        self.pre = nn.Conv1d(1, d, 16)
        self.post = nn.Conv1d(d, 1, 17)

    def forward(self, x):
        u = x[..., 0:1].transpose(1, 2)
        a = torch.tanh(self.pre(F.pad(u, (15, 0))))
        return self.post(F.pad(a, (16, 0))).transpose(1, 2)


def model(arm, cfg):
    baselines = {"delay_mlp": DelayMLP, "tcn": TemporalConv, "parallel_fir": ParallelFilters}
    return baselines[arm](cfg["width"]) if arm in baselines else original(arm, cfg)
