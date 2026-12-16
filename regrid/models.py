"""History encoders using the same six response coefficients and forecast rule."""

import torch
from torch import nn

from contexts import COUNT, META
from voltages.response import FEATURES, TIMES, Response, changes


def uniform(history):
    """Return to integer seconds by interpolating only inside a constant hold."""
    end = 8 * history[..., 3].cumsum(1)
    time = torch.arange(1, COUNT + 1, device=history.device, dtype=history.dtype)
    hi = (end[..., None] < time).sum(1).clamp(1, COUNT - 1)

    def at(index):
        return history.gather(1, index[..., None].expand(-1, -1, 4))

    a, b = at(hi - 1), at(hi)
    fraction = (time - end.gather(1, hi - 1)) / (8 * b[..., 3]).clamp_min(0.01)
    v = torch.lerp(a[..., 2], b[..., 2], fraction)
    # At exact endpoints retain the supplied sample to avoid rounding.
    v = torch.where(fraction == 1, b[..., 2], torch.where(fraction == 0, a[..., 2], v))
    u = torch.where(fraction == 0, a[..., 0], b[..., 0])
    return torch.stack((u, history[..., 1], v, torch.full_like(v, 0.125)), -1)


class Canonical(Response):
    def forward(self, x):
        past = uniform(x[:, 0, :META].reshape(-1, COUNT, 4))
        aligned = x.clone()
        aligned[:, 0, :META] = past.flatten(1)
        return super().forward(aligned)


class History(nn.Module):
    def __init__(self, task, width, *, kind, align=False):
        super().__init__()
        self.kind, self.align = kind, align
        self.register_buffer("times", torch.tensor(TIMES))
        if kind == "gru":
            self.encoder = nn.GRU(4, 122, batch_first=True)
            self.head = nn.Linear(122, FEATURES)
        elif kind in ("set", "increment", "position"):
            dim = {"set": 4, "increment": 6, "position": 5}[kind]
            self.encoder = nn.Sequential(
                nn.Linear(dim, 150), nn.SiLU(), nn.Linear(150, 150), nn.SiLU()
            )
            self.head = nn.Sequential(
                nn.Linear(150, 156), nn.SiLU(), nn.Linear(156, FEATURES)
            )
        elif kind in ("flat", "wide", "local"):
            hidden = 284 if kind == "wide" else 192
            self.encoder = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(META, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )
            self.head = nn.Linear(hidden, FEATURES)
        else:
            raise ValueError("Unknown history encoder")

    def forward(self, x):
        past = x[:, 0, :META].reshape(-1, COUNT, 4)
        h = uniform(past) if self.align else past
        if self.kind == "gru":
            z = self.encoder(h)[0][:, -1]
        else:
            if self.kind in ("increment", "local"):
                uv = h[..., [0, 2]]
                delta = torch.diff(uv, dim=1, prepend=uv[:, :1])
                h = (
                    torch.cat((h, delta), -1)
                    if self.kind == "increment"
                    else torch.cat((delta, h[..., [1, 3]]), -1)
                )
            elif self.kind == "position":
                h = torch.cat((h, h[..., 3:].cumsum(1)), -1)
            z = self.encoder(h)
            if z.ndim == 3:
                z = z.mean(1)
        coef = self.head(z)
        return (coef[:, None] * changes(past, x[..., META:], self.times)).sum(
            -1, keepdim=True
        )
