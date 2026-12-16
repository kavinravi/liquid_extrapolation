"""Matched Transformer sublayers and a separate small equation-based model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from extension.flow import STEP, Flow, PathModel

from . import TurnTask


class Axis(Flow):
    """Evolve transverse pairs at rates set by an invariant of this command."""

    def __init__(self, d, mode):
        nn.Module.__init__(self)
        if d % 3 or mode not in ("axis", "axis_static", "axis_phase", "axis_rate"):
            raise ValueError((d, mode))
        self.phase = mode in ("axis", "axis_phase")
        self.rate = mode in ("axis", "axis_rate")
        size = d // 3 * 10
        middle = round(6 * d * d / (d + size))
        self.coef = nn.Sequential(nn.Linear(d, middle), nn.SiLU(), nn.Linear(middle, size))

    def step(self, h, params, t):
        center, axis, r, w, dr, dw = params.split((3, 3, 1, 1, 1, 1), -1)
        center = center.tanh()
        norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        axis = torch.where(
            norm > 1e-7, axis / norm.clamp_min(1e-7), axis.new_tensor([1.0, 0.0, 0.0])
        )
        v = h - center
        s = (axis * v).sum(-1, keepdim=True)
        initial = -(axis * center).sum(-1, keepdim=True)
        rate = F.softplus(r + dr * (s if self.rate else initial))
        omega = w + dw * (s if self.phase else initial)
        transverse = v - s * axis
        angle = omega * t
        delta = (angle.cos() - 1) * transverse + angle.sin() * torch.linalg.cross(axis, transverse)
        return h + (-rate * t).expm1() * transverse + (-rate * t).exp() * delta

    def forward(self, x, dt):
        params = self.coef(x).unflatten(-1, (-1, 10))
        h = x.new_zeros((len(x), x.shape[-1] // 3, 3))
        result = []
        for p, t in zip(params.unbind(1), dt.unbind(1), strict=True):
            h = self.step(h, p, t[:, None, :])
            result.append(h.flatten(1))
        return torch.stack(result, 1)


def clock_features(t):
    # Exact zero and half turns prevent numerical leakage of a hidden branch.
    frac = t - t.round()
    u = math.tau * frac
    half = frac.abs() == 0.5
    return torch.where(half, -1.0, u.cos()), torch.where(half, 0.0, u.sin())


class Sequence(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, TurnTask):
            raise ValueError(task)
        if kind == "standalone":
            size = round(2.5 * width)
            self.net = nn.GRU(8, size, batch_first=True)
            self.head = nn.Linear(size, 1)
        else:
            axis = kind.startswith("axis")
            self.net = PathModel("token_" + ("spiral" if axis else kind), width, features=8)
            if axis:
                self.net.cell = Axis(width, kind)

    def forward(self, x):
        t = x[..., 4:]
        features = torch.cat((x[..., :4], 1 - x[..., 3:4], *clock_features(t), STEP * t), -1)
        if isinstance(self.net, nn.GRU):
            return self.head(self.net(features)[0])
        return self.net(features)


class Motion(nn.Module):
    """Hold sign and turn count fixed across the record, or average each step."""

    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, TurnTask) or kind not in (
            "linear",
            "phase",
            "rate",
            "both",
            "initial",
            "local",
            "low",
            "high",
        ):
            raise ValueError(kind)
        self.kind = kind
        names = ["a", "b", "d", "direction"]
        if kind not in ("linear", "rate"):
            names.append("c")
        if kind not in ("linear", "phase"):
            names.append("e")
        if kind not in ("low", "high"):
            names.append("turn")
        self.par = nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in names})

    def coefficients(self):
        p = self.par
        a = 0.9 + 2 * p["a"]
        b = 0.76 + 2 * p["b"]
        c = 2 * p["c"] if "c" in p else 0.0
        d = 0.24 + 2 * p["d"]
        e = 2 * p["e"] if "e" in p else 0.0
        # Gate p is the probability of the positive sign and q of one extra turn.
        sign = 0.5 + 0.5 * (4 * p["direction"]).sin()
        turn = 0.5 + 0.5 * (4 * p["turn"]).sin() if "turn" in p else float(self.kind == "high")
        return a, b, c, d, e, sign, turn

    def forward(self, inputs):
        a, b, c, d, e, p, q = self.coefficients()
        local = self.kind == "local"
        # The same latent choice is reused at all times. Order is m0,p0,m1,p1.
        if local:
            sign, turn = 2 * p - 1, q
        else:
            sign = inputs.new_tensor([-1.0, 1.0, -1.0, 1.0])
            turn = inputs.new_tensor([0.0, 0.0, 1.0, 1.0])
        z, y, x = inputs[:, 0, :3].split(1, dim=-1)
        first = x
        t = inputs[..., 4:]
        rc, rs = clock_features(t)
        rc = 1 + turn * (rc - 1)
        rs = turn * rs
        angle = b * t
        cosine, sine = angle.cos(), angle.sin()
        bc = cosine * rc - sine * rs
        bs = sine * rc + cosine * rs
        result = []
        for cmd, dt, u, v in zip(
            inputs[..., 3:4].unbind(1), t.unbind(1), bc.unbind(1), bs.unbind(1), strict=True
        ):
            invariant = first if self.kind == "initial" else x
            angle = (a + c * invariant) * dt
            gain = (-((d + e * invariant) ** 2) * dt).exp()
            m = gain * angle.cos()
            n = gain * angle.sin() * sign
            is_b = cmd == 1
            x, y, z = (
                torch.where(is_b, u * x - v * y, x),
                torch.where(is_b, v * x + u * y, m * y - n * z),
                torch.where(is_b, z, n * y + m * z),
            )
            if local:
                result.append(x)
            else:
                neg, positive = x[:, ::2], x[:, 1::2]
                s = neg + p * (positive - neg)
                result.append(s[:, :1] + q * (s[:, 1:] - s[:, :1]))
        return torch.stack(result, 1)
