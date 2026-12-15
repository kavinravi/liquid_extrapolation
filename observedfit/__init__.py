"""Scalar interval sensors with an analytic map from a measured mean to the next state."""

import torch
from torch import nn

from exposure import MeanTask
from intervals import Context


def shift(x):
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)


def scan(a, b):
    """Inclusive scalar affine prefix with zero initial state."""
    step = 1
    while step < b.shape[1]:
        tail = a[:, step:]
        b = torch.cat([b[:, :step], b[:, step:] + tail * b[:, :-step]], 1)
        a = torch.cat([a[:, :step], tail * a[:, :-step]], 1)
        step *= 2
    return b


def coefficients(a, b, t):
    s = a * t
    p = -torch.expm1(-s)
    phi = torch.where(s == 0, 1.0, p / torch.where(s == 0, 1.0, s))
    return s, b / a, (-s).exp(), p, phi


def transition(error, coeff, law):
    """Endpoint displacement, measured mean displacement and endpoint Jacobian."""
    s, beta, decay, p, phi = coeff
    if law == "cubic":
        d = -beta * torch.expm1(-2 * s) * error.square()
        change = -torch.expm1(-s - 0.5 * torch.log1p(d))
        end = error * decay * torch.rsqrt(1 + d)
        v = beta.sqrt()
        angle = torch.atan(v * error * change / (1 + beta * error * end))
        avg = torch.where(s == 0, error, angle / (v * torch.where(s == 0, 1.0, s)))
        return end, avg, decay * (1 + d).pow(-1.5)
    d = beta * p * error.abs()
    small = d < 1e-3
    ratio = torch.where(
        small,
        1 + d * (-0.5 + d * (1 / 3 + d * (-0.25 + d / 5))),
        torch.log1p(d) / torch.where(small, 1.0, d),
    )
    return error * decay / (1 + d), error * phi * ratio, decay / (1 + d).square()


def recover(mean, coeff, law):
    """Endpoint displacement from interval mean. No earlier states are needed."""
    s, beta, decay, p, phi = coeff
    if law == "cubic":
        positive = s > 0
        scale = beta.sqrt() * torch.where(positive, s, 1.0)
        bound = 2 * torch.asin(torch.sqrt(torch.where(positive, p, 1.0) / 2))
        angle = torch.clamp(scale * mean, -bound, bound)
        bottom = p + 2 * decay * (angle / 2).sin().square()
        end = decay * angle.sin() / (beta.sqrt() * torch.where(positive, bottom, 1.0))
        return torch.where(positive, end, mean)
    d = s * beta * mean.abs()
    ratio = -torch.expm1(-d) / torch.where(d == 0, 1.0, d)
    return (decay / phi) * mean * torch.where(d == 0, 1.0, ratio)


def rollout(m, coeff, law):
    s, beta, decay, p, _ = coeff
    factor = -beta * torch.expm1(-2 * s) if law == "cubic" else beta * p
    h = torch.zeros_like(m[:, 0])
    before = []
    for center, f, b in zip(*(x.unbind(1) for x in (m, decay, factor)), strict=True):
        before.append(h)
        e = h - center
        if law == "cubic":
            h = center + f * e * torch.rsqrt(1 + b * e.square())
        else:
            h = center + f * e / (1 + b * e.abs())
    return torch.stack(before, 1)


def prediction(m, a, b, gain, dt, law, target=None, correction=False):
    coeff = coefficients(a, b, dt)
    if target is None:
        h = rollout(m, coeff, law)
    else:
        # Only the previous observation can affect a training prediction. Never feed a future label.
        h = shift(m + recover(target / gain - m, coeff, law))
        if correction:
            end, _, jac = transition(h - m, coeff, law)
            mismatch = shift(m + end) - h
            h = h + scan(shift(jac), mismatch)
    return gain * (m + transition(h - m, coeff, law)[1])


class Identity(nn.Module):
    def forward(self, x, dt):
        return x


class Sensor(nn.Module):
    def __init__(self, task, width, *, view, law, objective):
        super().__init__()
        if not isinstance(task, MeanTask) or objective not in ("roll", "pair", "scan"):
            raise ValueError("Expected an interval observation and a known training objective")
        if view not in ("constant", "point", "event") or law not in ("abs", "cubic", "diag"):
            raise ValueError("Unknown encoder or scalar field")
        self.law, self.objective = law, objective
        self.gain = nn.Parameter(torch.tensor(-0.7))
        if view == "constant":
            self.rates = nn.Parameter(torch.zeros(2))
        else:
            self.encoder = Context(width, "linear" if view == "event" else "local", "diag")
            self.encoder.cell = Identity()
            self.encoder.head = nn.Linear(width, 3)

    def physical(self, x):
        if hasattr(self, "encoder"):
            v, r, s = self.encoder(x).chunk(3, -1)
            m = v.tanh()
        else:
            m = x[..., :1]
            r, s = self.rates.unbind()
        a = 0.1 + 12 * (r - 1.7).sigmoid()
        b = 0.05 + 12 * (s - 1.1).sigmoid()
        if self.law == "diag":
            a, b = a + b * m.square(), torch.zeros_like(a)
        return m, a, b, 0.3 + 0.6 * self.gain.sigmoid(), x[..., 1:], self.law

    def forward(self, x):
        return prediction(*self.physical(x))

    def supervised(self, x, y):
        if not self.training:
            raise RuntimeError("Observation conditioning is for training only")
        if self.objective == "roll":
            return self(x)
        return prediction(*self.physical(x), target=y, correction=self.objective == "scan")
