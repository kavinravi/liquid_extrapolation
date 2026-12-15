"""A one-step radial gate with several implementations at fractional time. See notes/roots.md."""

import torch
from torch import nn

from contractive import reflect
from extension.structured import StateReadout

RULES = ("regular", "polygon", "implicit", "staged", "quadratic", "blend")


def rotate(z, c, s):
    x, y = z.chunk(2, -1)
    return torch.cat((c * x - s * y, s * x + c * y), -1)


def radius(z):
    return torch.linalg.vector_norm(torch.stack(z.chunk(2, -1)), dim=0)


def unit(z, p, q, R, theta):
    r = radius(z).clamp_min(torch.finfo(z.dtype).tiny)
    a = p + (q - p) * (1 - R / r).clamp_min(0)
    return rotate(z, a * theta.cos(), a * theta.sin())


def implicit(z, p, q, R, theta, t):
    """Solve y + a F(y) = (1 + a) z for its radial scale, then apply the allpass formula."""
    a = (1 - t) / (1 + t)
    c, s = theta.cos(), theta.sin()

    def norm2(k):
        return (1 + a * k * c).square() + (a * k * s).square()

    d = ((1 + a).square() * radius(z).square() - R.square() * norm2(p)).clamp_min(0)
    b = R * (1 + a * (p + q) * c + a.square() * p * q)
    excess = d / (b + torch.sqrt(b.square() + norm2(q) * d))
    v = (p * R + q * excess) / (R + excess)
    w = norm2(v)
    real = (a * (1 + v.square()) + (1 + a.square()) * v * c) / w
    imag = (1 - a.square()) * v * s / w
    return rotate(z, real, imag)


def subdivide(r, p, q, R, t, polygon):
    """Evaluate A(A^{-1}(r)+t) with 0 <= t <= 1 from the two neighboring radial knots."""
    x = r.clamp_min(torch.finfo(r.dtype).tiny)
    base = (1 - p) * R / (1 - q)
    inside = x <= R
    j = (torch.log(x / R) / p.log()).floor().clamp_min(0)
    k = (torch.log1p((x - R).clamp_min(0) / base) / (-q.log())).ceil()
    inner = R * p.pow(j)
    outer = base * q.pow(-k)
    top = torch.where(inside, inner, R + outer - base)
    gap = torch.where(inside, inner * (1 - p), outer * (1 - q))
    fraction = ((top - x) / gap.clamp_min(torch.finfo(x.dtype).tiny)).clamp(0, 1)
    if not polygon:
        fraction = torch.log1p(-(1 - p) * fraction) / p.log()
    phase = fraction + t
    crossed = phase >= 1
    phase = phase - crossed.to(x.dtype)
    if not polygon:
        phase = -torch.expm1(p.log() * phase) / (1 - p)
    amount = torch.where(crossed, 1 + phase * torch.where(inside, p, q), phase)
    result = top - gap * amount
    if not polygon:
        result = torch.where(inside, r * p.pow(t), result)
    return torch.where(r == 0, r, result)


def fraction(z, p, q, R, theta, t, rule):
    if rule == "implicit":
        return implicit(z, p, q, R, theta, t)
    if rule in ("regular", "polygon"):
        r = radius(z)
        a = subdivide(r, p, q, R, t, rule == "polygon") / r.clamp_min(torch.finfo(z.dtype).tiny)
        return rotate(z, a * (theta * t).cos(), a * (theta * t).sin())
    y = unit(z, p, q, R, theta)
    d = y - z
    if rule == "blend":
        return z + t * d
    if rule == "staged":
        probe = z + (t - 1) * d
        return z + t / 2 * (d + unit(probe, p, q, R, theta) - probe)
    if rule == "quadratic":
        return z + t * d + t * (t - 1) / 2 * (unit(y, p, q, R, theta) - y - d)
    raise ValueError(rule)


def step(z, p, q, R, theta, t, rule):
    """Split off the first full unit for t in [1,2]. Keep exact endpoints."""
    if (t < 1).all():
        out = fraction(z, p, q, R, theta, t, rule)
        return torch.where(t == 0, z, out)
    first = unit(z, p, q, R, theta)
    if (t == 1).all():
        return first
    if (t == 2).all():
        return unit(first, p, q, R, theta)
    start = torch.where(t >= 1, first, z)
    rest = torch.where(t >= 1, t - 1, t)
    out = fraction(start, p, q, R, theta, rest, rule)
    return torch.where(rest == 0, start, out)


class Gate(nn.Module):
    def __init__(self, d, kind, mixed):
        super().__init__()
        if d % 2 or kind not in ("free", "fast", "slow", "linear"):
            raise ValueError("Need even width and a known radial law")
        self.kind, self.mixed, self.rule = kind, mixed, "regular"
        self.sizes = [d, d // 2, d // 2]
        if kind != "linear":
            self.sizes.extend([d // 2, d // 2])
        if mixed:
            self.sizes.append(d - 1)
        out = sum(self.sizes)
        hidden = round(6 * d * d / (d + out))
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, out))

    def coefficients(self, x):
        center, angle, inner, *other = self.net(x).split(self.sizes, -1)
        direction = None
        if self.mixed:
            v = other.pop()
            v = torch.cat((torch.ones_like(v[..., :1]), v), -1)
            direction = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        p = 0.02 + 0.96 * (inner + 1.75).sigmoid()
        if self.kind == "linear":
            q, R = p, torch.ones_like(p)
        else:
            outer, threshold = other
            q = 0.02 + 0.96 * (outer + 1.75).sigmoid()
            R = 0.02 + 0.98 * (threshold - 1).sigmoid()
            if self.kind == "fast":
                p, q = torch.maximum(p, q), torch.minimum(p, q)
            if self.kind == "slow":
                p, q = torch.minimum(p, q), torch.maximum(p, q)
        return center.tanh(), direction, (p, q, R, 2 * angle.tanh())

    def forward(self, x, dt):
        if not ((dt >= 0) & (dt <= 2)).all():
            raise ValueError("Expected 0 <= normalized time <= 2")
        center, basis, params = self.coefficients(x)
        h = torch.zeros_like(x[:, 0])
        history = []
        native = (dt == 1).all()
        for i in range(x.shape[1]):
            v = basis[:, i] if self.mixed else None
            z = reflect(h - center[:, i], v)
            coeffs = [p[:, i] for p in params]
            y = unit(z, *coeffs) if native else step(z, *coeffs, dt[:, i], self.rule)
            h = h + reflect(y - z, v)
            history.append(h)
        return torch.stack(history, 1)


def hybrid(task, width, *, kind="free", mixed=True, local=False):
    if task.family not in ("paths", "structured"):
        raise ValueError("Need command time series")
    net = StateReadout(("local" if local else "linear") + "_spiral", width)
    net.cell = Gate(width, kind, mixed)
    return net
