"""Phase repair and affine Newton updates for known command-dependent rotation rates."""

from math import pi, sqrt

import torch
from . import prefix


def before(reset, states):
    return torch.cat((reset[:, None], states[:, :-1]), 1)


def linearization(state, bit, time, offset, slope):
    """Return the exact transition and its real Jacobian in interleaved coordinates."""
    z, v, w = state.unbind(-1)
    x, y = torch.where(bit, v, z), torch.where(bit, z, v)
    p = y.real.square() + y.imag.square()
    t = time * (offset + slope * (p - 1))
    h = t * torch.sqrt(p)
    c = h.cos()
    b = t * torch.sinc(h / pi)
    u = b * y * x - c * w
    aux = c * x + b * y.conj() * w
    target = torch.stack((torch.where(bit, z, u), torch.where(bit, u, v), aux), -1)

    dt = time * slope
    dc = -b * (t / 2 + p * dt)
    # Derivative of sin(t sqrt(p))/sqrt(p) at fixed t near a vanishing spectator.
    small = h.abs() < 0.02
    series = t**3 * (-1 / 6 + h.square() * (1 / 60 + h.square() * (-1 / 1680 + h.square() / 90720)))
    db = c * dt + torch.where(small, series, (c * t - b) / (2 * torch.where(small, 1.0, p)))
    basis = torch.view_as_complex(
        torch.eye(6, dtype=time.dtype, device=time.device).reshape(6, 3, 2)
    )
    dz, dv, dw = basis.unbind(-1)
    m = bit[..., None]
    dx, dy = torch.where(m, dv, dz), torch.where(m, dz, dv)
    x, y, w, b, c, dc, db = (a[..., None] for a in (x, y, w, b, c, dc, db))
    dp = 2 * (y.conj() * dy).real
    du = b * (y * dx + x * dy) - c * dw + (db * y * x - dc * w) * dp
    da = c * dx + b * (y.conj() * dw + w * dy.conj()) + (dc * x + db * y.conj() * w) * dp
    columns = torch.stack((torch.where(m, dz, du), torch.where(m, du, dv), da), -1)
    return target, torch.view_as_real(columns).flatten(-2).transpose(-2, -1)


class Propagation:
    """Each call to direction or newton computes one fresh path from the reset."""

    def __init__(self, x, rate):
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != 6 or rate.shape != (*x.shape[:2], 3):
            raise ValueError("Expected commands [batch, length, 6] and paired triples")
        if not (x[..., 4] == 1).all():
            raise ValueError("Endpoint measurements required")
        bit = x[..., 3]
        self.bit = bit.bool()
        self.time = x[..., 5] * (pi / 2)
        e2 = ((1 - x[..., 5]) * (pi / 2)).sin().square()
        # Retain both power and both phase coordinates for the Newton initialization.
        a, b, z, v, w = torch.eye(5, dtype=x.dtype, device=x.device).unbind()
        r = bit[..., None]
        term = e2[..., None] * ((1 - r) * z + r * v - w)
        mat = torch.stack(
            (a + (1 - r) * b, b + r * a, z - (1 - r) * term, v - r * term, w + term), -2
        )
        initial = torch.cat((x[:, 0, :2], -w[2:].expand(len(x), -1)), -1)
        path = (prefix(mat) @ initial[:, None, :, None]).squeeze(-1)
        q = before(initial, path)
        held = torch.where(self.bit, q[..., 2], q[..., 3])
        lag = torch.cat((torch.zeros_like(e2[:, :1]), -e2[:, :-1] * (bit[:, 1:] != bit[:, :-1])), 1)
        self.slope, power, local = rate.unbind(-1)
        self.offset = 1 + power * held + local * lag
        phase = path[..., :2].remainder(4) * (pi / 2)
        guess = torch.polar((1 + path[..., 2:4]).clamp_min(0).sqrt(), phase)
        self.start = torch.cat((guess, torch.zeros_like(guess[..., :1])), -1)
        unit = torch.exp((0.5j * pi) * initial[:, :2])
        self.reset = torch.cat((unit, torch.zeros_like(unit[:, :1])), -1)

    def field(self, trajectory):
        z, v, _ = before(self.reset, trajectory).unbind(-1)
        return torch.where(self.bit, z, v)

    def direction(self, previous, repair=False):
        f = self.field(previous)
        t = self.time * (self.offset + self.slope * (f.abs().square() - 1))
        h = t * f.abs()
        a = t * torch.sinc(h / pi) * f
        c = h.cos()
        zero = torch.zeros_like(c)

        def matrix(row0, row1, row2):
            return torch.stack([torch.stack(row, -1) for row in (row0, row1, row2)], -2)

        op = matrix(
            (torch.where(self.bit, 1.0, a), zero, torch.where(self.bit, 0.0, -c)),
            (zero, torch.where(self.bit, a, 1.0), torch.where(self.bit, -c, 0.0)),
            (torch.where(self.bit, 0.0, c), torch.where(self.bit, c, 0.0), a.conj()),
        )
        path = (prefix(op) @ self.reset[:, None, :, None]).squeeze(-1)
        if not repair:
            return path
        y = self.field(path)
        gap = torch.where((y == 0) | (f == 0), y.angle() - f.angle(), (y * f.conj()).angle())
        one = torch.ones_like(c)
        bit = self.bit.to(c.dtype)
        shear = matrix((one, 1 - bit, (1 - bit) * gap), (bit, one, bit * gap), (zero, zero, one))
        phase = prefix(shear)[..., :2, 2]
        return torch.cat((path[..., :2] * torch.exp(1j * phase), path[..., 2:]), -1)

    def newton(self, previous, normalize=False):
        y, j = linearization(
            before(self.reset, previous), self.bit, self.time, self.offset, self.slope
        )
        defect = torch.view_as_real(y - previous).flatten(-2)
        base = torch.eye(7, dtype=j.dtype, device=j.device)[-1].expand(*j.shape[:2], 1, 7)
        op = torch.cat((torch.cat((j, defect[..., None]), -1), base), -2)
        step = prefix(op)[..., :6, 6]
        path = previous + torch.view_as_complex(step.reshape(*previous.shape, 2).contiguous())
        if normalize:
            length = torch.linalg.vector_norm(path, dim=-1, keepdim=True)
            path = torch.where(
                length == 0,
                self.reset[:, None],
                sqrt(2) * path / length.clamp_min(torch.finfo(j.dtype).tiny),
            )
        return path


def output(trajectory):
    return (trajectory[..., 0] * trajectory[..., 1]).real
