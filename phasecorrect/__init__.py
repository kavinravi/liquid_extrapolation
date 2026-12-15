"""Two affine scans for the endpoint sensor of the mixed rotation model."""

from math import pi

import torch


def prefix(matrices):
    """Inclusive column-action products using adjacent pairs and a reverse expansion."""
    n = matrices.shape[1]
    if n == 1:
        return matrices
    odd = prefix(matrices[:, 1::2] @ matrices[:, : n - 1 : 2])
    even = torch.cat((matrices[:, :1], matrices[:, 2::2] @ odd[:, : (n - 1) // 2]), 1)
    pairs = torch.stack((even[:, : n // 2], odd), 2).flatten(1, 2)
    return torch.cat((pairs, even[:, n // 2 :]), 1)


def nominal(bit, e, angles):
    """Compute the angle pair and powers before each letter by one block-diagonal scan."""
    a, b, z, v, w = torch.eye(5, dtype=e.dtype, device=e.device).unbind()
    m = bit[..., None]
    x = (1 - m) * z + m * v
    term = e.square()[..., None] * (x - w)
    rows = (a + (1 - m) * b, b + m * a, z - (1 - m) * term, v - m * term, w + term)
    op = torch.stack(rows, -2)
    # Power deviations start at (0,0,-1) and avoid subtracting almost equal numbers.
    initial = torch.cat((angles, -w[2:].expand(angles.shape[0], 3)), 1)
    path = (prefix(op) @ initial[:, None, :, None]).squeeze(-1)
    before = torch.cat((initial[:, None], path[:, :-1]), 1)
    q = torch.where(bit.bool(), before[..., 2], before[..., 3])
    return before[..., :2].sum(-1), path[..., :2].sum(-1), q


def lifted(bit, e, total, q, rate):
    """Propagate two complex amplitudes, two powers and two phase shifts, plus 7 products."""
    lag = torch.cat(
        (torch.zeros_like(e[:, :1]), -e[:, :-1].square() * (bit[:, 1:] != bit[:, :-1])), 1
    )
    state, power, local = rate.unbind(-1)
    offset = -(pi / 2) * (power * q + local * lag)
    slope = -(pi / 2) * (state + 0.5)
    angle = pi * total.remainder(2)
    c, s = angle.cos(), angle.sin()
    b, e, c, s, offset, slope = (a[..., None] for a in (bit, e, c, s, offset, slope))
    one, u, v, p0, p1, t, w, d0, d1, uu, uv, vv, a0, b0, a1, b1 = torch.eye(
        16, dtype=e.dtype, device=e.device
    ).unbind()
    y = b * p0 + (1 - b) * p1
    yu = b * a0 + (1 - b) * a1
    yv = b * b0 + (1 - b) * b1
    du, dv = e * c, e * s
    dp = -e.square() * one - 2 * (du * u + dv * v)
    dpu = -e.square() * u - 2 * (du * uu + dv * uv)
    dpv = -e.square() * v - 2 * (du * uv + dv * vv)
    second = offset * one + slope * y
    phase = (e + offset) * (s * u - c * v) + e * (s * t - c * w) + slope * (s * yu - c * yv)
    return torch.stack(
        (
            one.expand(*bit.shape, 16),
            u + du * one,
            v + dv * one,
            p0 + (1 - b) * dp,
            p1 + b * dp,
            t + c * second,
            w + s * second,
            d0 + (1 - b) * (d1 + phase),
            d1 + b * (d0 + phase),
            uu + 2 * du * u + du.square() * one,
            uv + du * v + dv * u + du * dv * one,
            vv + 2 * dv * v + dv.square() * one,
            a0 + du * p0 + (1 - b) * (dpu + du * dp),
            b0 + dv * p0 + (1 - b) * (dpv + dv * dp),
            a1 + du * p1 + b * (dpu + du * dp),
            b1 + dv * p1 + b * (dpv + dv * dp),
        ),
        -2,
    )


def predict(x, rate):
    """Rate shape [batch,length,3], as returned by the mixed controller. Endpoints only."""
    if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != 6 or rate.shape != (*x.shape[:2], 3):
        raise ValueError("Expected paired commands and coefficients")
    if not (x[..., 4] == 1).all():
        raise ValueError("Use endpoint observations")
    bit = x[..., 3]
    e = ((1 - x[..., 5]) * (pi / 2)).sin()
    initial, after, q = nominal(bit, e, x[:, 0, :2])
    op = lifted(bit, e, initial, q, rate)
    path = prefix(op)[..., 0]
    correction = path[..., 7:9].sum(-1)
    auxiliary = path[..., 1:3] + path[..., 5:7]
    amplitude = (1 - 0.5 * auxiliary.square().sum(-1)).clamp(0, 1)
    phase = after.remainder(4) * (pi / 2)
    return amplitude * (phase + correction).cos(), path
