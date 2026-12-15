import torch

from scripts.tail_clock import numerical, optimal


def test_formula():
    assert len(numerical()) == 8


def test_sharp_gain_and_composition():
    gen = torch.Generator().manual_seed(74)

    def draw():
        return torch.rand(2000, generator=gen, dtype=torch.float64)

    p, q, R, t = 0.02 + 0.96 * draw(), 0.02 + 0.96 * draw(), 0.02 + draw(), draw()
    r, s = 6 * draw(), 6 * draw()
    f = optimal(r, p, q, R, t)
    g = optimal(s, p, q, R, t)
    assert ((f - g).abs() <= torch.maximum(p, q) ** t * (r - s).abs() + 1.0e-11).all()
    true = p * torch.minimum(r, R) + q * (r - R).clamp_min(0)
    torch.testing.assert_close(optimal(f, p, q, R, 1 - t), true, atol=1.0e-11, rtol=1.0e-11)
    z = optimal(torch.zeros_like(r), p, q, R, t)
    assert (z == 0).all()
    # Attain the bound at points that stay in the favorable linear region.
    x = torch.where(p >= q, R / 4, 3 * R / q)
    y = torch.where(p >= q, R / 2, 4 * R / q)
    torch.testing.assert_close(
        optimal(y, p, q, R, t) - optimal(x, p, q, R, t),
        torch.maximum(p, q) ** t * (y - x),
        atol=1.0e-11,
        rtol=1.0e-11,
    )
