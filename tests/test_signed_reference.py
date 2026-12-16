import numpy as np
import pytest
import torch

from scripts import signed_reference as ref
from signed import H0, Scalar, Odd, generate


def test_legendre_basis_and_scalar_deployment():
    x, _, _, _ = generate("signed_mix1", 122, 12, "uneven")
    x = x.astype(float)
    torch.manual_seed(472)
    feature = Odd(False).double()
    with torch.no_grad():
        effective = 2 * feature.weight.numpy().ravel()
        xy = x[..., 4:6]
        np.testing.assert_allclose(
            ref.basis(xy.reshape(-1, 2)) @ effective,
            feature(torch.from_numpy(xy)).numpy().ravel(),
            atol=1e-14,
        )
        inp = torch.from_numpy(x.copy())
        inp[..., 5:6] = feature(inp[..., 4:6]) * inp[..., 0:1] * inp[..., -1:].sqrt()
        models, targets = {}, []
        for c in (0, 0.5, 1, 2, "learn"):
            base = Scalar(c).double()
            r, fitted = base.coefficients()
            models[c] = dict(power=0.5, rate=float(r), weights=effective, strength=float(fitted))
            targets.append(base(inp).numpy())
    np.testing.assert_allclose(
        ref.predict(models, x), np.concatenate(targets, -1), atol=1e-7, rtol=0
    )


@pytest.mark.parametrize("p", [0.25, 0.425, 0.5, 0.575, 0.75])
def test_exact_population_estimating_equations(p):
    rng = np.random.default_rng(131)
    b = ref.basis(rng.uniform(-1, 1, (2500, 2)))
    weights = rng.normal(size=36) * 0.19
    t = b @ weights * np.sqrt(H0)
    y = np.tanh(t)
    z = np.tanh(t * 2**p)
    v, power, trace = ref.likelihood([(b, y), (b, z)], np.log(2))
    np.testing.assert_allclose(v, weights, atol=1e-9)
    assert abs(power - p) < 1e-9 and trace[-1, -1] < 1e-10
    q, rec = ref.contrast(t, y, t, z, np.log(2))
    assert abs(q - p) < 5e-9 and np.isfinite(rec).all()
    if p == 0.5:
        # A small error in the reference mean leaves a second-order residual.
        bias = []
        for h in (0.002, 0.001):
            _, rec = ref.contrast(t + h, y, t + h, z, np.log(2))
            assert rec[2, 0] == 0.5
            bias.append(abs(rec[2, 1] - rec[2, 2]))
        assert 3.95 < bias[0] / bias[1] < 4.05


def test_local_projection_reproduces_bilinear_law():
    u, w = np.polynomial.legendre.leggauss(2)
    a = ((u[None, :] + 1 + 2 * np.arange(3)[:, None]) / 3 - 1).ravel()
    x = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)

    def law(z):
        return 0.1 + 0.12 * z[:, 0] - 0.21 * z[:, 1] + 0.15 * z.prod(1)

    coef = ref.projection(x, law(x), 3)
    t = np.random.default_rng(49).uniform(-1, 1, (145, 2))
    np.testing.assert_allclose(np.tanh(ref.logit(t, coef)), law(t), atol=1e-14)
    assert np.isfinite(ref.logit(np.array([[-1, -1], [1, 1]]), coef)).all()


def test_only_the_training_signs_are_used():
    x, y, _, _ = generate("signed_curve0", 75, 1024, "train")
    train = torch.from_numpy(x), torch.from_numpy(y[..., None])
    models, raw = ref.fit(train)
    assert tuple(models) == ref.METHODS
    assert raw["coefficients"].shape[0] == 4 and raw["values"].shape == (2, 2, 2)
    assert all(0.25 <= m["power"] <= 0.75 and 0 < m["rate"] < 8 for m in models.values())
    x[0, 0, -1] *= 0.5
    with pytest.raises(ValueError, match="clock"):
        ref.fit(train)
