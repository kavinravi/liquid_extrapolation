import numpy as np

import mixing as m
from scripts import mixing_fit as f


def test_jacobians():
    x = m.generate(19, False, 64, 8, 3)
    theta = m.phases(71)
    truth = m.observe(x, theta)
    z, jac = list(f.path(x, theta))[-1]
    pred, g, slope = f.response((z, jac), x[:, -1, 8:11])
    np.testing.assert_allclose(pred, truth, atol=1e-14)
    eps = 1e-6

    def diff(d):
        return (m.observe(x, theta + eps * d) - m.observe(x, theta - eps * d)) / (2 * eps)

    actual = np.stack([diff(d) for d in np.eye(4)], 1)
    np.testing.assert_allclose(slope[:, None] * g, actual, rtol=2e-6, atol=2e-7)
    tangent = jac.reshape(len(x), 2, 2, 2).sum(-1) + np.eye(2)
    np.testing.assert_allclose(np.linalg.det(tangent), 1, atol=1e-12)
    for axis in range(2):

        def end(d):
            xt = x.astype(float)
            xt[:, 0, axis] += d
            return list(f.path(xt, theta))[-1][0]

        np.testing.assert_allclose(
            (end(eps) - end(-eps)) / (2 * eps), tangent[:, :, axis], rtol=2e-6, atol=2e-7
        )


def test_moment_with_irrelevant_controls():
    # Exercise all four types, with independent unmarked commands on either side.
    x = m.generate(351, True, 80000, 4, 3)
    theta = m.phases(1991)
    y = m.observe(x, theta)
    pairs = f.moment(x, y, 3)
    np.testing.assert_allclose(pairs, np.stack([np.cos(theta), np.sin(theta)], 1), atol=0.16)
    estimate, gram, d = f.solve(
        lambda w: f.objective(x[:8192], y[:8192], w), np.arctan2(pairs[:, 1], pairs[:, 0])
    )
    np.testing.assert_allclose(np.sin(estimate - theta), 0, atol=2e-12)
    assert np.linalg.eigvalsh(gram).min() > 0
    losses = d["trace"][d["accepted"], 4]
    assert (np.diff(losses) < 0).all() and losses[-1] < 1e-18


def test_predictive_means():
    x = m.generate(87, False, 50, 16, 3)
    theta = m.phases(81)
    chol = np.array([[0.1, 0, 0, 0], [0.1, 0.2, 0, 0], [0.2, 0, 0.5, 0], [0, 0, 0.1, 0.2]])
    cov = chol @ chol.T
    draws = np.eye(4)
    pred = dict(f.forecasts(x, theta, cov, [2, 16]))
    particles = dict(f.ensemble(x, theta, cov, [2, 16], draws))
    for n, d in pred.items():
        xx = m.prefix(x, n)
        np.testing.assert_allclose(d["point"], m.observe(xx, theta), atol=2e-11)
        np.testing.assert_array_equal(d["gate"], d["kept"] * d["point"])
        np.testing.assert_allclose(d["variance"], ((d["jac"] @ chol) ** 2).sum(1))
        assert (np.abs(d["soft"]) <= np.abs(d["point"])).all()
        expected = np.array([m.observe(xx, theta + v) for v in np.r_[chol.T, -chol.T]])
        np.testing.assert_allclose(particles[n], expected.T, atol=2e-11)


def test_batch_failure_needs_a_solo_discrepancy_in_double():
    import pytest
    from scripts import mixing_replay as replay

    error = "ValueError: Model failed batch_shape_fp64 probe, max error 2.77e-09"
    record = dict(
        key="mixing_strong/59112/field",
        error=error,
        metrics={k: dict(rmse=1.0) for k in replay.SPLITS},
        checks=[
            dict(
                split=k,
                bits=bits,
                solo_diff=2.77e-9,
                solo_bad=int(bits == 32),
                order_bad=0,
                order_diff=0.0,
                rmse=1.0,
            )
            for k in replay.SPLITS
            for bits in (32, 64)
        ],
    )
    with pytest.raises(ValueError, match="diagnostic mismatch"):
        replay.check_failure(record, error)
    record["checks"][-1]["solo_bad"] = 1
    replay.check_failure(record, error)
    assert not replay.recognized("mixing_strong/59112/tied", error)


def test_extended_field_implementation():
    import torch
    from mixing.models import Motion
    from scripts import mixing_precision as precision

    torch.manual_seed(112)
    net = Motion(32, "field").double()
    x = m.generate(3066, False, 9, 16, 3).astype(float)
    x[..., 11] = 0.5
    z, norm = precision.reference(net, x)
    with torch.no_grad():
        states, pred = precision.full(net, torch.from_numpy(x), 3)
        np.testing.assert_allclose(z, states, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            pred[:, -1], net(torch.from_numpy(x))[:, -1, 0].numpy(), atol=1e-12, rtol=0
        )
    np.testing.assert_allclose(z[1], precision.accurate(net, x[1]), atol=1e-12, rtol=0)
    eps = 1e-5
    deriv = []
    for i in range(2):
        d = np.zeros_like(x)
        d[:, 0, i] = eps
        deriv.append(
            (precision.reference(net, x + d)[0] - precision.reference(net, x - d)[0]) / (2 * eps)
        )
    np.testing.assert_allclose(
        norm, np.sqrt((np.array(deriv) ** 2).sum((0, 3))), atol=1e-8, rtol=1e-8
    )
