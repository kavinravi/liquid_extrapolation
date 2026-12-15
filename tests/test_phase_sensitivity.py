import mpmath as mp
import numpy as np
import pytest

from interference import simulate
from scripts.phase_sensitivity import PROBES, anchor, leading, terminal, measure


def inputs(n, probe, d, theta):
    k, den = PROBES[probe]
    x = np.zeros((1, n, 6))
    x[0, 0, :3] = [theta * 2 / np.pi, 2 / den, 1]
    x[0, k::2, 3] = 1
    x[..., 4:] = 1
    x[0, : 1 + (probe >= 2), 5] = np.arccos(d) * 2 / np.pi
    return x


@pytest.mark.parametrize("probe", range(4))
def test_terminal(probe):
    n = 18
    with mp.workdps(80):
        d = mp.mpf(".04")
        theta, target, history = anchor(n, probe, d)
        assert abs(history[-1][1]) < mp.mpf("1e-70") and abs(mp.sin(target) - 1) < mp.mpf("1e-70")
        x = inputs(n, probe, float(d), float(theta))
        for params in ([0.5, 0, 0], [-0.2, 0.4, 0.7], [0.1, 0.7, -0.9]):
            lift, y = terminal(n, probe, d, theta, params)
            out, _, path = simulate(x, (np.array(params), 0))
            z, v, _ = path[0, -1]
            assert abs(float(y) - out[0, -1]) < 2e-11
            assert abs(complex(mp.expj(lift)) - z * v / abs(z * v)) < 2e-11


def test_leading_terms_and_derivative():
    with mp.workdps(108):
        a = np.array([leading(i) for i in range(3)], float)
        assert abs(np.linalg.det(a)) > 1 and a[1, 2] == 0
        rows, _ = measure(48, 2, mp.mpf("1e-6"), "test", twice=True)
        assert max(r["slope_gap"] for r in rows) < 0.01
        assert max(r["repeat"] for r in rows) < 1e-28


def test_training_inverse():
    from scripts.phase_tradeoff import ETA, mean, recover

    x = np.zeros((4, 7, 6))
    x[:, 0, :3] = [0.5, 1.0, 1]
    x[:, -1, 3] = 1
    x[..., 4:] = 1
    x[:, -1, 4] = 0.5
    for i, pair in enumerate(([0, 5], [1, 4], [0, 4], [1, 5])):
        x[i, pair, 5] = np.arccos(float(ETA)) * 2 / np.pi
    truth = np.random.default_rng(307).uniform(-1, 1, (32, 3))
    for beta in truth:
        np.testing.assert_allclose(mean(beta), simulate(x, (beta, 0))[0][:, -1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(recover(mean(truth)), truth, atol=2e-15, rtol=0)
    blind = recover(mean(truth)[:, :2])
    np.testing.assert_allclose(blind[:, 1:], truth[:, 1:], atol=2e-15, rtol=0)
    assert np.all(blind[:, 0] == 0)
    extreme = recover(np.array([[1e8] * 4, [-1e8] * 4]))
    assert np.max(abs(extreme)) <= 1
    np.testing.assert_allclose(extreme, [[1] * 3, [-1] * 3], atol=2e-15, rtol=0)


@pytest.mark.parametrize("probe", range(4))
def test_extended_updates(probe):
    from scripts.phase_tradeoff import predict, REAL
    from phasecorrect.iterate import Propagation, output
    import torch

    n = 14
    beta = np.array([[0.5, 0, 0], [-1, -0.8, 0.8], [0.3, 0.25, 0.4]])
    ds = np.array([0.02, 0.04, 0.057], dtype=REAL)
    theta = np.array([0.1, 0.034, -0.2], dtype=REAL)
    ans = predict(n, probe, ds, theta, beta)
    cases = np.vstack(
        [inputs(n, probe, float(d), float(t)) for d, t in zip(ds, theta, strict=True)]
    )
    for i, b in enumerate(beta):
        op = Propagation(torch.tensor(cases), torch.tensor(b).expand(3, n, 3))
        state = op.start
        np.testing.assert_allclose(ans[0, i], simulate(cases, (b, 0))[0][:, -1], atol=1e-11, rtol=0)
        for r in range(1, 5):
            state = op.direction(state, True)
            np.testing.assert_allclose(ans[r, i], output(state)[:, -1], atol=1e-11, rtol=0)


def test_outside_small_pulse_regime_has_a_branch_cut():
    with mp.workdps(80):
        d = mp.phi**-4
        x = mp.mpf("-.0398244390740678341651167421263")
        target = (
            2 * mp.nint(((2 * mp.fibonacci(24) + mp.fibonacci(23)) / 6 - 0.5) / 2) + 0.5
        ) * mp.pi

        def gap(theta):
            angle, y = terminal(24, 2, d, theta, (0.5, 0, 0))
            return angle - target, y

        h = mp.mpf("1e-24")
        left, right = (gap(x + s * h) for s in (-1, 1))
        assert abs(right[0] - left[0] - 4 * mp.pi) < mp.mpf("1e-18")
        assert abs(right[1] - left[1]) < mp.mpf("1e-18")
        theta = mp.findroot(lambda t: gap(t)[1], (x, x + mp.mpf("1e-8")))
        lift, y = gap(theta)
        assert abs(y) < mp.mpf("1e-68") and abs(lift - 2 * mp.pi) < mp.mpf("1e-68")
