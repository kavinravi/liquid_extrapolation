import numpy as np
import pytest
import torch

import mixing as m
from harness.evaluation import check_model
from harness.tasks import get_task, validate_bank
from mixing.models import MODELS, model


def test_sensors_prefixes_and_noise():
    with m.installed():
        tasks = [get_task("mixing_" + k) for k in m.AMPLITUDES]
        mild, strong = [task.batches(313, 12, 64) for task in tasks]
        for task, bank in zip(tasks, [mild, strong], strict=True):
            validate_bank(task, bank)
            x, y = bank["train"]
            label = m.reference(x.numpy(), m.phases(313)) + m.noise(313, 64)
            np.testing.assert_array_equal(label.astype("f"), y[:, -1, 0].numpy())
            for a, b in bank.values():
                assert not a[:, 1:, :2].any() and not a[:, :-1, 8:11].any()
                assert (a[..., 2:6].sum(-1) == 1).all()
                assert (a[:, -1, 8:10].sum(-1) == 1).all() and not b[:, :-1].any()
                if a is not x:
                    assert not torch.isin(a[:, 0, 0], x[:, 0, 0]).any()
            assert torch.equal(bank["fine"][1][:, -1], bank["mixed"][1][:, -1])
            np.testing.assert_array_equal(
                m.prefix(bank["m96"][0].numpy(), 16, 2), bank["fine"][0].numpy()
            )
        for a, b in [("other", "id"), ("joint", "mixed")]:
            assert all(torch.equal(x, y) for x, y in zip(mild[a], strong[b], strict=True))
            assert all(torch.equal(x, y) for x, y in zip(strong[a], mild[b], strict=True))


def test_command_law_and_long_trajectories():
    x = m.generate(6177, False, 1000, 96, 3)
    uv = x[..., 6:8].astype(float)
    assert np.linalg.norm(uv, axis=-1).max() <= 3
    np.testing.assert_allclose(uv.mean((0, 1)), 0, atol=0.015)
    np.testing.assert_allclose(
        uv.reshape(-1, 2).T @ uv.reshape(-1, 2) / 96000, 1.5 * np.eye(2), atol=0.025
    )
    theta = m.phases(6177)
    y = m.reference(x, theta)
    suspect = np.argsort(abs(y - m.observe(x, theta)))[-8:]
    np.testing.assert_allclose(
        y[suspect], [m.precise(x[i], theta) for i in suspect], rtol=0, atol=1e-9
    )
    with pytest.raises(ValueError):
        m.prefix(x, 97)


def test_exact_angular_recurrence():
    seed = 815
    theta = torch.from_numpy(m.phases(seed))
    c, s = theta.cos(), theta.sin()
    with m.installed(), torch.no_grad():
        task = get_task("mixing_strong")
        bank = task.batches(seed, 37)
        for kind in ("tied", "free", "second", "phase"):
            net = model(task, 32, kind).double()
            w = net.weight.zero_()
            if kind == "tied":
                w.copy_(torch.stack((c, s), 1) / 4)
            elif kind == "phase":
                w[:, 0] = theta / 4
            else:
                w[:, :4] = torch.stack((c, -s, s, c), 1) / 4
            for name in ("id", "mixed", "fine", "other", "joint", "halves"):
                x, y = bank[name]
                torch.testing.assert_close(net(x.double()), y.double(), rtol=0, atol=1e-7)
            z = bank["m24"][0].double()
            torch.testing.assert_close(net.states(z)[:, :5], net.states(z[:, :5]))


@pytest.mark.parametrize("kind", MODELS)
def test_model(kind):
    torch.manual_seed(1123)
    with m.installed():
        task = get_task("mixing_strong")
        x, y = task.batches(145, 8, 24)["train"]
        net = model(task, 32, kind)
        check_model(net, task, x)
        pred = net(x)
        assert pred.shape == y.shape and not pred[:, :-1].any()
        (pred - y).square().mean().backward()
        for w in net.parameters():
            assert w.grad is not None and w.grad.isfinite().all()
        z = x.clone()
        z[:, -1, 10] += np.pi
        torch.testing.assert_close(net(z), -pred, rtol=0, atol=1e-6)


def test_paired_qualification_and_coverage():
    from scripts import mixing_summary as summary

    data = {
        (amp, kind, seed): dict.fromkeys(summary.METRICS, 1.0) | dict(first=True, id_ok=True)
        for amp in m.AMPLITUDES
        for kind in MODELS
        for seed in summary.SEEDS
    }
    for seed in summary.SEEDS:
        data["mild", "tied", seed]["mixed"] = 0.5
    data["mild", "field", summary.SEEDS[0]]["first"] = False
    tests, draws = summary.compute(data)
    assert len(tests) == 540 and len(draws) == 54 * 32
    results = {(r["panel"], r["model"], r["control"], r["metric"]): r for r in tests}
    assert results["mild", "tied", "free", "margin"]["both"]
    assert results["mild", "tied", "field", "mixed"]["direction"] == 0
    data["mild", "free", summary.SEEDS[0]]["zero_id"] = 0.8
    with pytest.raises(ValueError, match="Target mismatch"):
        summary.compute(data)
