import numpy as np
import pytest
import torch

import planar
import readouts
import retiming as rt
from harness import TASKS
from harness.tasks import validate_bank
from planar.models import Field
from retiming.models import Kick, clock


def test_held_measurements_and_durations_match_exactly():
    seen = {}
    for p in rt.PAIRS:
        base, x = rt.teaching(123, p, 256)
        np.testing.assert_array_equal(base, seen.setdefault("base", base))
        assert x.shape == (256, 6, 5)
        np.testing.assert_array_equal(x[:, 0, :3], base[:, 0, :3])
        assert (x[..., 3].sum(1) == 1).all()
        live = x[..., 4] > 0
        assert live.sum() == 4 * len(x)
        assert (x[..., 3].argmax(1) == live.sum(1) - 1).all()
        assert (np.diff(live.astype(int), axis=1) <= 0).all()
        if p != "fixed":
            for cmd in (0, 1):
                times = np.sort(x[..., 4][live & (x[..., 2] == cmd)])
                np.testing.assert_array_equal(times, seen.setdefault(cmd, times))
    with pytest.raises(ValueError):
        rt.teaching(123, "fixed", 6)


@pytest.mark.parametrize("family", rt.FAMILIES)
def test_retokenizing_keeps_scalar_labels_and_duration(family):
    with rt.installed():
        original = None
        for p in rt.PAIRS:
            task = TASKS[f"retiming_{family}_oblique_{p}"]
            bank = task.batches(119, 12, 16)
            validate_bank(task, bank)
            x, y = bank["train"]
            law = rt.system(119, family, "oblique")
            expected = planar.simulate(x.numpy(), law)[1].astype("f")
            np.testing.assert_array_equal(y.sum(1)[:, 0].numpy(), expected)
            if original is None:
                original = bank
            assert torch.equal(y.sum(1), original["train"][1].sum(1))
            assert not y[x[..., 3] == 0].any()
            for k in rt.SPLITS[1:]:
                for a, b in zip(bank[k], original[k], strict=True):
                    assert torch.equal(a, b)
            for k in rt.TEST:
                z, v = bank[k]
                assert torch.equal(v[:, -1], bank["id"][1][:, -1])
                np.testing.assert_array_equal(
                    planar.simulate(z.numpy(), law)[1].astype("f"), v[:, -1, 0].numpy()
                )


@pytest.mark.parametrize("p", rt.PAIRS)
def test_equivalence_on_even_lengths_is_exact_through_backward(p):
    torch.manual_seed(67)
    _, x = rt.teaching(842, p, 32)
    u = torch.from_numpy(x).double()
    a, b = (Kick(None, 32, i).double() for i in (False, True))
    for q, r in zip(a.parameters(), b.parameters(), strict=True):
        with torch.no_grad():
            q.normal_(std=0.15)
            r.copy_(q)
    symmetric = (a(u) == b(u)).all(-1).all(-1)
    assert torch.equal(symmetric, (u[..., 4] > 0).sum(-1) % 2 == 0)
    for net in (a, b):
        v = net.states(u)
        y = readouts.observe(v[:, -1].detach().numpy(), net.sensor.detach().numpy() * 2)
        np.testing.assert_allclose(y, net(u).sum(1)[:, 0].detach().numpy(), atol=2e-14, rtol=0)
        (net(u) - 1.5).square().mean().backward()
    assert all(
        torch.equal(q.grad, r.grad) for q, r in zip(a.parameters(), b.parameters(), strict=True)
    ) == (p != "adjacent")


def test_padding_after_the_readout_has_no_effect():
    torch.manual_seed(82)
    with rt.installed():
        task = TASKS["retiming_linear_unit_even"]
        nets = [
            clock(task, 32),
            Field(task, 32, "liquid"),
            readouts.models.Sequence(task, 32, "gru"),
        ]
    _, x = rt.teaching(34, "even", 20)
    for net in nets:
        net.eval().double()
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(std=0.1)
            u = torch.from_numpy(x).double()
            v = net(u)
            for end in (2, 4, 6):
                keep = u[:, end - 1, 3] == 1
                torch.testing.assert_close(v[keep, :end], net(u[keep, :end]), atol=2e-14, rtol=0)
            assert not v[u[..., 3] == 0].any()


def test_duration_summary_detects_an_unmatched_reading():
    from scripts.retiming_checks import check_design

    with rt.installed():
        bank = TASKS["retiming_linear_unit_even"].batches(642, 16, 128)
        info = check_design(bank, "even", {})
        assert info["count_2"] == info["count_6"] == 32
        bank["seven"][1][0, -1, 0] += 1
        with pytest.raises(ValueError, match="Unmatched"):
            check_design(bank, "even", {})


def test_retiming_contrasts_use_physical_records_as_paired_draws():
    from itertools import product

    from scripts.retiming_summary import MODELS, PANELS, SEEDS, compute

    def mock(panel, policy, model, seed):
        value = {"fixed": 0.7, "jitter": 0.65, "even": 0.4, "adjacent": 0.5}[policy]
        return dict(
            id_ok=(model, seed, policy) != ("shifted", SEEDS[0], "adjacent"),
            first=True,
            id=0.1,
            seven=value,
            eight=1 - value,
            switch=0.2,
            long=0.5,
        )

    grid = {k: mock(*k) for k in product(PANELS, rt.PAIRS, MODELS, SEEDS)}
    tests, draws = compute(grid)
    assert len(tests) == 5364 and len(draws) == 25344
    for t in tests:
        if t["policy"] == "adjacent" and t["reference"] == "even":
            assert t["qualified"] == 24 - (t["model"] == "shifted")
            if t["model"] == "shifted":
                assert t["direction"] == 0
            else:
                assert (
                    t["direction"]
                    == {
                        "switch": 0,
                        "long": 0,
                        "seven": -1,
                        "margin": -1,
                        "eight": 1,
                        "interaction": 1,
                    }[t["metric"]]
                )
                if t["metric"] == "interaction":
                    assert t["benefit"] == pytest.approx(0.2)
                    assert t["p_holm"] == pytest.approx(5364 * 2**-23)
