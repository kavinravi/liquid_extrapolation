import math

import pytest
import torch
from scipy.linalg import expm

from aliasing import BASE, JITTER, Phase, controls, installed, simulate
from harness import TASKS, get_task
from harness.tasks import validate_bank


def test_continuous_twins():
    u, m, d = controls(5, 311)
    for t in (1.0, 2.0, 1.5):
        h = torch.full_like(d, t)
        a = simulate(u, m, h, 0)
        b = simulate(u, m, h, 1)
        assert torch.equal(a[0][:, :, 2:], b[0][:, :, 2:])
        assert torch.equal(a[1], b[1]) == t.is_integer()
        assert torch.equal(a[0], b[0]) == t.is_integer()
    for branch in (0, 1):
        x, y = simulate(u, m, d, branch)
        q = torch.zeros(2, dtype=torch.double)
        for i in range(d.shape[1]):
            mode = int(m[0, i])
            damping = 0.18 + 0.2 * mode
            w = 0.55 + 0.57 * mode + math.tau * branch
            center = torch.tensor([u[0, i], 0.0], dtype=torch.double)
            mat = torch.tensor([[-damping, -w], [w, -damping]], dtype=torch.double)
            q = center + torch.tensor(expm(mat.numpy() * float(d[0, i]))) @ (q - center)
            torch.testing.assert_close(q.float(), y[0, i], atol=1e-6, rtol=0)


def test_cohort_matching():
    old = set(TASKS)
    with installed():
        banks = [v.batches(43, 18, 256, case_seed=45) for v in TASKS.values()]
        for bank, task in zip(banks, TASKS.values(), strict=True):
            validate_bank(task, bank)
            for k in bank.keys() - {"train", "id"}:
                for x, y in zip(bank[k], banks[0][k], strict=True):
                    assert torch.equal(x, y)
        x, y, z = (bank["train"][0] for bank in banks)
        assert torch.equal(x[..., 2:4], y[..., 2:4])
        assert torch.equal(z[..., 2:], y[..., 2:])
        assert (x[..., 4] == BASE).all()
        assert ((y[..., 4] / BASE - 1).abs() == JITTER).all()
        assert not torch.equal(y, z)
    assert set(TASKS) == old


@pytest.mark.parametrize("dt", [1.0, 2.0, 1.5])
def test_branch_equality(dt):
    with installed():
        task = get_task("clock_regular")
        x = task.batches(48, 4)["id"][0].clone()
        x[..., -1] = BASE * dt
        nets = [Phase(task, 32, branch=b) for b in (0, 1)]
        outputs = [net(x) for net in nets]
        for out in outputs:
            out.square().mean().backward()
        assert torch.equal(*outputs) == dt.is_integer()
        assert torch.equal(*(net.raw.grad for net in nets)) == dt.is_integer()


def test_identifiable_and_unidentifiable_controls():
    import numpy as np
    from scripts.alias_scores import estimate, geometry
    from scripts.alias_scores import simulate as extrapolate

    with installed():
        banks = [v.batches(555, 18, 192, case_seed=50) for v in TASKS.values()]
    x, y = banks[0]["half_low"]
    a, b = y.numpy().astype(float), banks[0]["half_high"][1].numpy().astype(float)
    p = estimate(*banks[0]["train"])
    q = estimate(*banks[2]["train"])
    np.testing.assert_allclose(q[:, 1] - p[:, 1], math.tau, atol=1e-6)
    low, high = extrapolate(x, p), extrapolate(x, q)
    means = (low + high) / 2
    r = geometry(a, b, means, means)
    assert r["joint"] == pytest.approx(r["floor"], abs=1e-10)
    assert geometry(a, b, low, high)["joint"] < 1e-6
    assert geometry(a, b, high, high)["joint"] > r["joint"]


def test_alias_decision():
    from scripts.alias_scores import compare

    rows = [
        dict(
            cohort="varied",
            model=m,
            seed=s,
            shift=h,
            low=0.1,
            high=0.1,
            joint=0.1,
            floor=0.4,
            benefit=0.3,
            midpoint_error=0,
            contrast_error=0.1,
            separation=0.6,
            qualified=m != 0,
        )
        for m in range(10)
        for s in range(12)
        for h in ("near", "half")
    ]
    summary, results = compare(rows)
    assert len(summary) == 20
    assert [x["passes"] for x in results] == [False] + [True] * 9
    with pytest.raises(ValueError, match="Duplicate"):
        compare(rows + rows[:1])
