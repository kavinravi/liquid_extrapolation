import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS
from keyed import LOOKUP, commands, episodes
from recall import SYSTEMS, evaluate, installed, model


@pytest.mark.parametrize("law", ["log", "turn"])
def test_new_law(law):
    x = episodes(np.random.default_rng(97132), 4, mixed=True)
    expected = evaluate(x, law)
    for i, row in enumerate(commands(x).astype(float)):
        state = np.zeros(2)
        for j, (u, h) in enumerate(row):

            def rhs(t, w):
                q, v = w
                p = (q - u) ** 2 + v * v
                speed = (
                    1 + 0.8 * np.log(1 + 2 * p)
                    if law == "log"
                    else 1.05 + 0.35 * p + 0.16 * np.sin(6 * p)
                )
                return speed * np.array([-v, q - u])

            if h:
                sol = solve_ivp(rhs, (0, h), state, method="DOP853", rtol=1e-12, atol=1e-14)
                assert sol.success
                state = sol.y[:, -1]
            assert abs(expected[i, j] - state[0]) < 1e-10


def test_common_bank():
    with installed():
        assert len(TASKS) == len(SYSTEMS)
        rows = [t.batches(31, 8, 12, case_seed=1180) for t in TASKS.values()]
        for name, (x, y) in rows[0].items():
            assert all(torch.equal(x, b[name][0]) for b in rows)
            assert all(not torch.equal(y, b[name][1]) for b in rows[1:])


@pytest.mark.parametrize("rule", ["input", "scan", "energy"])
def test_affine_special_case(rule):
    with installed():
        task = TASKS["recall_spin"]
        torch.manual_seed(9155)
        net = model(task, 32, kind="basis", rule=rule).double()
        torch.manual_seed(9155)
        ref = model(task, 32, kind="single", rule=rule).double()
        a = torch.tensor(episodes(np.random.default_rng(1307), 8, mixed=True), dtype=torch.double)
        u, v = a.clone().requires_grad_(), a.clone().requires_grad_()
        p, q = net(u), ref(v)
        torch.testing.assert_close(p, q)
        (gu,) = torch.autograd.grad(p.sum(), u)
        (gv,) = torch.autograd.grad(q.sum(), v)
        torch.testing.assert_close(gu, gv)


def test_sharp_uses_scores_and_matches_soft_at_rescaled_values():
    with installed(), torch.no_grad():
        x = torch.from_numpy(episodes(np.random.default_rng(17101), 24))

        def make(mode):
            torch.manual_seed(3210)
            return model(TASKS["recall_log"], 32, kind="basis", read=mode)

        sharp, soft = make("sharp"), make("soft")
        sharp.score.copy_(0.02 * torch.randn(4, 4))
        soft.score.copy_(4 * sharp.score)
        torch.testing.assert_close(sharp.read(x), soft.read(x), atol=2e-7, rtol=0)
        sharp.score.copy_(torch.eye(4)[LOOKUP])
        np.testing.assert_array_equal(sharp.read(x).numpy()[..., 0], commands(x.numpy())[..., 0])
