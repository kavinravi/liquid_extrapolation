"""End-to-end positive controls. The predictors receive inputs alone, never evaluation labels."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from harness import TASKS, check_model, evaluate
from scripts.transfer_results import counts, lookup
from src.tasks import pendulum_step


class StateTable(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.n = task.output_dim
        # The dense counterpart supplies this test oracle, even for evaluating masked-task inputs.
        # This control is ineligible for the single-label benchmark.
        if self.n > 2:
            dense = TASKS[task.name.replace("single_", "dense_")]
            self.register_buffer("frequency", counts(dense.batches(81, 4, 512)["train"]))

    def forward(self, x):
        bits = x[..., :-1]
        assert (bits.sum(-1) == 1).all() and ((bits == 0) | (bits == 1)).all()
        assert (bits[:, 0, : self.n].sum(-1) == 1).all()
        if self.n == 2:
            ids = bits.argmax(-1)
            state = ids[:, 0]
            path = []
            for op in ids.unbind(1):
                state = torch.where(op < 2, op, state)
                path.append(state)
            result = torch.stack(path, 1)
        else:
            assert (bits[:, 1:, -3:].sum(-1) == 1).all()
            result = lookup(self.frequency, x)
        return F.one_hot(result, self.n).to(x)


@pytest.mark.parametrize("name", [n for n, t in TASKS.items() if t.classification])
def test_every_discrete_view_has_a_causal_solution(name):
    task = TASKS[name]
    net = StateTable(task)
    bank = task.batches(12, 4)
    # Identical rows require valid syntactic replacements in the causality probes.
    check_model(net, task, bank["id"][0][:1].expand(3, -1, -1))
    result = evaluate(net, task, bank=bank)
    assert result.primary == 1 and result.id_ok and result.degradation == 0
    assert all(s["exact"] == 1 for s in result.metrics.values() if "exact" in s)
    if task.family == "actions":
        assert result.metrics["equivalent"]["all_four"] == 1
        assert result.diagnostic["first_error"] is None
    if name == "register":
        assert result.metrics["paired"]["both"] == 1


class ExactLinear(nn.Module):
    """Augmented matrix exponential, independent of both closed-form scalar updates."""

    def __init__(self, name):
        super().__init__()
        self.oscillator = name.endswith("oscillator")

    def forward(self, x):
        u, mode, dt = x.double()[..., -3:].unbind(-1)
        matrix = u.new_zeros(*u.shape, 3, 3)
        if self.oscillator:
            f = 1.8 + 2.4 * mode
            matrix[..., 0, 1] = 1
            matrix[..., 1, 0] = -f.square()
            matrix[..., 1, 1] = -0.44 * f
            matrix[..., 1, 2] = f.square()
        else:
            rate = 0.5 + 3.5 * mode
            matrix[..., 0, 0] = -2
            matrix[..., 0, 1] = 2
            matrix[..., 1, 1] = -rate
            matrix[..., 1, 2] = rate
        step = torch.matrix_exp(matrix * dt[..., None, None])
        state = u.new_zeros(len(x), 2)
        path = []
        for transition, drive in zip(step.unbind(1), u.unbind(1), strict=True):
            augmented = torch.cat((state, drive[:, None]), 1)
            state = (transition[:, :2] @ augmented[..., None]).squeeze(-1)
            path.append(state[:, :1])
        return torch.stack(path, 1).to(x)


@pytest.mark.parametrize("name", ["switching", "grid_oscillator", "cascade", "hold_oscillator"])
def test_independent_solution_scores_near_zero_on_the_physical_grid(name):
    result = evaluate(ExactLinear(name), name, seed=31, eval_size=4)
    assert result.id_ok and result.primary < 2e-6
    if name == "switching":
        assert result.metrics["dt2"]["fine_rollout"] < 2e-6
    else:
        assert result.metrics["x8"]["consistency"] < 2e-6
        assert max(result.cases["x8_fine_endpoints"]) < 2e-6


def test_pendulum_integrator_scores_against_post_step_targets():
    class Physical(nn.Module):
        def forward(self, x):
            q = x.double()
            return pendulum_step(q[..., :2], q[..., 2], q[..., 3], q[..., 4:5], substeps=8).to(x)

    result = evaluate(Physical(), "pendulum", seed=23, eval_size=4)
    assert result.id_ok and result.primary < 2e-6 and result.metrics["long"]["rollout"] < 2e-6


class NumericalFlow(nn.Module):
    """Integrate each held control with an adaptive solver independent of the RK4 generator."""

    def __init__(self, name):
        super().__init__()
        self.duffing = name.endswith("duffing")

    def forward(self, x):
        import numpy as np
        from scipy.integrate import solve_ivp

        state = np.zeros((2, len(x)))
        outputs = []
        for step in x.double().numpy().transpose(1, 2, 0):
            drive, mode, dt = step

            def field(time, flat):
                y, v = flat.reshape(2, -1)
                if self.duffing:
                    dydt = v
                    dvdt = (2 + 3 * mode) * (drive - y) - 0.42 * v - 2.5 * y**3
                else:
                    dydt = np.tanh(1.8 * y + 1.4 * drive + 0.4 * v) - y
                    dvdt = (1 + 2 * mode) * (np.tanh(3 * drive) - v)
                return np.concatenate((dt * dydt, dt * dvdt))

            sol = solve_ivp(field, (0, 1), state.ravel(), method="DOP853", rtol=1e-10, atol=1e-12)
            assert sol.success
            state = sol.y[:, -1].reshape(2, -1)
            outputs.append(state[0])
        return torch.from_numpy(np.stack(outputs, axis=1)[..., None]).to(x)


@pytest.mark.parametrize("name", ["relay", "duffing"])
def test_adaptive_flow_tracks_nonlinear_targets(name):
    result = evaluate(NumericalFlow(name), name, seed=28, eval_size=3)
    assert result.id_ok and result.primary < 2e-5
    assert result.metrics["zero"]["jump"] < 1e-7 and result.metrics["x8"]["consistency"] < 2e-6


def test_fixed_filter_matches_independent_measured_tail_calculation():
    import os
    import numpy as np

    if not os.environ.get("PARWH_ZIP"):
        pytest.skip("Set PARWH_ZIP for the measured control")

    class Filter(nn.Module):
        def forward(self, x):
            u = x[..., :1]
            return 0.5 * u + 0.25 * F.pad(u[:, :-1], (0, 0, 1, 0))

    task = TASKS["parwh"]
    bank = task.batches(28, 12)
    result = evaluate(Filter(), task, bank=bank)
    for k, (x, y) in bank.items():
        u = x.numpy()[:, :, 0]
        tail = 0.5 * u[:, 32:] + 0.25 * u[:, 31:-1]
        err = tail.astype(np.float64) - y.numpy()[:, 32:, 0]
        np.testing.assert_allclose(
            result.cases[k], np.sqrt(np.mean(err**2, axis=1)), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            result.metrics[k]["rmse"], np.sqrt(np.mean(err**2)), atol=1e-12, rtol=0
        )
