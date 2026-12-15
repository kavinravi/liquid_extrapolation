import os

import numpy as np
import pytest
import torch
from torch import nn

from harness import TASKS, available, build_model, check_model, evaluate, get_task
from harness.evaluation import predict, refined, score
from src.models import CfC
from study.models import Hybrid


def test_catalog_excludes_reserved_levels_and_pairs_cases():
    assert len(TASKS) == 23
    for t in ("register", "pendulum", "switching"):
        a = TASKS[t].batches(421, 4, 12, case_seed=99)
        b = TASKS[t].batches(425, 4, 12, case_seed=99)
        assert not any(k in a for k in ("h1", "h2"))
        assert not torch.equal(a["train"][0], b["train"][0])
        for k in a.keys() - {"train"}:
            for x, y in zip(a[k], b[k], strict=True):
                assert torch.equal(x, y)
    with pytest.raises(ValueError, match="Unknown development task"):
        get_task("heldout")


@pytest.mark.parametrize("task", [*TASKS])
def test_all_advertised_models_and_an_external_predictor(task):
    t = get_task(task)
    if task == "parwh" and not os.environ.get("PARWH_ZIP"):
        with pytest.raises(ValueError, match="PARWH_ZIP"):
            t.batches(8, 4)
        return
    bank = t.batches(43, 4)
    x = bank["id"][0][:2, :5]
    with torch.no_grad():
        for name in available(t):
            y = build_model(t, name, 16)(x)
            assert y.shape == (*x.shape[:2], t.output_dim) and y.isfinite().all(), (task, name)
    net = build_model(t, "examples.plugins:recurrent", 8)
    net.rnn.eval()
    report = evaluate(net, task, bank=bank, batch_size=48)
    assert net.training and not net.rnn.training
    assert np.isfinite(report.primary)
    assert report.primary == report.metrics[t.primary][t.metric]
    cases = report.cases[t.primary]
    expected = cases.mean() if t.classification else np.sqrt(np.mean(cases**2))
    assert report.primary == pytest.approx(expected, abs=1e-10)
    assert report.metrics == score(t, bank, report.predictions).metrics
    assert set(report.predictions) >= bank.keys()


class Tap(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x, dt):
        self.last_dt = dt.detach().clone()
        return x * dt


@pytest.mark.parametrize("placement", ["last", "first", "both"])
@pytest.mark.parametrize("task", ["register", "switching", "permutation", "relay"])
def test_cell_gets_raw_intervals_in_the_chosen_blocks(placement, task):
    t = get_task(task)
    m = build_model(t, dict(cell=__name__ + ":Tap", placement=placement, position="none"), 16)
    x = t.batches(53, 4)["id"][0]
    m(x)
    taps = [v for v in m.modules() if isinstance(v, Tap)]
    assert len(taps) == (2 if placement == "both" else 1)
    assert all(torch.equal(layer.last_dt, x[..., -1:]) for layer in taps)
    assert m.slopes.count_nonzero() == 0


def test_replacement_can_reproduce_the_frozen_core():
    m = build_model("switching", dict(cell="src.models:CfC"), 32)
    reference = Hybrid("switching", "cfc", 32)
    assert isinstance(m.last.sub.cell, CfC)
    reference.load_state_dict(
        {k.replace("last.sub.cell.", "last.sub."): v for k, v in m.state_dict().items()}
    )
    x = TASKS["switching"].batches(373, 8)["dt2"][0]
    assert torch.equal(m(x), reference(x))


class Broken(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        y = x[..., :2]
        if self.kind == "reset":
            return y + self.calls
        if self.kind == "prefix":
            return y + x[:, -1:, :2].sum(-1, keepdim=True) + x[:, -1:, -1:] * x.shape[1]
        if self.kind == "batch":
            return y + len(x)
        if self.kind == "dtype":
            return y.double()
        if self.kind == "mutation":
            return y.zero_()
        if self.kind == "nan":
            return y * float("nan")
        if self.kind == "shape":
            return y[:, -1]
        if self.kind == "tuple":
            return y, None
        raise ValueError(self.kind)


@pytest.mark.parametrize(
    "kind", ["batch", "prefix", "reset", "dtype", "mutation", "nan", "shape", "tuple"]
)
def test_bad_models_are_rejected_without_mutating_the_dataset(kind):
    x = TASKS["register"].batches(17, 5)["id"][0]
    net = Broken(kind)
    clean = x.clone()
    with pytest.raises((ValueError, FloatingPointError)):
        check_model(net, "register", x)
    assert torch.equal(clean, x) and net.training


class Observations(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[..., : self.n]


@pytest.mark.parametrize("task", ["pendulum", "switching"])
def test_future_observation_poisoning_and_refinement(task):
    t = get_task(task)
    bank = t.batches(29, 4)
    model = Observations(t.observed)
    clean = evaluate(model, t, bank=bank)
    x, y = bank[t.primary]
    corrupt = x.clone()
    corrupt[:, 1:, : t.observed] += 50
    noisy = predict(model, t, {t.primary: (corrupt, y)}, "cpu", 3)
    assert not np.array_equal(clean.predictions[t.primary], noisy[t.primary])
    key = t.primary + "_path"
    np.testing.assert_array_equal(clean.predictions[key], noisy[key])
    assert not clean.id_ok
    if task == "switching":
        np.testing.assert_array_equal(clean.predictions["dt2_fine"], noisy["dt2_fine"])
        fine = refined(x, 3)
        assert not fine[:, 1:, 0].any()
        torch.testing.assert_close(fine[..., -1].unflatten(1, (-1, 3)).sum(-1), x[..., -1])


def test_reject_changed_predictions_and_unpaired_targets():
    task = TASKS["cascade"]
    bank = task.batches(197, 5)
    r = evaluate(Observations(1), task, bank=bank)
    with pytest.raises(ValueError, match="keys"):
        score(task, bank, {k: v for k, v in r.predictions.items() if k != "x8"})
    bank["x8_fine"][1][:, -1] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        score(task, bank, r.predictions)
    r.predictions["id"][0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        score(task, bank, r.predictions)


def test_suffix_and_neighbor_leaks_rejected_before_shape_probes():
    class Neighbor(nn.Module):
        def forward(self, x):
            return x[..., :2] + x[..., :2].mean(0)

    class Future(nn.Module):
        def forward(self, x):
            return x[:, -1:, :2].expand(-1, x.shape[1], -1)

    x = torch.arange(4 * 24 * TASKS["register"].input_dim, dtype=torch.float32).reshape(4, 24, -1)
    with pytest.raises(ValueError, match="row_independence"):
        check_model(Neighbor(), "register", x)
    for samples in (x, x[:1].expand_as(x)):
        with pytest.raises(ValueError, match="future"):
            check_model(Future(), "register", samples)


def test_shape_discrepancies_rechecked_at_higher_precision():
    class Roundoff(nn.Module):
        def forward(self, x):
            return x[..., :2] + (0.001 if len(x) == 1 and x.dtype == torch.float32 else 0)

    x = TASKS["register"].batches(39, 4)["id"][0]
    checks = check_model(Roundoff(), "register", x)
    assert checks["batch_shape"] >= 0.0009
    assert checks["batch_shape_fp64"] == 0
    with pytest.raises(ValueError, match="batch_shape_fp64"):
        check_model(Broken("batch"), "register", x)


@pytest.mark.parametrize("rate", [float("inf"), float("nan"), 0.0, -1])
def test_cell_rejects_invalid_rate(rate):
    with pytest.raises(ValueError, match="rate"):
        build_model("register", dict(cell="examples.plugins:Decay", kwargs=dict(rate=rate)), 8)


def test_training_only_leak_and_dropout_control():
    from harness.evaluation import check_training

    class Leaker(nn.Module):
        def forward(self, x):
            return x[..., :2] + (x[:, -1:, :2] if self.training else 0)

    task = TASKS["register"]
    x = task.batches(17, 4)["id"][0]
    check_model(Leaker(), task, x)
    with pytest.raises(ValueError, match="future.*training"):
        check_training(Leaker(), task, x)
    model = nn.Sequential(nn.Dropout(0.5), nn.Linear(task.input_dim, 2)).eval()
    before = torch.random.get_rng_state()
    checks = check_training(model, task, x)
    assert max(checks.values()) == 0
    assert torch.equal(before, torch.random.get_rng_state()) and not model.training


def test_tiny_argmax_change_still_triggers_precision_check():
    class Tie(nn.Module):
        def forward(self, x):
            y = x.new_zeros((*x.shape[:2], 2))
            if x.dtype == torch.float32 and x.size(1) == 1:
                y[..., 1] += 1e-8
            return y

    x = TASKS["register"].batches(39, 4)["id"][0]
    checks = check_model(Tie(), "register", x)
    assert checks["prefix_flips"] == len(x)
    assert checks["prefix_fp64"] == 0


@pytest.mark.parametrize("arm", ["swiglu", "gru", "lstm", "liquid", "cfc"])
def test_dense_op_counts_against_hand_formula(arm):
    from harness.cost import operations

    task = TASKS["switching"]
    width = 32
    model = build_model(task, arm, width)
    x = task.batches(0, 2)["id"][0][:1]
    t = x.size(1)
    expected = (
        2 * t * (20 * width**2 + width * (task.input_dim + task.output_dim)) + 8 * t**2 * width
    )
    result = operations(model, x)
    assert result["forward_flops"] == sum(result["counted_ops"].values()) == expected
    assert model.training


@pytest.mark.parametrize("task", ["dense_even12", "switching", "hold_relay", "register"])
def test_input_pairing_is_verified_independently_of_predictions(task):
    from harness.tasks import validate_bank

    t = TASKS[task]
    bank = t.batches(193, 4)
    validate_bank(t, bank)
    split = {
        "dense_even12": "act192",
        "switching": "id",
        "hold_relay": "x8_fine",
        "register": "len64_g40_flip",
    }[task]
    bank[split][0][0, 1, 0] += 0.3
    with pytest.raises(ValueError):
        validate_bank(t, bank)
