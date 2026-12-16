"""Same observations and weights for both predictions. No late label is used to fit."""

from itertools import product
import numpy as np
import pytest
import torch

from harness import TASKS
from harness.evaluation import evaluate
import joint
import shares as s
from scripts import share_contrasts as study
from scripts import share_controls as controls


@pytest.mark.parametrize("group", s.GROUPS[:5])
def test_matched_quartets_and_clean_margin(group):
    x, y, r = s.population(9401, 256, group)
    laws = 3 if group in ("delay", "compound") else 4
    c, d = x.T.reshape(2, laws, 2, 2, -1)
    np.testing.assert_array_equal(c[:, :, 0], c[:, :, 1])
    np.testing.assert_array_equal(d[:, 0], d[:, 1])
    assert np.all(np.sign(y) == np.sign(r))
    assert np.all(np.sign(y[:, :3]) == np.sign(y[:, :1]))
    assert np.all(
        np.sign(y[:, 3].reshape(laws, 2, 2, -1))
        == np.array([[-1, 1], [1, -1]])[None, :, :, None]
    )
    if group != "novel":
        assert np.all(np.sign(y[:, -1]) * (5 * r[:, 1] - 4 * r[:, 0]) > 0.02)
    else:
        assert np.any(np.sign(y[:, -1]) * (5 * r[:, 1] - 4 * r[:, 0]) < 0)


@pytest.mark.parametrize("law", s.LAWS)
def test_reproduces_old_labels_and_truncates_profiles(law):
    rng = np.random.default_rng(9402)
    rates = [rng.uniform(a, b, 64) for a, b in ((0.8, 2), (2.8, 5.4), (0.43, 0.67))]

    def pairs(train):
        return s.responses(*s.LAWS[law], *rates, novel=False, train=train)

    for (c, d), (a, b), (old, y) in zip(
        pairs(True), pairs(False), joint.device(law, *rates), strict=True
    ):
        np.testing.assert_array_equal(c, a[:, :3])
        np.testing.assert_array_equal(d, b[:, :3])
        np.testing.assert_allclose(c[:, 1], old, atol=1e-14)
        np.testing.assert_allclose(b, y, atol=1e-14)


def test_training_symmetry_and_controls():
    with s.installed():
        a, b = [TASKS[n].batches(9403, 128, 512) for n in s.TASK_NAMES]
    for k in a:
        assert torch.equal(a[k][0], b[k][0])
        if k != "train":
            assert torch.equal(a[k][1], b[k][1])
    assert torch.equal(a["train"][1].abs(), b["train"][1])
    assert (a["train"][1][:, 1].sign() == a["train"][1][:, 1, :1].sign()).all()
    half, double = a["half"][1], a["double"][1]
    assert torch.equal(4 * half[:, :, :4], double[:, :, :4])
    assert torch.equal(half[:, :, 4:], double[:, :, 4:])
    truth = {k: y.numpy() for k, (_, y) in a.items() if k != "train"}
    for bank, name in product((a, b), controls.METHODS):
        pred = controls.predict(bank, name, bank is b)
        assert pred.keys() == truth.keys()
        np.testing.assert_allclose(
            pred["usual"], s.project(torch.from_numpy(pred["id"])).numpy(), atol=1e-13
        )
    for v in s.summarize(truth, truth).values():
        assert v["ratio30_error"] == 0
    ties = s.summarize({k: np.zeros_like(v) for k, v in truth.items()}, truth)
    assert all(ties[k]["ratio30_either_flip"] == 0.75 for k in s.GROUPS)


@pytest.mark.parametrize("name", s.TASK_NAMES)
def test_network_readout(name):
    with s.installed():
        task = TASKS[name]
        bank = task.batches(9404, 128)
        for arm, geometry in (
            ("swiglu", "local"),
            ("liquid", "equal"),
            ("mlp", "equal"),
            ("liquid", "log"),
            ("gru", "scaled"),
        ):
            torch.manual_seed(9405)
            model = s.Forecast(task, 32, arm=arm, geometry=geometry)
            p = evaluate(model, task, bank=bank)
            x = bank["id"][0]
            y = model(x)
            flipped = x.clone()
            flipped[:, 1, 0] *= -1
            torch.testing.assert_close(model(flipped), -y, atol=1e-6, rtol=1e-6)
            a, b, c, d, e, f = y.unbind(-1)
            expected = torch.stack(
                (a, b, 5 * b - 4 * a, 17 * b - 16 * c, 5 * e - 4 * d, 17 * e - 16 * f),
                -1,
            )
            np.testing.assert_allclose(
                p.predictions["usual"], expected.detach().numpy(), atol=5e-6
            )
            if geometry == "local":
                assert all(p.metrics[g]["ratio30_error"] == 0.5 for g in s.GROUPS)
            torch.testing.assert_close(
                model.double()(x.double()), y.double(), atol=4e-6, rtol=1e-5
            )


def test_panel():
    assert len(study.ARMS) == 20 and len(study.MODELS) == 48
    assert len(set(controls.SEEDS)) == 32
    assert len(set(study.hypotheses())) == 59808
