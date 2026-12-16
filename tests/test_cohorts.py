import numpy as np
import pytest
import torch

import cohorts as c
import shares
from harness import TASKS
from harness.evaluation import evaluate


@pytest.mark.parametrize("group", c.GROUP)
def test_matched_and_blind(group):
    obs, labels = c.readings(np.random.default_rng(4814), group, 5)
    assert np.all(labels[:, : c.PEERS, :2] == 0)
    np.testing.assert_array_equal(obs, labels[..., 2:4])
    a, b = obs[:, c.PEERS :].reshape(-1, 4, 2).transpose(2, 0, 1)
    np.testing.assert_array_equal(a[:, ::2], a[:, 1::2])
    np.testing.assert_array_equal(b[:, :2], b[:, 2:])
    target = labels[:, c.PEERS :, :2].reshape(-1, 4, 2)
    assert (target == [[1, -1], [-1, 1], [1, 1], [-1, -1]]).all()
    z = c.align(obs, np.array([0.1, 0.02]))
    np.testing.assert_allclose(
        z, c.align(obs * [7.38, 1], np.array([0.1, 0.02])), atol=1e-12
    )
    early, p = c.analytic(obs)
    np.testing.assert_array_equal(p["angle"], c.analytic(z)[1]["angle"])
    advanced = c.score(early, p, labels[:, c.PEERS :, :2])
    truth = target[:, :, 1].reshape(5, -1)
    assert (p["angle"] == 0).sum() == 0
    assert advanced["angle_late"] == (p["angle"] != truth).mean()
    assert advanced["common_late"] == (p["common"] != truth).mean()


def test_ratios_only_peer_threshold_and_independent_ties():
    obs, _ = c.readings(np.random.default_rng(4815), "delay", 3)
    r = abs(obs[..., 1]) / np.maximum(obs[..., 0], 0.0001)
    values = np.zeros((3, c.SIZE, 6))
    values[..., 0] = obs[..., 1]
    values[..., 4] = r * np.sign(obs[..., 1])
    a, choices = c.forecast(values)
    observed, ref = c.analytic(np.maximum(obs, [0.0001, -np.inf]))
    np.testing.assert_array_equal(a, observed)
    np.testing.assert_array_equal(choices["ratio"], ref["angle"])
    changed = values.copy()
    changed[:, c.PEERS + 1 :] += 10
    for k, v in c.forecast(changed)[1].items():
        np.testing.assert_array_equal(v[:, 0], choices[k][:, 0])
    ties = c.forecast(np.zeros_like(values))
    table = c.score(*ties, np.ones((3, 4 * c.TARGETS, 2)))
    for rule in c.RULES:
        assert table[rule + "_late"] == 0.5 and table[rule + "_ties"] == 1
        assert table[rule + "_switch"] == table[rule + "_stable"] == 0.75


@pytest.mark.parametrize("model", c.MODELS)
def test_inherits_unmodified_weights(model):
    kind, geometry, arm = model.split("_", 2)
    spec = dict(arm=arm, geometry=geometry)
    torch.manual_seed(417)
    with shares.installed():
        src = shares.Forecast(TASKS["share_" + kind], 32, **spec).eval()
    with c.installed(), torch.inference_mode():
        dst = c.Frozen(TASKS[c.TASK], 32, **spec, folded=kind == "folded").eval()
        dst.load_state_dict(src.state_dict(), strict=True)
        assert all(not p.requires_grad for p in dst.parameters())
        obs, _ = c.readings(np.random.default_rng(411), "delay", 1)
        x = shares.encode(obs[0], np.zeros((c.SIZE, 6)), 0.4)[0]
        torch.testing.assert_close(src(x), dst(x), rtol=0, atol=0)


def test_bank_and_score_without_training():
    with c.installed():
        t = TASKS[c.TASK]
        m = c.Frozen(t, 32, arm="swiglu", geometry="local", folded=False)
        with pytest.raises(ValueError):
            t.batches(1, 4, 4)
        result = evaluate(m, t, eval_size=2)
        for g in c.GROUP:
            assert result.metrics[g]["ratio_late"] == 0.5
            assert 0 < result.metrics[g]["angle_late"] < 0.5
            assert len(result.metrics[g]) == 34


def test_checkpoint_swaps_and_planned_family():
    from scripts.cohort_contrasts import hypotheses, weights
    from scripts.cohort_weights import original
    from harness.plan import digest

    h = list(hypotheses())
    assert len(h) == len(set(h)) == 5635
    plan, evidence, trials = {}, {}, []
    for s in range(16):
        for m in c.MODELS:
            task, arm = original(m)
            key = f"{task}/{s}/{arm}"
            sha = digest(key)
            plan[f"{c.TASK}/{s}/{m}"] = sha
            evidence[key] = [key, sha]
            trials.append(
                (
                    (task, arm, s),
                    dict(attempt="1", trial=key, status="ok", study_id="run"),
                )
            )
    proof = dict(study="run", count=256, sha256=digest(evidence))
    weights(trials, dict(checkpoints=plan), proof)
    a, b = list(plan)[:2]
    plan[a], plan[b] = plan[b], plan[a]
    with pytest.raises(ValueError, match="Changed cohort weights"):
        weights(trials, dict(checkpoints=plan), proof)
