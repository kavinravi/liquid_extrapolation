import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import curved
import feature
from scripts import harmonic_length as panel


@pytest.mark.parametrize("law", panel.LAWS)
def test_deployment(law):
    with curved.installed(), patch.object(panel.feature_scores, "grid", panel.harmonic_scores.grid):
        cfg = panel.load_config(panel.ROOT / "configs/harmonic_replication.json")
        scores, params = {}, {}
        task = panel.TASKS["feature_" + law]
        seed = 3811
        for m, spec in cfg["models"].items():
            if spec["factory"] != "harmonic:model" or not spec["kwargs"].get("table", True):
                continue
            net = panel.initialize(task, spec, 32, seed, "cpu")
            with torch.no_grad():
                net.base.table.uniform_(-0.18, 0.18)
                if m.startswith("free_"):
                    net.score.intercept.fill_(0.25)
            key = task.name, seed, m
            r = dict(trial=m, attempt="1")
            params[key] = r | dict(
                weights=json.dumps({k: v.tolist() for k, v in net.state_dict().items()})
            )
            scores[key] = (
                r
                | dict(id=0.1, id_centered=0.15)
                | panel.feature_scores.moments(law, net.double(), 64)
            )
        scores[task.name, seed, "free_stein"]["id"] = 0.04
        scores[task.name, seed, "large_raw"]["id_centered"] = 0.03
        nets, val, offsets, choices = panel.panel(law, seed, cfg, scores, params)
        assert choices == dict(
            all="free_stein",
            constrained="stein_table_feedback",
            correct_selected="correct_free_stein",
            correct_then_select="correct_large_raw",
        )
        val["cosine"]["id"] = float("nan")
        with pytest.raises(ValueError):
            panel.select(val)
        n, b = 23, 4
        data = panel.sample(law, seed, n, b)
        labels = panel.deploy(law, data, nets, offsets)
        assert len(set(labels)) == 16 and offsets["free_stein"] == 0.25
        panel.check(data, labels, nets)
        x = np.concatenate(
            (np.eye(4)[data["ids"]], data["x"], np.full((n, b, 1), 1 / n)), axis=-1
        ).transpose(1, 0, 2)
        ref = feature.posterior(law, x)[:, -1]
        np.testing.assert_allclose(data["out"][:, 0], ref, atol=1e-12)
        with torch.no_grad():
            for m in panel.FREE:
                net = nets[m]
                if hasattr(net.score, "intercept"):
                    net.score.intercept.zero_()
                else:
                    net.score.net.out.bias.sub_(offsets[m])
                y = net(torch.from_numpy(x))[:, -1, 0].numpy()
                np.testing.assert_allclose(
                    y, data["out"][:, labels.index("correct_" + m)], atol=1e-12
                )
        damaged = params[task.name, seed, "large_raw"]
        damaged["attempt"] = "2"
        with pytest.raises(ValueError, match="Bad trial"):
            panel.panel(law, seed, cfg, scores, params)
