"""Counterfactual updates must leave all earlier outputs unchanged."""

from pathlib import Path
import json

import pytest
import torch

from harness import TASKS, build_model
from stiction import installed
from scripts.stick_intervene import (
    EXACT,
    STEPPED,
    intervention,
    refined,
    repeat_end,
    statistics,
    variants,
    opposite,
)

CFG = json.loads(Path("configs/stick_pilot.json").read_text())


def setup(rule):
    task = TASKS["stick_slide"]
    model = build_model(task, CFG["models"]["interval_" + rule], 16)
    return model.eval(), task.batches(372, 5)["far"][0]


@pytest.mark.parametrize("rule", EXACT)
@torch.inference_mode()
def test_intervention(rule):
    with installed():
        torch.manual_seed(6109)
        model, x = setup(rule)
        y = model(x)
        torch.testing.assert_close(opposite(opposite(y)), y)
        for change, where in variants(rule):
            if change == "original":
                continue
            result, states = intervention(model, x, change, where)
            torch.testing.assert_close(result[:, :-1], y[:, :-1], atol=0, rtol=0)
            assert (result[:, -1] - y[:, -1]).abs().max() > 1e-8
            for args in states.values():
                s = statistics(args)
                assert s["lasting"] <= s["incoming"] and 0 <= s["motion"] <= 1
        torch.testing.assert_close(refined(model, x, 5), y, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("rule", STEPPED)
@torch.inference_mode()
def test_division(rule):
    with installed():
        model, x = setup(rule)
        y = model(x)
        for n in (1, 4, 13):
            full = repeat_end(x, n)
            full[:, -n:, -1] /= n
            result = refined(model, x, n)
            torch.testing.assert_close(result[:, :-1], y[:, :-1], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(
                result[:, -1], model(full)[:, -1], atol=3e-6, rtol=3e-5
            )
