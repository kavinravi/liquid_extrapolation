import json
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import torch

from harness import TASKS
from harness.plan import load_config
from harness.runner import initialize
from research.evaluate import install
from scripts.vote_check import cap, counterexample, majority_bounds, waiting, transitions, S
from scripts.vote_replay import CONFIG
from scripts.vote_search import Controller, candidate, repeat
from supplement.transfer import encode

ARMS = list(json.loads(CONFIG.read_text())["models"])
ARMS.remove("point_gru")


@pytest.mark.parametrize("arm", ARMS)
def test_search_matches_torch_and_real_enclosure(arm):
    with patch.dict(TASKS):
        install()
        cfg = load_config(CONFIG)
        task = TASKS[cfg["tasks"][0]]
        spec = cfg["models"][arm]
        model = initialize(task, spec, 32, 313, "cpu").double()
    c = Controller(spec, model.transitions.tolist(), model.decoder.tolist(), task.world)
    rng = np.random.default_rng(131)
    start = torch.arange(c.n)
    actions = torch.tensor(rng.integers(0, 3, (c.n, 11)))
    x, _ = encode(torch.from_numpy(c.rules), start, actions)
    with torch.inference_mode():
        out = model(x.double()).numpy()
    if c.mix:
        out = np.exp(out)
    state = np.eye(c.n)
    observations = [state]
    for a in actions.numpy().T:
        state, read = c.update((state[:, None, :] @ c.tables[a])[:, 0])
        observations.append(read)
    scores = np.stack(observations, axis=1) @ c.score
    np.testing.assert_allclose(scores, out[:, :, 1] - out[:, :, 0], atol=1e-13, rtol=0)
    word = candidate(c)
    assert word and counterexample(c, word) > 0
    for label in (0, 2, 6):
        seq = [label, *actions[label].tolist()]
        state = label
        for a in seq[1:]:
            state = c.rules[a, state]
        gap = scores[label, -1] * (1 - 2 * c.colors[state])
        assert abs(float(counterexample(c, seq)) - gap) < 1e-13
    if c.rows:
        for i in range(3):
            m = transitions(c.w[i], c.rows)
            np.testing.assert_allclose(
                [[a / S for a, _ in r] for r in m], c.tables[i], atol=1e-14, rtol=0
            )
            assert all(0 <= a <= b <= S for r in m for a, b in r)
    if c.power == 1 and not c.votes:
        marker, length = repeat(c)
        assert waiting(c, marker, length) > 0
        assert abs(float(waiting(c, marker, 16) - counterexample(c, [marker] + [0] * 16))) < 1e-13
        with pytest.raises(AssertionError):
            waiting(c, marker, 15)


def test_vote_box_with_ratios_on_both_sides_of_pivot():
    m = 1000
    lo, hi = [m, 400, 1200, 0], [m, 1100, 2000, 120]
    left, right = majority_bounds(lo, hi, m, 2)
    assert left[0] == right[0] == m
    rng = np.random.default_rng(2202)
    points = rng.integers(lo, np.array(hi) + 1, (100, 4))
    for row in [lo, hi, *points.tolist()]:
        p = [Fraction(x, sum(row)) for x in row]
        for _ in range(2):
            noise = 1 - sum(x * x for x in p)
            p = [x * (noise + x) for x in p]
        assert sum(p) == 1
        assert all(a <= m * x / p[0] <= b for x, a, b in zip(p, left, right, strict=True))


def test_strict_cap_and_failed_proof():
    spec = {"factory": "mixture:Mixture", "kwargs": {"rounds": 2, "early": True}}
    c = Controller(spec, np.zeros((3, 8, 8)).tolist(), np.zeros((8, 2)).tolist(), "echo8")
    assert cap(c) is None
    c.w = np.eye(8)[c.rules].tolist()
    c.decoder = np.eye(2)[c.colors].tolist()
    assert cap(c)[0] > 0
    c.decoder[2] = [0.0, 0.0]
    assert cap(c) is None


def test_reject_modified_bounds_and_wrong_successor():
    from copy import deepcopy

    from scripts.vote_complete import validate
    from scripts.vote_search import boxes

    spec = {"factory": "mixture:Mixture", "kwargs": {"rounds": 2, "early": True}}
    c = Controller(spec, np.zeros((3, 12, 12)).tolist(), np.zeros((12, 2)).tolist(), "echo12")
    c.w = np.eye(12)[c.rules].tolist()
    c.decoder = np.eye(2)[c.colors].tolist()
    proof = boxes(c, refine=True)
    result = validate(c, {"boxes": proof})
    assert result["all_words"] and result["nodes"] == 12
    assert validate(c, {"cap": True})["all_words"]
    for change in ("edge", "bounds", "pivot", "marker", "word", "class"):
        p = deepcopy(proof)
        if change == "edge":
            p["edges"][2][7] = 5
        elif change == "bounds":
            p["hi"][7][4] = 0
        elif change == "pivot":
            p["hi"][2][2] += 1
        elif change == "marker":
            p["lo"][2][0] = 1
        elif change == "class":
            c.decoder[0] = list(reversed(c.decoder[0]))
        with pytest.raises(AssertionError):
            validate(c, {"boxes": p} if change != "word" else {"word": [2, 1, 2]})


def test_cover_including_shared_endpoints():
    from scripts.vote_check import PARTS, subdivisions

    l0, h0 = [13, 1, 0], [13, 7, 11]
    cells = list(subdivisions(l0, h0, [1, 2]))
    assert len(cells) == PARTS**2
    for x in range(PARTS, 7 * PARTS + 1):
        for y in range(11 * PARTS + 1):
            assert any(
                a[0] == b[0] == 13 * PARTS and a[1] <= x <= b[1] and a[2] <= y <= b[2]
                for a, b in cells
            )
