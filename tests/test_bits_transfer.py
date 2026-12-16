from hashlib import sha256
import json
import os

import numpy as np
import pytest
import torch

from scripts import bits_contrasts as c, bits_data as d, bits_transfer as b
from voltages.response import changes, TIMES


def test_policy_equals_explicit_ridge_and_does_not_consult_readings():
    rng = np.random.default_rng(530)
    x = rng.normal(size=(2, 16, 3))
    rules, scores, coeff = b.policy(x)
    past = x[:, b.HISTORY[1]] - x[:, b.HISTORY[0]]
    v = b.intervals(x[:, 11:])
    for g in range(2):
        for j, row in enumerate(past[g]):
            inv = np.linalg.inv(np.outer(row, row) + 0.003 * np.eye(3))
            np.testing.assert_allclose(v[g] @ inv @ row, coeff[g, :, j], atol=1e-11)
            variance = v[g] @ (np.eye(3) - 0.003 * inv) @ v[g].T
            np.testing.assert_allclose(np.diag(variance), scores[g, :, j], atol=1e-10)
    assert np.all(rules[0, ..., 0] == np.argmax(scores, -1))
    assert np.all(rules[1, ..., 0] == rules[1, :, :1, 0])
    assert not np.any(b.policy(np.zeros_like(x))[0])


def test_oracle_all_one_pair_requests_brute_force():
    rng = np.random.default_rng(7202)
    x = rng.integers(-1, 2, (28, 5))
    y = rng.integers(-4, 5, (28, 4))
    z = c.limit_matrix(np.zeros(len(y)), np.zeros(len(y)), x, y)
    for i, v in enumerate((np.sign(y), y)):
        candidates = []
        for measurement in x.T:
            score = np.ones_like(v) if i == 0 else np.abs(v)
            errors = [
                (score - v * measurement[:, None] * polarity) / 2
                for polarity in (-1, 1)
            ]
            candidates.append(np.minimum(*[u.mean(0) for u in errors]))
        assert z[0, i + 2] == pytest.approx(np.array(candidates).sum(1).min())
        assert z[0, i + 4] == pytest.approx(np.array(candidates).min(0).sum())
        assert z[0, i + 2] >= z[0, i] - 1e-10


@pytest.mark.parametrize("grid,n", [("water", 11), ("rapid", 24)])
def test_end_to_end_synthetic_only(grid, n, monkeypatch, tmp_path):
    monkeypatch.setattr(c, "LOCAL", tmp_path)
    rng = np.random.default_rng(530)
    t = 3 if grid == "water" else 4
    j = int(t * (t + 1) / 2)
    unit = np.arange(n).repeat(8)
    raw = (
        unit if grid == "water" else np.zeros(len(unit), int),
        unit,
        rng.choice([-1, 0, 1], (len(unit), 66)),
        rng.normal(size=(len(unit), j)),
    )
    controls = {
        (0, k): (1, b.policy(rng.normal(size=(n, 12 + t, 5)))[0]) for k in b.FIXED
    }
    rows = c.evaluate(grid, raw, controls, True)
    assert rows == c.evaluate(grid, raw, controls, False)
    assert len(rows) == n * len(b.FIXED)
    for row in rows:
        assert row["error"] + 1e-10 >= row["adaptive"]
        assert row["passive"] + 1e-10 >= row["bit"]
    assert len(list(c.folds(grid, n))) == (12 if grid == "water" else 29)


def test_physical_basis_compatible_with_pulse_features():
    u = np.random.default_rng(813).normal(size=(7, 16, 3))
    u[..., 2] = 0.25
    past = np.zeros((7, 12, 4))
    past[..., 0] = u[:, :12, 0]
    past[..., -1] = u[:, :12, 2]
    expected = changes(
        torch.from_numpy(past),
        torch.from_numpy(u[:, 12:]),
        torch.tensor(TIMES, dtype=torch.float64),
    )
    v = b.basis("response", u)
    np.testing.assert_allclose(v[:, 12:] - v[:, 11:12], expected.numpy(), atol=1e-12)


def test_family():
    models = c.frozen.methods(
        json.loads((c.OUT.parent.parent / "configs/commission_a.json").read_text())[
            "models"
        ]
    )
    keys = list(c.cases(models))
    assert len(set(keys)) == len(keys) == 2688
    assert len(keys) * len(b.GRIDS) == 10752


@pytest.mark.skipif(
    not os.environ.get("PULSE_FILE") or not (d.INPUT / "U.csv").exists(),
    reason="Private command sequences absent",
)
def test_only_public_commands():
    assert sha256(d.export()).hexdigest() == c.COMMANDS
    for g, x in d.schedule().items():
        assert not x[..., 1].any() and np.all(x[..., 2] > 0)
        assert x.shape[1] == (15 if g == "water" else 16)
        for model in b.FIXED:
            result = b.policy(b.basis(model, x))
            assert np.isfinite(result[1]).all()
