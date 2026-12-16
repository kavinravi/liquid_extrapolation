import os

import numpy as np
import pytest
import torch

from contexts import META
from harness import TASKS
from harness.tasks import validate_bank
from regrid import GRIDS, installed, starts, static, windows
from regrid.models import History, uniform
from voltages.response import TIMES, changes


def fixture():
    u = np.r_[0.0, np.repeat(np.arange(30) % 2, 4)]
    v = np.linspace(3, 4.2, 1201)[None, :]
    return v, u, starts(u)


def test_same_questions_shifted_evidence():
    v, u, cuts = fixture()
    assert len(cuts) == 24
    with pytest.raises(ValueError):
        starts(u[:-1])
    with pytest.raises(ValueError):
        windows(v, u, cuts, 3)
    bank = windows(v, u, cuts)
    base, target = bank["uniform"]
    h0 = base[:, 0, :META].reshape(-1, 12, 4)
    for key, (x, y) in bank.items():
        assert torch.equal(y, target) and torch.equal(x[..., META:], base[..., META:])
        h = x[:, 0, :META].reshape(-1, 12, 4)
        torch.testing.assert_close(uniform(h), h0)
        if key == "uniform":
            assert torch.equal(h0, uniform(h0))
        else:
            assert sorted((h[0, :, 3] * 8).tolist()) == [0.5, 0.5] + [1.0] * 9 + [2.0]
            assert torch.equal(h[..., 0], h0[..., 0]) == (
                key in ("early_early", "late_late")
            )
        torch.testing.assert_close(
            changes(h, x[..., META:], h.new_tensor(TIMES)),
            changes(h0, base[..., META:], h.new_tensor(TIMES)),
        )
    # A difference in a withheld reading affects only variants given that reading.
    v[0, 20] += 1
    changed = windows(v, u, cuts)
    for key in bank:
        assert torch.equal(changed[key][0][0], bank[key][0][0]) == key.startswith(
            "early_"
        )
    v[:, 121:] += 1
    again = windows(v, u, cuts)
    for key in bank:
        assert torch.equal(again[key][0][0], changed[key][0][0])
        assert not torch.equal(again[key][1][0], changed[key][1][0])


def test_malformed_slice(tmp_path):
    p = tmp_path / "static1.bin"
    p.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Static PsRP"):
        static(p)


@pytest.mark.parametrize(
    "kind", ("set", "position", "increment", "local", "flat", "wide", "gru")
)
def test_encoders(kind):
    x, _ = windows(*fixture())["late_early"]
    model = History(None, 48, kind=kind)
    p = sum(v.numel() for v in model.parameters())
    assert abs(p / (96000 if kind == "wide" else 48000) - 1) < 0.03
    y = model(x)
    assert y.shape == (24, 4, 1)
    torch.testing.assert_close(model(x[:, :1]), y[:, :1])
    y.sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters())
    if kind == "flat":
        aligned = History(None, 48, kind=kind, align=True)
        aligned.load_state_dict(model.state_dict())
        regular, _ = windows(*fixture())["uniform"]
        assert torch.equal(aligned(regular), model(regular))


@pytest.mark.skipif(
    not all(k in os.environ for k in ("STATIC_PULSE", "PULSE_FILE")),
    reason="private recordings",
)
def test_static_paths():
    with installed():
        task = TASKS["regrid_pulse"]
        bank = task.batches(3, 18102, 4)
        validate_bank(task, bank)
    original = bank["uniform"]

    def design(x):
        h = x[:, 0, :META].reshape(-1, 12, 4)
        return changes(h, x[..., META:], x.new_tensor(TIMES))

    base = design(original[0].double())
    for name in GRIDS:
        x, y = bank[name]
        assert len(x) == 18102 and torch.equal(y, original[1])
        torch.testing.assert_close(design(x.double()), base, atol=1e-12, rtol=0)


def test_interaction_cancels_main_effects_and_checks_multiplicity():
    from scripts.regrid_contrasts import contrasts, outcomes, REFERENCES

    # Loss from removing early is 3 and from inserting late is 5.
    x = np.full((24, 10, 24), 30.0)
    x[:, [1, 2]] += 3
    x[:, [2, 4]] += 5
    m = outcomes(x)
    np.testing.assert_array_equal(m["interaction"], 0)
    y = x.copy()
    y[:, [2, 3]] += 9
    np.testing.assert_array_equal(outcomes(y)["interaction"], 9)
    values = {str(i): x for i in range(18)}
    values.update(moved=y, failed=y, jump=x, refit=y)
    passed = {name: np.ones(24, bool) for name in values}
    passed["failed"][0] = False
    s = np.full((10, 24), 100.0)
    results = contrasts(values, passed, s)
    assert len(results) == 2792
    index = {(r["model"], r["control"], r["metric"]): r for r in results}
    assert index["moved", "moved", "within"]["direction"] == 1
    assert index["0", "moved", "interaction"]["direction"] == 1
    assert index["0", "failed", "interaction"]["direction"] == 0
    assert index[*REFERENCES, "interaction"]["p_holm"] == 1
    s[3, 0] += 1
    with pytest.raises(ValueError):
        contrasts(values, passed, s)
