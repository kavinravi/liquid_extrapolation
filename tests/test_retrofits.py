"""Test the graft inside the two original blocks, including all paths to the teacher."""

from itertools import product
import json

import numpy as np
import pytest
import torch

from basisfit import Basis
from contexts import KINDS, META
from folding import Folded
from harness import TASKS, evaluation, runner
from harness.plan import digest
from harness.tasks import validate_bank
from retrofits import CELLS, Graft, clock, installed, load_teacher, unlabeled
from scripts.retro_verify import frozen
from study.run import file_hash


@pytest.mark.parametrize("kind", KINDS)
def test_extended_targets_and_unchanged_steps(kind):
    with installed():
        t = TASKS["blend_" + kind]
        bank = t.batches(812, 8, 8, case_seed=149501)
        validate_bank(t, bank)
        x0, y0 = bank["train"]
        assert not torch.count_nonzero(x0[..., :META]) and not torch.count_nonzero(y0)
        assert torch.all((x0[..., -1] >= 0.35) & (x0[..., -1] <= 0.48))
        for g, k in (("longer", 2), ("four", 4), ("eight", 8)):
            name = "equal" if k == 2 else "repeat_" + g
            x, y = bank[g]
            u, v = bank[name]
            torch.testing.assert_close(x[:, 0, :META], u[:, 0, :META])
            assert not torch.count_nonzero(u[:, 1:, :META])
            assert (clock(x[..., -1], "end") == k).all()
            assert (clock(u[..., -1], "end") == 1).all()
            np.testing.assert_allclose(y.numpy(), v[:, k - 1 :: k].numpy(), atol=2e-6)
            torch.testing.assert_close(x[..., META:-1], u[:, ::k, META:-1])
            torch.testing.assert_close(x[..., -1], u[:, ::k, -1] * k)
        model = Graft(t, 16, mode="end")
        old = Folded(t, 16, method="end")
        old.load_state_dict(model.state_dict(), strict=True)
        result = evaluation.evaluate(model, t, bank=bank)
        for g in ("longer", "id", "uneven", "rates"):
            with torch.no_grad():
                before = old(bank[g][0])
                torch.testing.assert_close(
                    before,
                    torch.from_numpy(result.predictions[g]),
                    atol=1e-6,
                    rtol=1e-5,
                )


@pytest.mark.parametrize("kind,mode", product(CELLS, ("raw", "end")))
def test_updates_only_in_branch(kind, mode):
    torch.manual_seed(312)
    with installed():
        t = TASKS["blend_lag"]
        x, _ = unlabeled(601, 8)
        m = Graft(t, 16, mode=mode, kind=kind, parent="blend_a")
        plain = Basis(t, 16, spec="swiglu")
        state = {
            k: v.detach().clone()
            for k, v in m.state_dict().items()
            if not k.startswith("branches.")
        }
        plain.load_state_dict(state, strict=True)
        for k, p in m.named_parameters():
            assert p.requires_grad == k.startswith("branches.")
        probe = evaluation.check_training(m, t, x)
        assert max(probe.values()) < 1e-6
        cmd = x[..., META:]
        doubled = cmd.repeat_interleave(2, dim=1)
        doubled[..., -1] /= 2
        expected = (m.query(cmd) - plain.features(doubled)[:, 1::2]).square().mean(-1)
        torch.testing.assert_close(m(x).squeeze(-1) ** 2, expected)
        opt = torch.optim.AdamW(m.parameters(), lr=0.005)
        for _ in range(3):
            opt.zero_grad()
            loss = m(x).square().mean()
            loss.backward()
            assert all((p.grad is not None) == p.requires_grad for p in m.parameters())
            opt.step()
        assert frozen(state, m.state_dict()) == sum(
            p.numel() for p in m.parameters() if p.requires_grad
        )
        m.eval()
        bank = t.batches(812, 8)
        for g in ("id", "equal", "repeat_eight"):
            q = bank[g][0]
            torch.testing.assert_close(m(q), plain(q), rtol=1e-5, atol=5e-6)
        require_changed = bank["longer"][0]
        assert not torch.allclose(m(require_changed), plain(require_changed))
        evaluation.check_model(m, t, require_changed)
        with torch.no_grad():
            m.encoder.embed.bias[0] += 0.5
        with pytest.raises(ValueError, match="Teacher changed"):
            frozen(state, m.state_dict())


def test_valve_reference_on_the_full_pilot_panel():
    import plants

    original = plants.NODES
    with installed():
        bank = TASKS["blend_valve"].batches(84168, 256, case_seed=149501)
    assert plants.NODES is original
    for name, k in (("four", 4), ("eight", 8)):
        torch.testing.assert_close(
            bank[name][1], bank["repeat_" + name][1][:, k - 1 :: k], atol=2e-6, rtol=0
        )


def test_load_teacher_and_reject_mislabelled_trial(tmp_path, monkeypatch):
    d = tmp_path / "stage"
    d.mkdir()
    monkeypatch.chdir(d)
    torch.manual_seed(42)
    with installed():
        t = TASKS["blend_lag"]
        base = Basis(t, 16, spec="swiglu")
        key = f"{t.name}/7821/ridge_swiglu"
        path = tmp_path / "sweeps" / "blend_a" / "trials" / key / "attempt-001"
        path.mkdir(parents=True)
        torch.save(base.state_dict(), path / "weights.pt")
        r = dict(
            study="test",
            key=key,
            attempt=1,
            updates=2048,
            data={},
            status="ok",
            trial=digest(["test", key, {}]),
            files={"weights.pt": file_hash(path / "weights.pt")},
        )
        (path / "record.json").write_text(json.dumps(r | dict(sha256=digest(r))))
        spec = dict(
            factory="retrofits:Graft",
            kwargs=dict(mode="end", parent="blend_a", kind="liquid", placement="last"),
        )
        model = runner.initialize(t, spec, 16, 7821, "cpu")
        assert list(model.branches) == ["last"]
        assert all(
            torch.equal(p, model.state_dict()[k]) for k, p in base.state_dict().items()
        )
        with pytest.raises(ValueError, match="Invalid original trial"):
            load_teacher(model, path, key + "0")
        torch.save(model.state_dict(), path / "weights.pt")
        with pytest.raises(ValueError, match="Invalid original trial"):
            load_teacher(model, path, key)
