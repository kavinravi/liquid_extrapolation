import numpy as np
import pytest
import torch
import transients
from harness import TASKS
from harness.evaluation import check_model, check_training
from responses import Direct, installed, summary


def test_response_inputs_and_targets(monkeypatch):
    rng = np.random.default_rng(7)
    y = rng.random((16, 97, 16), dtype=np.float32)
    u = rng.random((16, 2, 2))
    time = np.broadcast_to(np.arange(97) * 0.5, (16, 97))
    monkeypatch.setattr(transients, "records", lambda mix: ((8, 4, 4), (y, u, time)))
    with installed():
        task = TASKS["response_co"]
        bank = task.batches(55, 4, 4)
        x, delta = bank["longer"]
        torch.testing.assert_close(x[..., :16], x[:, :1, :16].expand_as(delta))
        torch.testing.assert_close(
            delta + x[..., :16], torch.from_numpy(y[-4:, 12::12])
        )
        result = summary(dict(longer=np.zeros_like(delta)), dict(longer=delta.numpy()))
        assert result["longer"]["event"] == pytest.approx(
            delta[:, 2:].square().mean().sqrt().item()
        )
        y[:, 1:] += 52
        changed = task.batches(55, 4, 4)
        for k, (orig, _) in bank.items():
            torch.testing.assert_close(changed[k][0], orig)


def test_model_causal_fields():
    with installed():
        task = TASKS["response_methane"]
        x = torch.rand(5, 8, 19)
        x[:, :, -1] = 0.75
        for features in ("plain", "elapsed", "known"):
            model = Direct(task, 8, spec="liquid", features=features)
            check_training(model, task, x)
            check_model(model, task, x)
            seen = []
            hook = model.net.register_forward_pre_hook(
                lambda mod, args: seen.append(args[0])
            )
            model(x)
            hook.remove()
            a = seen[0]
            torch.testing.assert_close(a[..., :18], x[..., :18])
            torch.testing.assert_close(a[..., -1], x[..., -1])
            if features == "plain":
                assert not a[..., 20].any()
            else:
                torch.testing.assert_close(a[..., 20], x[..., -1].cumsum(1) / 6)
            if features == "known":
                torch.testing.assert_close(
                    a[..., 18:20], x[:, :1, 16:18].expand(-1, 8, -1)
                )
            else:
                assert not a[..., 18:20].any()
        with pytest.raises(ValueError):
            Direct(task, 8, spec="liquid", features="future")
