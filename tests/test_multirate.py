import numpy as np
import pytest
import torch

from harness import TASKS
from harness.tasks import validate_bank
from multirate import HISTORY, Fast, Sparse, development, encode, installed, validation_ends


def data(k):
    return [(i, i**2 if i % k == 0 and 0 < i <= 800 else None) for i in range(1000)]


@pytest.mark.parametrize("k", [2, 4])
def test_only_sparse_targets(monkeypatch, k):
    raw = data(k)
    # Unavailable samples are deliberately not numbers.
    u, y, center, scale = development(raw, k)
    ends = validation_ends(len(u), k)
    assert len(set(ends)) == 50 and ends[0] == 600 + k and ends[-1] == 800
    assert len(y) == 800 // k
    assert center == np.mean(np.arange(k, 601, k) ** 2)
    assert scale == np.std(np.arange(k, 601, k) ** 2)
    monkeypatch.setattr(Sparse, "series", lambda _: raw)
    with installed():
        task = TASKS[f"sparse_dryer_{k}"]
        bank = task.batches(313, 50, 200)
        validate_bank(task, bank)
        for name, (inputs, targets) in bank.items():
            indices = (
                (
                    inputs[..., :-1].numpy().reshape(len(inputs), -1) * np.arange(600).std()
                    + np.arange(600).mean()
                )
                .round()
                .astype(int)
            )
            assert np.all(np.diff(indices, axis=1) == 1)
            assert np.all(indices[:, 0] % k == 0)
            aligned = (indices[:, k - 1 :: k] + 1) ** 2
            assert np.allclose(
                targets[..., 0].double().numpy() * scale + center, aligned, atol=0.01
            )
            if name == "id":
                assert np.array_equal(indices[:, -1] + 1, ends)
            else:
                assert indices.min() >= 0 and indices.max() < 600
    raw[800] = (-1e9, -1e9)
    ua, ya, ca, sa = development(raw, k)
    assert np.array_equal(ua[:600], u[:600])
    assert np.array_equal(ya[: 600 // k], y[: 600 // k])
    assert ca == center and sa == scale


@pytest.mark.parametrize("fine", [False, True])
@pytest.mark.parametrize("kind", ["swiglu", "gru", "liquid", "affine"])
def test_shifted_windows_and_gradients(fine, kind):
    k = 4
    with installed():
        task = TASKS["sparse_dryer_4"]
        model = Fast(task, 8, kind=kind, fine=fine)
    u = torch.randn(3, HISTORY)
    x = encode(u, k)
    y = model(x)
    assert y.shape == (3, HISTORY // k, 1)
    z = u.clone()
    z[:, 12:] += 1
    torch.testing.assert_close(y[:, :3], model(encode(z, k))[:, :3])
    torch.testing.assert_close(y, model.net(encode(u, 1))[:, k - 1 :: k] if fine else model.net(x))
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
