"""Check zero histories, independent final-token attention and the frozen family."""

from itertools import product
import numpy as np
import pytest
import torch

from harness import build_model
from scripts import rest_contrasts as c, rest_transfer as study


@pytest.mark.parametrize("task", study.TASKS)
def test_physical_state_is_unchanged_for_every_history(task):
    h, x, y = study.examples(task, 913471, 11)
    assert tuple(h) == study.VIEWS
    assert np.all(h["split"].reshape(11, 8, 2).sum(-1) == h["long"])
    _, law, view = task.split("_")
    for history in h.values():
        a = study.sequence(history, x).numpy()
        v, p = study.simulate(law, view, 913471, a[..., 1], None, a[..., 2])
        np.testing.assert_array_equal(v.double().numpy(), a)
        assert not p[:, :-1].count_nonzero()
        np.testing.assert_array_equal(p[:, -1, 0].numpy().reshape(y.shape), y)


@torch.inference_mode()
def test_key_and_value_moves_are_separate_and_leave_query_intact():
    t = study.TASKS[-1]
    h, q, y = study.examples(t, 913472, 3)
    with study.installed():
        net = build_model(t, "swiglu", 48).eval().double()
    # Compute ordinary and long prefix states independently. Only the final query
    # uses a mixed attention rule. No intervention hooks in this calculation.
    a, b = [study.sequence(h[k], q) for k in ("ordinary", "long")]
    n = b.shape[1]
    bias = net.slopes * (torch.arange(n, dtype=b.dtype) - (n - 1))
    empty = net(study.sequence(h["empty"], q))[:, -1, 0].reshape(y.shape)
    out = study.evaluate(net, "swiglu", h, q)
    np.testing.assert_allclose(out["empty"], empty.numpy(), rtol=0, atol=1e-14)

    def project(block, z):
        return (
            block.qkv(block.attn_norm(z))
            .view(len(a), z.size(1), 3, 4, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )

    ix = torch.arange(n)
    dist = ix[None, :] - ix[:, None]
    causal = (net.slopes * dist).masked_fill(dist > 0, -torch.inf)
    for mask in range(16):
        x = net.embed(b[:, -1:])
        for j, layer in enumerate((net.first, net.last)):
            z = [net.embed(v) for v in (b, a)]
            if j:
                z = [
                    net.first(v, src[..., -1:], causal)
                    for v, src in zip(z, (b, a), strict=True)
                ]
            f, k, v = project(layer, x)
            k = torch.cat(
                (project(layer, z[(mask >> (2 * j)) & 1])[1][:, :, :-1], k), dim=2
            )
            v = torch.cat(
                (project(layer, z[(mask >> (2 * j + 1)) & 1])[2][:, :, :-1], v), dim=2
            )
            weights = (f @ k.transpose(-1, -2) / k.shape[-1] ** 0.5 + bias).softmax(-1)
            x = x + layer.out((weights @ v).transpose(1, 2).reshape_as(x))
            x = x + layer.sub(layer.sub_norm(x))
        expected = b[:, -1, -1] * net.head(x)[:, 0, 0]
        view = {0: "long", 15: "ordinary"}.get(mask, f"cache{mask}")
        np.testing.assert_allclose(
            out[view].ravel(), expected.numpy(), atol=1e-12, rtol=0
        )
    assert not net.first.qkv._forward_hooks and not net.last.qkv._forward_hooks


def test_ties_and_family():
    y = np.array([[[-2, 3], [-2, 3]], [[-3, 4], [-3, 4]]])
    p = y.copy()
    p[0, 1] = 0
    r = study.score(y, p, y)
    assert r["inverted"][0] == r["ties"][0] == r["changed"][0] == 0.5
    assert r["shift"][1] == 0
    assert len(set(c.panel())) == 2856
    assert len(set(c.attention_pairs())) == 37
    d = {
        ("t", "m", s, v): dict(
            passed=1, short_gap_rmse=0.01 if v == "ordinary" else 0.015
        )
        for s, v in product(c.SEEDS, study.VIEWS)
    }
    r = c.contrast(
        d,
        "history",
        "t",
        "m",
        "ordinary",
        "short_gap_rmse",
        "t",
        "m",
        "long",
        "short_gap_rmse",
    )
    c.holm([r])
    assert c.direction(r) == 1
    assert not c.direction(r | dict(qualified=31))
