import json
import pytest
import torch

from extension import composition as comp
from src.pilot import ROOT

ARMS = json.loads((ROOT / "configs/composition.json").read_text())["arms"]
torch.set_num_threads(1)


@pytest.mark.parametrize("task", comp.SIZES)
def test_actions_and_padding(task):
    data = comp.datasets(task, 41, 48, 12)
    x, y = data["id"]
    assert torch.equal(x[:, :1, :-1].argmax(-1).flatten(), y[:, 0])
    for n in comp.LENGTHS:
        for typ in ("act", "end", "space"):
            a, b = data[typ + str(n)]
            assert b.shape == (12, n)
            if typ != "act":
                assert torch.equal(y[:, -1], b[:, -1])
            if typ != "space":
                assert torch.equal(a[:, :24], x)
                assert torch.equal(b[:, :24], y)
            if typ in ("end", "space"):
                assert torch.equal(a[:, :, -2:].sum(1), data["end" + str(n)][0][:, :, -2:].sum(1))
    # On both state spaces rotate then reflect/swap differs from the reverse at vertex 0.
    _, trace = comp.encode(task, torch.tensor([0, 0]), torch.tensor([[1, 2], [2, 1]]))
    assert trace[0, -1] != trace[1, -1]


@pytest.mark.parametrize("arm", ARMS)
def test_classifier(arm):
    m = comp.model(arm, {"task": "dihedral", "width": 16})
    x, y = comp.encode("dihedral", torch.tensor([3, 1]), torch.tensor([[1, 2, 0, 1], [2, 1, 2, 0]]))
    out = m(x)
    assert out.shape == (*y.shape, 4)
    torch.testing.assert_close(out[:, :3], m(x[:, :3]))
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
