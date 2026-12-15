import numpy as np
import torch
import pytest

from extension.composition import model
from scripts.certcheck import check_graph, numpy_cell
from scripts.certify import make_step, search, successors


def machine(codes, symbols, m):
    pred = np.array(
        [
            x if x < 4 else successors(h[0].item(), 4)[x - 4]
            for x, h in zip(symbols, codes, strict=True)
        ]
    )
    return pred[:, None].astype(np.int8), pred, 1.0, 0.5


def test_reachability_and_counterexample():
    stats, graph = search(machine, 1, 4, 4)
    assert stats["status"] == "closed" and check_graph(graph, 4) == 4 and stats["checked"] == 16
    graph["edges"][0, 0] = 1
    with pytest.raises(AssertionError):
        check_graph(graph, 4)

    def fail(h, x, m):
        code, out, _, _ = machine(h, x, m)
        out[(x == 6) & (h[:, 0] == 1)] = 2
        return code, out, 1.0, 0.5

    bad, _ = search(fail, 1, 4, 4)
    assert bad["status"] == "counterexample" and bad["witness"] == [1, 2]


def test_limit_is_not_closure():
    def fresh(h, x, m):
        code, out, _, _ = machine(h, x, m)
        return code + 4, out, 1.0, 0.5

    # A new encoding of the same expected label is an additional node.
    def grow(h, x, m):
        if x.max() < 4:
            return machine(h, x, m)
        return fresh(h, x, m)

    stats, _ = search(grow, 1, 4, 16, limit=4)
    assert stats["status"] == "limit"


@pytest.mark.parametrize("arm", ["point_cfc", "point_gru"])
@torch.inference_mode()
def test_separate_cell_and_rounding(arm):
    torch.manual_seed(7)
    net = model(arm, {"task": "permutation", "width": 16})
    step = make_step(net, 5)
    array = numpy_cell({k: v.numpy() for k, v in net.state_dict().items()}, arm, 5)
    codes = np.random.default_rng(2).integers(-8, 9, size=(50, 16), dtype=np.int8)
    symbols = np.arange(50) % 8
    actual, pred, margin, boundary = step(codes, symbols, 8)
    ref, logits = array(codes.astype(np.float64) / 8, symbols, 8)
    assert np.array_equal(actual, ref) and np.array_equal(pred, logits.argmax(-1))
    assert margin > 0 and boundary > 0
