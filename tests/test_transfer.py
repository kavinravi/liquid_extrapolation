import json

import numpy as np
import pytest
import torch

from src.pilot import ROOT
from study.run import groups, token_loss
from supplement.transfer import MOTIFS, SPACES, actions, datasets, model, summarize


@pytest.mark.parametrize("group", SPACES)
def test_group_actions(group):
    tab = actions(group)
    ids = torch.arange(tab.shape[1])
    assert torch.equal(tab[0], ids)
    assert (tab.sort(1).values == ids[None]).all()
    assert torch.equal(tab[2, tab[2]], ids)
    assert not torch.equal(tab[1, tab[2]], tab[2, tab[1]])
    order = {"square8": 4, "even12": 3, "vertex8": 8}[group]
    current = ids
    for _ in range(order):
        current = tab[1, current]
    assert torch.equal(current, ids)
    reached = {0}
    for _ in ids:
        reached.update(tab[:, sorted(reached)].flatten().tolist())
    assert len(reached) == len(ids)
    if group != "vertex8":
        # The regular action maps distinct group elements to distinct transformations.
        perms = {tuple(ids.tolist())}
        while True:
            closure = {tuple(a[list(p)].tolist()) for a in tab for p in perms}
            if closure == perms:
                break
            perms = closure
        assert len(perms) == len(ids)


@pytest.mark.parametrize("group", SPACES)
def test_delayed_condition_uses_one_late_label(group):
    a, b = [datasets(h + "_" + group, 197, 640, 24) for h in ("dense", "single")]
    x, y = a["train"]
    effects = b["train"][1]
    keep = effects != -100
    assert (
        (keep.sum(1) == 1).all() and not keep[:, :11].any() and torch.equal(y[keep], effects[keep])
    )
    assert torch.equal(x, b["train"][0])
    logits = torch.randn((*y.shape, actions(group).shape[1]), requires_grad=True)
    loss = token_loss(logits, effects)
    assert (loss[~keep] == 0).all()
    loss.mean().backward()
    assert (logits.grad[~keep] == 0).all()
    for k in a.keys() - {"train"}:
        assert all(torch.equal(u, v) for u, v in zip(a[k], b[k], strict=True))
    assert torch.equal(a["act192"][0][:, :24], a["id"][0])
    assert torch.equal(a["space192"][1][:, -1], a["id"][1][:, -1])
    assert torch.equal(a["end192"][1][:, -1], a["id"][1][:, -1])
    n = actions(group).shape[1]
    assert a["periodic"][1].shape == (n * len(MOTIFS), 193)
    targets = {key: p[1].numpy() for key, p in a.items() if key != "train"}
    metrics = summarize({k: np.eye(n)[v] for k, v in targets.items()}, targets)
    assert all(v["exact"] == 1 for v in metrics.values()) and metrics["act192"]["at96"] == 1


def test_full_grid_and_causality():
    plan = json.loads((ROOT / "configs/transfer.json").read_text())
    assert sum(len(arms) for _, _, _, arms in groups(plan)) == 936
    assert len(set(MOTIFS)) == 12
    x, y = datasets("single_even12", 77, 16, 4)["train"]
    for arm in plan["arms"]:
        net = model(arm, dict(task="single_even12", width=32)).eval()
        pred = net(x)
        torch.testing.assert_close(pred[:, :12], net(x[:, :12]), atol=5e-6, rtol=5e-6)
        token_loss(pred, y).mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_dense_lookup_generalizes_without_using_generator_table():
    from scripts.transfer_results import counts, lookup

    bank = datasets("dense_even12", 163, 384, 24)
    freq = counts(bank.pop("train"))
    for x, y in bank.values():
        assert torch.equal(lookup(freq, x), y)
    with pytest.raises(ValueError, match="Consecutive"):
        counts(datasets("single_even12", 163, 384, 24)["train"])


def test_perfect_binary_contrast_family_and_id_guard():
    from scripts.transfer_results import PAIRS, comparisons

    table = {
        (str(t), a): {s: dict(perfect=a == "point_cfc", id_ok=t > 0) for s in range(12)}
        for t in range(6)
        for a in {a for pair in PAIRS for a in pair}
    }
    rows = comparisons(table)
    assert len(rows) == 24 and sum(r["pass"] for r in rows) == 10
    assert all(r["net"] == 12 and r["wins"] == 12 and r["losses"] == 0 for r in rows if r["pass"])
