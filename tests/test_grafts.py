import pytest
import torch

from harness import build_model


def graft(timed, carry, feedback, placement="last"):
    return dict(
        factory="grafts:model",
        kwargs=dict(timed=timed, carry=carry, feedback=feedback, placement=placement),
    )


@pytest.mark.parametrize("placement", ("first", "last", "both"))
@pytest.mark.parametrize("carry,feedback", [(False, False), (True, False), (True, True)])
def test_weights_first_step_and_gradient(placement, carry, feedback):
    torch.manual_seed(30)
    base = build_model("switching", "swiglu", 16).double()
    net = build_model("switching", graft(True, carry, feedback, placement), 16).double()
    net.load_state_dict(base.state_dict(), strict=True)
    x = torch.randn(3, 1 if carry else 9, 4, dtype=torch.double)
    x[..., -1] = 0.25
    x.requires_grad_()
    y, z = base(x), net(x)
    torch.testing.assert_close(y, z, atol=1e-14, rtol=1e-13)
    left = torch.autograd.grad(y.sum(), [x, *base.parameters()])
    right = torch.autograd.grad(z.sum(), [x, *net.parameters()])
    torch.testing.assert_close(left[0][..., :-1], right[0][..., :-1])
    torch.testing.assert_close(left[1:], right[1:])


def test_untimed_control_and_fixed_context_subdivision():
    x = torch.randn(4, 11, 4, dtype=torch.double)
    x[..., -1].uniform_(0.01, 1)
    base = build_model("switching", "swiglu", 16).double()
    net = build_model("switching", graft(False, False, False), 16).double()
    net.load_state_dict(base.state_dict())
    torch.testing.assert_close(base(x), net(x))
    v = torch.randn(4, 11, 16, dtype=torch.double)
    dt = x[..., -1:]
    for feedback in (False, True):
        cell = build_model("switching", graft(True, True, feedback), 16).double().last.sub
        direct = cell(v, dt)
        split = cell(v.repeat_interleave(2, 1), dt.repeat_interleave(2, 1) / 2)[:, 1::2]
        assert torch.allclose(direct, split) == (not feedback)
        z = cell(v, torch.cat((dt[:, :1], torch.zeros_like(dt[:, 1:])), 1))
        torch.testing.assert_close(z, z[:, :1].expand_as(z))
    with pytest.raises(ValueError):
        build_model("switching", graft(True, False, True), 16)


def test_rate_selection_excludes_failed_and_breaks_ties_on_rate():
    from scripts.graft_tuning import choose

    rows = [
        dict(tier=t, id_rmse=i, qualified=q, ood_rmse=o)
        for t, i, q, o in [("high", 0.01, 3, 0.05), ("mid", 0.02, 4, 0.01), ("low", 0.02, 4, 0.2)]
    ]
    choose(rows)
    assert [r["selected"] for r in rows] == [0, 0, 1]
    for r in rows:
        r["qualified"] = 3
    choose(rows)
    assert sum(r["selected"] for r in rows) == 0
    with pytest.raises(ValueError):
        choose(rows[:-1])


def test_gate_replication_pairing_and_control():
    from scripts import graft_replication as r
    from collections import Counter

    ids = r.seeds()
    assert len(set(ids)) == 24 and min(ids) > 65003 and 65008 not in ids
    assert set(Counter(r.assignment("switching", s, 4) for s in ids).values()) == {6}
    specs = list(r.configs([dict(model="liquid", tier="low", selected=1)]))
    assert len(specs) == 2 and list(specs[0][1]["models"]) == ["liquid"]
    assert len(specs[1][1]["models"]) == 23
    names = ["control", "better", "disqualified"] + [str(i) for i in range(21)]
    data = {
        (m, s): dict(
            model=m,
            seed=s,
            qualified=int(m != "disqualified" or s != ids[0]),
            **{
                k: (0.02 if m in ("better", "disqualified") else 0.04)
                for k in (*r.METRICS, "margin")
            },
        )
        for s in ids
        for m in names
    }
    means, contrasts = r.compare(names, data)
    assert len(means) == 24
    for row in contrasts:
        expected = (
            1
            if row["model"] == "better"
            else -1
            if row["control"] == "better" and row["model"] != "disqualified"
            else 0
        )
        assert row["direction"] == expected
