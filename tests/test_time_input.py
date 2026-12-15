import torch

from aliasing import installed
from harness import get_task
from harness.runner import initialize
from harness.plan import load_config
from src.pilot import ROOT


def test_intervention_changes_only_the_embedding_input():
    with installed():
        cfg = load_config(ROOT / "configs/time_input.json")
        old = load_config(ROOT / "configs/alias_varied.json")
        task = get_task("clock_high")
        x = task.batches(22, 3)["id"][0]
        original = x.clone()
        for name, new in cfg["models"].items():
            base = initialize(task, old["models"][name], 32, 58, "cpu")
            net = initialize(task, new, 32, 58, "cpu")
            for v, w in zip(base.parameters(), net.parameters(), strict=True):
                assert torch.equal(v, w)
            shifted = x.clone()
            shifted[..., -1] = 128 * shifted[..., -1] - 32
            assert set(shifted[..., -1].unique().tolist()) == {-1, 1}
            assert torch.equal(net.embed(x), base.embed(shifted))

            def replace(_, args):
                assert torch.equal(args[0], original)
                return (shifted,)

            base.embed.register_forward_pre_hook(replace)
            assert torch.equal(base(x), net(x)) and torch.equal(x, original)


def test_projection_and_two_steps_use_only_known_inputs():
    import numpy as np
    from scripts.time_input import apply, evaluate, fit_steps, probe, twice

    with installed():
        bank = get_task("clock_high").batches(784, 10, 128)
    x, y = bank["train"]
    w = fit_steps(x, y)

    def model(v):
        return apply(w, v).float()

    maps, labels = probe(model, x)
    bank["train"] = x, torch.full_like(y, torch.nan)
    ref = {"one_step_rmse": 0.2, "rollout_rmse": 0.2}
    d, _, paths = evaluate(bank, ref, maps, labels)
    assert d["id_ok"] and d["residual"] < 1e-6
    a, b = bank["double_high"]
    a[:, 1:, :2] = torch.nan
    np.testing.assert_allclose(paths["double"], b.numpy(), atol=3e-6)
    np.testing.assert_allclose(twice(model, a)[:, 1::2], b.numpy(), atol=3e-6)


def test_projection_decision_requires_successful_qualification():
    from scripts.time_input import compare

    rows = [
        dict(
            model=m,
            seed=s,
            method=method,
            shift=t,
            high_id=score,
            joint=score,
            qualified=m != 1,
            ok_high=True,
            floor=0.4,
        )
        for m in range(5)
        for s in range(12)
        for t in ("near", "half")
        for method, score in (("raw", 0.6), ("scaled", 0.5), ("raw_map", 0.45), ("scaled_map", 0.1))
    ]
    checks = compare(rows, range(5), range(12))
    assert len(checks) == 20
    assert [r["passes"] for r in checks] == (
        [True] * 5 + [False] * 5 + [True, False, True, True, True] * 2
    )


def test_extract_from_predictor_alone():
    from scripts.clock_queries import extract
    from scripts.time_input import apply

    w = torch.eye(4, dtype=torch.double).repeat(2, 2, 1, 1)
    w[:, :, :2, :2] *= 0.71
    w[:, :, 0, 2] = torch.tensor([[0.2, 0.3], [0.3, 0.4]])
    w[:, :, 1, 2] = torch.tensor([[0.5, -0.1], [0.1, -0.7]])

    def teacher(x):
        return apply(w, x).float()

    banks = extract(teacher)
    for method, count in (("self", 768), ("basis", 16), ("symmetric", 24)):
        x, y, fit = banks[method]
        assert y.numel() == 2 * count
        torch.testing.assert_close(fit, w, atol=1e-6, rtol=0)
        assert torch.equal(y, teacher(x))
    x, y, _ = banks["self"]
    assert not x[:, 0, :2].any()
    assert torch.equal(x[:, 1:, :2], y[:, :-1])
