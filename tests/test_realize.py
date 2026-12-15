import numpy as np
import pytest
import torch

from aliasing import BASE
from harness import get_task
from latent import WORLDS, installed, predict, simulate
from scripts.realize import moments, probes, realize, regression


@pytest.mark.parametrize("name", WORLDS)
def test_scalar_response_reconstruction(name):
    seed = 6203
    with installed():
        bank = get_task(name).batches(seed, 24, 4096)
    expected = regression(*bank["train"])
    for warm in (False, True):
        x = probes(warm)
        u, m, dt = x.double().unbind(-1)
        a, y = simulate(u, m.long(), dt / BASE, seed, WORLDS[name])
        assert torch.equal(a, x)
        impulse = moments(y)
        for p, q in zip(expected, impulse, strict=True):
            np.testing.assert_allclose(p, q, atol=1e-7)
        w, c, s = realize(impulse)
        assert s[1] > 1e-4 and s[2] < 1e-6
        for k, (z, t) in bank.items():
            if k != "train":
                tol = 3e-5 if name == "latent_cascade" else 2e-5
                torch.testing.assert_close(predict(w, z, c), t.double(), atol=tol, rtol=0)


def test_cascade_with_double_precision_pulses():
    from src.tasks import switching_step

    # The second singular value is 158 times smaller. Isolate rounding of the pulse labels.
    x = probes(False).double()
    q = v = x.new_zeros(len(x))
    out = []
    for step in x.unbind(1):
        u, mode, dt = step.unbind(-1)
        q, v = switching_step(q, v, u, mode, dt)
        out.append(q)
    w, c, _ = realize(moments(torch.stack(out, 1).unsqueeze(-1)))
    with installed():
        bank = get_task("latent_cascade").batches(6203, 24)
    for z, t in bank.values():
        torch.testing.assert_close(predict(w, z, c), t.double(), atol=1e-7, rtol=0)


def test_bad_hankel_probes():
    with pytest.raises(ValueError, match="rank"):
        realize([np.zeros((4,) * k) for k in (1, 2, 3)])
    with pytest.raises(ValueError, match="excitation"):
        regression(probes(False), torch.zeros(128, 3, 1))
    with pytest.raises(ValueError):
        moments(torch.zeros(127, 3, 1))


def test_hidden_controls_do_not_see_targets():
    from scripts.latent_scores import timing

    with installed():
        x, y = get_task("latent_high").batches(6343, 8)["double"]
    original = x.clone()

    def oracle(z):
        u, m, dt = z.double().unbind(-1)
        return simulate(u, m.long(), dt / BASE, 6343, 1)[1]

    longer, twice = timing(oracle, x)
    assert torch.equal(x, original)
    np.testing.assert_array_equal(twice[:, 1::2], oracle(x).numpy())
    # The generator uses unrounded controls to create the labels before exporting float32 inputs.
    np.testing.assert_allclose(twice[:, 1::2], y.numpy(), atol=2e-7, rtol=0)
    assert not np.allclose(longer, y.numpy())
    with pytest.raises(ValueError):
        timing(oracle, x * 0)


def test_rank_comparisons_keep_divergence_and_id_failures():
    from scripts.latent_scores import BASELINES, contrasts

    rows = [
        dict(
            kind=kind,
            model=name,
            shift=shift,
            seed=s,
            qualified=name != "liquid",
            joint=None if name == "rank8" and s == 1 else 0.1 if name == "rank2" else 0.5,
        )
        for kind in ("oscillator", "cascade")
        for name in (*BASELINES, "rank2")
        for shift in ("near", "half")
        for s in range(12)
    ]
    tests, pairs = contrasts(rows, range(12))
    assert len(tests) == 12 and len(pairs) == 144
    assert all(t["passes"] == (t["baseline"] not in ("rank8", "liquid")) for t in tests)
    assert all(t["p"] == 1 for t in tests if t["baseline"] == "rank8")
