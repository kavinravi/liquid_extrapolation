import numpy as np

from harness import get_task
from resonance import installed, law
from scripts.rounding_twins import evaluate, challenge


def test_indistinguishable_labels_at_fixed_precision(tmp_path):
    with installed():
        x, y = get_task("kick_nonlinear").batches(5811, 12, 384)["train"]
    record, entries = evaluate(5811, x.numpy(), y.numpy(), tmp_path)
    assert record["certified"] and record["half_gap"] > 1 / 3
    assert entries[-1]["changed"] == 0 and all(e["changed"] for e in entries[:-1])
    d, g, e = law(5811, True)
    b = (d, record["alternate"], e)
    z, t, sim = challenge(b, (d, g, e))
    with np.load(tmp_path / "5811.npz") as src:
        assert np.array_equal(z, src["x"])
        assert np.array_equal(t[::-1], src["exact"])
        assert np.array_equal(sim[::-1], src["simulated"])
    assert record["train_y"] == record["alternate_y"] and g != b[1]
