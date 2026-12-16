from itertools import product

import pytest

from scripts.planar_contrasts import MODELS, PANELS, SEEDS, compute


def test_interactions_use_both_drifts_and_same_family_as_switch():
    def trial(panel, model, seed):
        oblique = panel.endswith("oblique")
        error = 0.5
        if model == "context_liquid":
            error = 0.2 if oblique else 0.4
        elif model == "context_gru":
            error = 0.45 if oblique else 0.3
        elif model == "context_shear":
            error = 0.492 if oblique else 0.5
        return dict(
            switch=error,
            id=0.1,
            zero_id=1.0,
            zero_switch=1.0,
            id_ok=True,
            first=(panel, model, seed) != ("cells_unit", "field", SEEDS[-1]),
        )

    grid = {k: trial(*k) for k in product(PANELS, MODELS, SEEDS)}
    tests, pairs, interactions, draws = compute(grid)
    assert (len(tests), len(pairs), len(interactions), len(draws)) == (352, 11264, 20, 640)
    expected = 724 * 2**-31
    assert min(t["p_holm"] for t in tests) == pytest.approx(expected)
    assert min(t["margin_p_holm"] for t in tests) == pytest.approx(expected)
    rows = {(t["family"], t["model"]): t for t in interactions}
    t = rows["all", "context_liquid"]
    assert t["benefit"] == pytest.approx(0.2)
    assert t["direction"] == 1 and t["p_holm"] == pytest.approx(expected)
    assert rows["all", "context_gru"]["direction"] == -1
    assert rows["all", "context_shear"]["direction"] == 0
    t = rows["cells", "context_liquid"]
    assert t["qualified"] == 31 and t["direction"] == 0 and t["p_holm"] == 1
    grid.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        compute(grid)
