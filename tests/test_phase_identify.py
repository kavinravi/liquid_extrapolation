import numpy as np
import pytest
from phase import LAWS, episodes, simulate
from scripts.phase_identify import predict, select, fit


@pytest.mark.parametrize("law", LAWS)
def test_identifies_from_training_only(law):
    gen = np.random.default_rng(7371)
    x = episodes(gen, 512)
    y = simulate(x, law).astype(np.float32)
    params, risks, selected, _ = select(x, y)
    assert len(risks) == len(params) == 8 and risks[selected] < 1e-13
    test = episodes(gen, 39)
    test[:, -1, 1] = gen.uniform(15, 130, len(test))
    model = predict(test, *params[selected])
    np.testing.assert_allclose(model, simulate(test, law), atol=2e-4, rtol=0)
    if law == "spin":
        p = params["affine_energy"][0]
        q = predict(test, p, "scan")
        assert np.mean((q[:, -1] - model[:, -1]) ** 2) > 0.01
        test[:, 5, 0] = 0
        np.testing.assert_allclose(
            predict(test, p, "scan"), predict(test, p, "energy"), atol=1e-10, rtol=0
        )


def test_no_alias_branch_at_endpoint():
    with pytest.raises(ValueError, match="interior"):
        fit(np.ones((20, 2)), np.zeros(20))
