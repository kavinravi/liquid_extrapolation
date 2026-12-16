import numpy as np
import pytest

import torus
from scripts.torus_scores import measurements, reference


@pytest.mark.parametrize("family", torus.FAMILIES)
def test_reference(family):
    x = np.random.default_rng(45991).random((16, 3))
    law = torus.system(45991, family, "oblique")
    t = x[:, 2] * 3
    np.testing.assert_allclose(
        torus.target(x[:, :2], t, law), reference(x[:, :2], t, law), rtol=0, atol=2e-8
    )


def test_training_only_drift_and_label_detection():
    law = torus.system(45991, "shear", "unit")
    bank = torus.Task("torus_shear_unit", "paths", 5, 4, "short", "rmse").batches(45991, 8, 8)
    v = measurements(bank, law, 45991)
    h = bank["train"][0][..., -1].numpy().ravel()
    y = bank["train"][1][..., :2].numpy().reshape(-1, 2) / 10
    np.testing.assert_allclose(
        [v["dx"], v["dy"]], np.linalg.lstsq(h[:, None], y, rcond=None)[0][0], atol=1e-9
    )
    bank["long"][1][0, 1, 0] += 1
    with pytest.raises(ValueError, match="Displacement"):
        measurements(bank, law, 45991)
