import json
from pathlib import Path

import pytest

from scripts.peak_summary import qualify

MODELS = json.loads(Path("configs/peak_pilot.json").read_text())["models"]


def row(split, e, passed=1):
    return {"passed": passed} | {
        split + "_" + k: v
        for k, v in dict(
            clean=e, robust=e, rising=e * 0.75, falling=e, mean_absolute=e * 0.9
        ).items()
    }


@pytest.mark.parametrize(
    "model", ["cell1_adaptive", "cell4_liquid", "cell8_free", "direct8_viscous"]
)
def test_primary(model):
    for e, passed, hit in ((0.0555, 1, 1), (0.05555, 1, 0), (0.0555, 0, 0)):
        r = row("eight", e, passed)
        qualify(r, MODELS[model], "eight")
        assert r["eight_cross"] == hit
    for split in ("four", "eight"):
        for k in ("clean", "falling", "mean_absolute"):
            with pytest.raises(ValueError, match="perturbed"):
                qualify(
                    row(split, 0.02) | {split + "_" + k: 0.08}, MODELS[model], split
                )


def test_eligibility():
    for model in MODELS:
        for split, d in (("four", 4), ("eight", 8)):
            r = row(split, 0.099)
            branch = (
                model.startswith(("cell", "direct"))
                and int(model.split("_")[0][-1]) <= d
            )
            if (
                branch
                and split == "four"
                and model.endswith(("_affine", "_input", "_threshold"))
            ):
                with pytest.raises(ValueError, match="breached"):
                    qualify(r, MODELS[model], split)
            else:
                qualify(r, MODELS[model], split)
                assert r[split + "_eligible"] == branch
                assert r[split + "_cross"] == (branch and split == "four")
