import pytest
import torch

from scripts.impact_radius import normalize, p


def test_radius_changes_only_the_norm():
    angles = torch.tensor([-0.5, 2.4, -3.0, 1e-12], dtype=torch.double)
    src = torch.arange(4) // 2
    v = torch.column_stack((angles.cos(), angles.sin()))
    a = p.table(src, v * torch.tensor([2.0, 0.3, 1.0, 4.0])[:, None])
    torch.testing.assert_close(normalize(a), p.table(src, v), atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        normalize(p.table(1 - src, v))
