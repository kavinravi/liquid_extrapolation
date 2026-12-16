import math

import pytest

from scripts.flux_history import paired
from scripts.magnetic_view import pack, render
from tests.test_flux_history import sample


def test_history_dashboard_in_physical_units():
    scores = sample()
    effects = paired(scores)
    panels = pack(scores, effects)
    page = render(panels)
    assert "{{data}}" not in page and "fetch(" not in page
    assert "</script><img" not in render({"q": "</script><img"})
    for pair in panels.values():
        for p in pair:
            r = p["results"][p["other"]]
            a, b = r["inside"]["fields"]["3C95"]
            assert a > 1 and math.isclose(b / a, 3)
            assert r["difference"]["direction"] == 1
            assert r["policy"]["direction"] == 1
    del scores[-1]
    with pytest.raises(ValueError, match="Incomplete measurements"):
        pack(scores, effects)
