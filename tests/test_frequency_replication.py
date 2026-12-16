from itertools import product

import pytest

from scripts import frequency_pilot as fp
from scripts import frequency_replication as fr


def test_pairing_blindness_and_directions(monkeypatch):
    monkeypatch.setattr(fr, "SEEDS", range(12))
    rows = []
    for s, n, j, d, m in product(fr.SEEDS, fp.LENGTHS, fp.LAWS, fp.DESIGNS, fp.MODELS):
        low = (m == "either" and j in (1, 2) and d == fr.REF) or (
            m == "all" and j == 3 and d != fr.REF
        )
        value = 50 if n >= 256 else 1 if low else 2
        rows.append(
            dict(
                seed=s,
                n=n,
                law=j,
                design=d,
                model=m,
                choice=int(s % 2),
                mse=value,
                response=0,
                sign_mse=2,
            )
        )
    summary, picks, paired = fr.summarize(rows)
    assert len(summary) == 8064 and len(picks) == 224
    assert sum(r["count"] for r in picks) == 12 * 56
    assert len(paired) == 12
    for r in paired:
        assert r["pass"] and r["p_holm"] == 12 * 2**-12
        assert r["candidate"] == 1 and r["baseline"] == 2 and r["gain"] == 0.5
    rows[0]["choice"] = 2
    with pytest.raises(ValueError, match="selection"):
        fr.summarize(rows)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="duplicate"):
        fr.summarize(rows)
