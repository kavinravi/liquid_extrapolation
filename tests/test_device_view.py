import csv
from itertools import combinations

import pytest

from scripts import device_view as d


def test_oriented_counts_and_intervals():
    row = dict(
        n=32,
        wins=1,
        ties=2,
        qualified=32,
        direction=-1,
        low=-0.05,
        high=-0.01,
        p_holm=0.03,
    )
    assert d.pack(row, False) == [-1, 1, 2, 32, 0.03, -0.05, -0.01]
    assert d.pack(row, True) == [1, 29, 2, 32, 0.03, 0.01, 0.05]
    with pytest.raises(ValueError):
        d.pack(row | dict(wins=31), False)


def test_pair_completeness_and_reference(monkeypatch, tmp_path):
    names = ["first", "second"]
    means = [
        ("", dict(model=m, hold=v)) for m, v in zip([*names, "persist"], [0.4, 0.5, 1])
    ]
    tests = [
        (
            "",
            dict(
                model="second",
                control="first",
                metric="hold",
                reference=0.4,
                target=0.5,
                n=32,
                wins=1,
                ties=1,
                qualified=32,
                direction=-1,
                low=-0.2,
                high=-0.02,
                p_holm=0.01,
            ),
        )
    ]
    for _, row in means[:-1]:
        tests.append(
            (
                "",
                tests[0][1]
                | dict(
                    model=row["model"],
                    control="persist",
                    target=row["hold"],
                    reference=1,
                    wins=31,
                    low=0.2,
                    high=0.8,
                    direction=1,
                ),
            )
        )
    monkeypatch.setattr(d, "OUT", tmp_path)
    fields = list(tests[0][1])

    def render():
        for filename, keys, rows in (
            ("tank_means.csv", ["model", "hold"], means),
            ("tank_contrasts.csv", fields, tests),
        ):
            with (tmp_path / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                writer.writerows(r for _, r in rows)
        return d.section(
            "tank",
            ("",),
            ("hold",),
            "persist",
            names,
            dict.fromkeys(combinations(names, 2)),
        )

    (row,) = render()
    assert row["base"] == 1
    assert row["means"] == [[0.4, 0.5]]
    assert row["checks"][0][0][:3] == [1, 30, 1]
    assert row["references"][0][:3] == [1, 31, 1]
    ref = tests.pop()
    with pytest.raises(ValueError):
        render()
    tests.append(ref)
    tests.append(tests[0])
    with pytest.raises(ValueError):
        render()
    tests.clear()
    with pytest.raises(ValueError):
        render()
