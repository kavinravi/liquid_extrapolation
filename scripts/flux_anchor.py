"""Pin the starting flux density bins using B alone. Evaluate paired changes inside bins."""

import argparse
import csv

import numpy as np

from flux.data import ordinary, read
from harness.storage import require
from scripts.compare import write_csv
from scripts.field_effects import MATERIALS
from scripts.field_summary import GROUPS, weights
from scripts.flux_summary import OUT, PRIVATE
from scripts.sweep_audit import load
from study.run import file_hash

BANDS = ("dense", "fast")
MASK = "e47edaf9e69f7d010018bfc9454cb74c3d344126d070eb431c95e57c6b6288d6"


def partition():
    path = OUT / "flux_groups.csv"
    require(file_hash(path) == GROUPS, "Wrong waveform partition")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for m in MATERIALS:
        data = read(m, responses=False)
        w = ordinary(data, "dense")
        selected = [r for r in rows if r["material"] == m]
        require(
            data.h is None and np.array_equal(w.row, [int(r["row"]) for r in selected]),
            "Incorrect regular panel",
        )
        b = np.abs(data.b[w.row, w.start].astype(float))
        require(
            np.isfinite(b).all() and len(b) == len(set(b)), "Non-finite or tied anchor"
        )
        for r, x in zip(selected, b, strict=True):
            yield dict(
                material=m,
                row=r["row"],
                group=r["group"],
                separate=r["separate"],
                above=int(x > 0.1),
                upper=int(x > np.median(b)),
            )


def bins(rows):
    for tag in ("above", "upper"):
        high = np.array([bool(int(r[tag])) for r in rows])
        for separate in (0, 1):
            for right in (0, 1):
                select = high == right
                if separate:
                    weight = weights(
                        [
                            int(r["group"]) if ok and int(r["separate"]) else None
                            for ok, r in zip(select, rows, strict=True)
                        ]
                    )
                else:
                    require(select.any(), "Empty anchor bin")
                    weight = select / select.sum()
                yield (
                    dict(
                        rule=tag,
                        separate=separate,
                        high=right,
                        n=int((weight > 0).sum()),
                    ),
                    weight,
                )


def scores(positive, linear, w):
    require(
        positive.shape == linear.shape == w.shape
        and np.isfinite(positive + linear + w).all()
        and (positive >= 0).all()
        and (linear >= 0).all()
        and (w >= 0).all()
        and np.isclose(w.sum(), 1),
        "Missing paired errors",
    )
    a, b = np.sqrt([w @ positive, w @ linear])
    require(b > 0, "Zero reference error")
    better = np.sign(linear - positive)
    return dict(positive=a, linear=b, gain=1 - a / b, wins=w @ ((1 + better) / 2))


def aggregate(table):
    index = {
        (r["material"], r["band"], r["rule"], int(r["separate"]), int(r["high"])): r
        for r in table
    }
    require(len(index) == len(table) == 64, "Wrong group count")
    for rule in ("above", "upper"):
        for sep in (0, 1):
            for metric in ("gain", "wins"):
                bands = {}
                eligible = {}
                for band in BANDS:
                    eligible[band] = all(
                        int(index[m, band, rule, sep, i]["eligible"]) == 1
                        for m in MATERIALS
                        for i in (0, 1)
                    )
                    pair = np.array(
                        [
                            [
                                float(index[m, band, rule, sep, i][metric])
                                for m in MATERIALS
                            ]
                            for i in (0, 1)
                        ]
                    )
                    bands[band] = pair[1] - pair[0]
                bands["difference"] = bands["fast"] - bands["dense"]
                eligible["difference"] = all(eligible.values())
                for band, d in bands.items():
                    require(np.isfinite(d).all(), "Invalid contrast")
                    omit = (d.sum() - d) / 3
                    yield dict(
                        rule=rule,
                        separate=sep,
                        metric=metric,
                        band=band,
                        **dict(zip(MATERIALS, d, strict=True)),
                        mean=d.mean(),
                        min_omit=omit.min(),
                        eligible=int(eligible[band]),
                        passed=int(
                            eligible[band] and (d > 0).all() and omit.min() >= 0.1
                        ),
                    )


def fixed(rows, prefix="flux", materials=MATERIALS):
    entries = load(OUT / (prefix + "_profiles.json"))["trials"]
    by_task = {r["task"]: r for r in entries}
    for m in materials:
        selected = [r for r in rows if r["material"] == m]
        for band in BANDS:
            key = f"flux_{band}_{m.lower()}"
            path = PRIVATE / (key + "_profiles.npz")
            cases = PRIVATE / (key + "_controls.npz")
            require(
                file_hash(path) == by_task[key]["answers"]
                and file_hash(cases) == by_task[key]["source"],
                "Wrong source",
            )
            with (
                np.load(path, allow_pickle=False) as raw,
                np.load(cases, allow_pickle=False) as data,
            ):
                actual = data["coarse_target"][..., 0].astype(float)
                validation = data["id_target"][..., 0].astype(float)
                eligible = all(
                    np.mean((raw["id_32_" + k][..., 0] - validation) ** 2)
                    < 0.25 * np.mean(validation**2)
                    for k in ("positive", "linear")
                )
                y0 = data["coarse_input"][:, 0, 8]
                require(
                    np.array_equal(
                        abs(y0.astype(float)) > 0.1, [int(r["above"]) for r in selected]
                    ),
                    "Different anchors",
                )
                p, q = [
                    np.mean((raw["coarse_32_" + k][..., 0] - actual) ** 2, axis=1)
                    for k in ("positive", "linear")
                ]
            for tags, w in bins(selected):
                yield dict(
                    material=m,
                    band=band,
                    eligible=int(eligible),
                    **tags,
                    **scores(p, q, w),
                )


def main(split=False, compact=False):
    path = OUT / "flux_anchor.csv"
    if not compact:
        rows = list(partition())
        require(len(rows) == 381, "Missing test cases")
        if path.exists():
            with path.open() as f:
                require(
                    list(csv.DictReader(f))
                    == [{k: str(v) for k, v in r.items()} for r in rows],
                    "Changed anchors",
                )
        else:
            write_csv(path, rows)
        require(file_hash(path) == MASK, "Wrong anchor assignments")
        if split:
            for m in MATERIALS:
                print(
                    m,
                    [r["n"] for r, _ in bins([t for t in rows if t["material"] == m])],
                )
            return
        write_csv(OUT / "flux_anchor_scores.csv", list(fixed(rows)))
    with (OUT / "flux_anchor_scores.csv").open() as f:
        table = list(csv.DictReader(f))
    out = list(aggregate(table))
    write_csv(OUT / "flux_anchor_effects.csv", out)
    print(len(out), "stratum contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--split", action="store_true")
    g.add_argument("--compact", action="store_true")
    main(**vars(p.parse_args()))
