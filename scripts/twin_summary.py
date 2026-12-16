"""Check that training partners changed while evaluation episodes stayed fixed."""

from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from contexts import KINDS, episodes
from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.context_summary import METRICS, measures, panel
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, PLANT_GRIDS
from scripts.sweep_audit import OUT, load
from study.run import put_data
from twins import NAMES, WEIGHTS

NAME = "twin_pilot"


def check_inputs(models, seeds):
    old = "context_pilot"
    entries = {n: dict(rows(OUT / n / "report/trials.csv")) for n in (NAME, old)}
    ids = {n: load(OUT / n / "plan.json")["identity"] for n in entries}
    for k, s in product(KINDS, seeds):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = put_data(root, episodes(k, s, 512))
            original = info | put_data(
                root, dict(train=episodes(k, s, 65536, train=True))
            )
            new = info | put_data(
                root, dict(train=episodes(k, 20_000_000 + s, 65536)["id"])
            )
        require(original["train"] != new["train"], "Training examples unchanged")
        trials = []
        for t in ["context_" + k] + [t for t in NAMES if t.split("_")[1] == k]:
            name, bank = (old, original) if t.startswith("context_") else (NAME, new)
            for m in models:
                uid = digest([ids[name], f"{t}/{s}/{m}", bank])
                require(
                    entries[name][t, m, s]["trial"] == uid, "Data or model mismatch"
                )
                trials.append(uid)
        yield dict(
            system=k,
            seed=s,
            checked=len(trials),
            trials=digest(sorted(trials)),
            original=original["train"]["key"],
            paired=new["train"]["key"],
            evaluation=digest(info),
        )


def main():
    cfg, data = read(
        NAME, {(g, k): g + "_" + k for g, k in product(PLANT_GRIDS, METRICS)}
    )
    base, earlier = panel("context_pilot")
    require(
        tuple(cfg["tasks"]) == NAMES
        and cfg["seeds"] == base["seeds"]
        and cfg["training"] == base["training"]
        and len(data) == 560
        and all(args == base["models"][m] for m, args in cfg["models"].items()),
        "Changed twin design",
    )
    inputs = list(check_inputs(cfg["models"], cfg["seeds"]))
    require(sum(r["checked"] for r in inputs) == 672, "Missing bank comparisons")
    write_csv(OUT / "twin_inputs.csv", inputs)
    for (t, m, s), record in data.items():
        measures(record)
        k = t.split("_")[1]
        for field in ("floor", "zero"):
            for g in PLANT_GRIDS:
                v = g + "_" + field
                require(
                    record[v] == earlier["context_" + k, m, s][v], "Mismatched targets"
                )
    longer, basis, course = [
        panel(n)[1] for n in ("context_long", "context_basis", "course_pilot")
    ]
    groups = {}
    for (t, m, s), r in data.items():
        prefix = t.rsplit("_", 1)[0]
        d = r["longer_difference"]
        hit = r["passed"] and r["longer_beats_bound"] and r["longer_swap_cost"] > 0
        hit = hit and all(
            d < data[prefix + "_" + w, m, s]["longer_difference"]
            for w in ("equal", "rotate")
        )
        r["candidate"] = int(hit)
        groups.setdefault((t, m), []).append(r)
    fields = (
        "passed",
        "candidate",
        "params",
        "ms",
        "train_s",
        "id_rmse",
        "margin",
        *("longer_" + k for k in (*METRICS, "ratio", "beats_bound", "swap_cost")),
        "equal_rmse",
        "uneven_rmse",
    )
    results = []
    for (t, m), group in groups.items():
        _, k, mode = t.split("_")
        require(len(group) == 4 and mode in WEIGHTS, "Missing weight or seed")
        scores = {
            q: (sum if q in ("passed", "candidate", "longer_beats_bound") else fmean)(
                row[q] for row in group
            )
            for q in fields
        }
        ref = "context_" + k
        for tag, values in (
            ("independent", earlier),
            ("long", longer),
            ("ridge", basis),
        ):
            key = ("ridge_" + m) if tag == "ridge" else m
            scores[tag + "_rmse"] = fmean(
                values[ref, key, s]["longer_rmse"] for s in cfg["seeds"]
            )
        scores["dictionary_rmse"] = fmean(
            earlier[ref, "dictionary", s]["longer_rmse"] for s in cfg["seeds"]
        )
        scores["lead_rmse"] = fmean(
            course["course912_" + k + "_lead", m, s]["longer_rmse"]
            for s in cfg["seeds"]
        )
        results.append(dict(task=k, mode=mode, model=m, **scores))
    write_csv(OUT / NAME / "fits.csv", list(data.values()))
    write_csv(OUT / NAME / "means.csv", results)
    survivors = [
        (name, m)
        for name, m in product(WEIGHTS, cfg["models"])
        if all(
            sum(
                r["candidate"]
                for r in results
                if r["task"] == k and r["mode"] == name and r["model"] == m
            )
            == 4
            for k in KINDS
            if k != "direct"
        )
    ]
    print("All delayed candidates", survivors)


if __name__ == "__main__":
    main()
