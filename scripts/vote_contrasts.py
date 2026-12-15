"""Fresh-seed detection and reliable-execution contrasts for the sparse action study."""

import csv
import json
from collections import defaultdict
from statistics import fmean

from harness.storage import require
from research.evaluate import WORLDS
from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT, index
from scripts.vote_replay import shape_failure
from scripts.vote_scores import NAMES
from study.run import file_hash

OLD = ("linear", "square", "fourth", "logit")
LONG = ("ordinary2048", "rare2048")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def comparisons():
    for name in ("linear", "square", "vote1", "vote2", "carry1", "carry2", "row2"):
        yield ("mix" if name == "linear" else "mix_" + name), name
    for p in ("", "mix_"):
        yield p + "vote2", p + "row2"
        for k in ("1", "2"):
            yield p + "carry" + k, p + "vote" + k
    yield "mix_carry2", "linear"
    yield "mix_carry2", "square"


def collect(trials, scores):
    table = {}
    for t in trials:
        key = "/".join(t[f] for f in ("task", "seed", "model"))
        if (
            t["status"] == "failed"
            and t["attempt"] == "1"
            and shape_failure(t["model"], t["failure"])
        ):
            continue
        require(
            t["status"] == "ok" and t["attempt"] == "1" and key not in table,
            "Missing or retried fit",
        )
        table[key] = t
    rows = defaultdict(dict)
    for r in scores:
        key, k = r["key"], r["split"]
        require(
            key in table
            and k not in rows[key]
            and all(r[f] == table[key][f] for f in ("trial", "id_ok")),
            "Unknown fit or duplicate endpoint",
        )
        n = int(r["rows"])
        world = table[key]["task"].split("_")[-1]
        expected = 128 if k == "id" else WORLDS[world][0] if k in LONG else 8
        terminal, exact = float(r["final"]), float(r["exact"])
        require(
            n == expected
            and 0 <= exact <= terminal <= 1
            and all(abs(v * n - round(v * n)) < 1e-8 for v in (terminal, exact))
            and (int(r["errors"]) == 0) == (exact == 1),
            "Invalid path score",
        )
        if k != "id":
            bits = int(r["final_bits"], 16)
            require(
                len(r["final_bits"]) == 2 * ((n + 7) // 8)
                and bits % (1 << (-n % 8)) == 0
                and abs(n * (1 - terminal) - bits.bit_count()) < 1e-8,
                "Different terminal count",
            )
        rows[key][k] = r
    data = {}
    for key, t in table.items():
        task, model, s = t["task"], t["model"], int(t["seed"])
        r = rows[key]
        require(set(r) == {"id", *NAMES, *LONG}, "Incomplete score panel")
        eligible = int(t["id_ok"] == "True")
        require(eligible == int(float(r["id"]["final"]) >= 0.95), "Different ID gate")
        exact = fmean(float(r[k]["exact"]) for k in LONG)
        data[task, model, s] = dict(
            id=eligible,
            ordinary192=float(t["primary"]),
            reliable=exact,
            usable=exact * eligible,
            all_extra=int(all(int(row["errors"]) == 0 for row in r.values())),
            **{k: int(float(r[k]["final"]) < 1) for k in NAMES},
            id128=int(float(r["id"]["final"]) < 1),
            **{k: float(r[k]["exact"]) for k in LONG},
        )
    return data


def compute(data, tasks, seeds):
    require(
        len(set(seeds)) == len(seeds) == 16 and len(set(tasks)) == len(tasks) == 8, "Panel changed"
    )
    pairs, tests = [], []
    for family, contrasts in (
        ("detection", [("chosen", k) for k in NAMES if k != "chosen"]),
        ("execution", list(comparisons())),
    ):
        group = []
        for m, b in contrasts:
            tags = dict(family=family, candidate=m, control=b)
            series = []
            for s in seeds:
                if family == "detection":
                    panel = [data[t, arm, s] for t in tasks for arm in OLD]
                    x, y = (fmean(v["id"] * v[k] for v in panel) for k in (m, b))
                    eligible = accuracy = 0
                else:

                    def delta(field):
                        return fmean(data[t, m, s][field] - data[t, b, s][field] for t in tasks)

                    x, y = (fmean(data[t, k, s]["usable"] for t in tasks) for k in (m, b))
                    eligible, accuracy = delta("id"), delta("ordinary192")
                series.append(
                    dict(
                        **tags,
                        seed=s,
                        score=x,
                        base=y,
                        benefit=x - y,
                        id_delta=eligible,
                        ordinary_delta=accuracy,
                    )
                )
            pairs.extend(series)
            result = effect([r["benefit"] for r in series])
            for k in ("score", "base", "id_delta", "ordinary_delta"):
                result[k] = fmean(r[k] for r in series)
            group.append(tags | result)
        holm(group)
        for r in group:
            r["passes"] = bool(
                r["benefit"] >= 0.1
                and r["low"] > 0
                and r["p_holm"] < 0.05
                and r["id_delta"] >= -0.05
                and r["ordinary_delta"] >= -0.02
            )
        tests.extend(group)
    return tests, pairs


def run():
    parent = OUT / "vote_replication/report"
    meta = index(parent)
    require(
        meta["replayed"] + meta["failures_reproduced"] == 2176
        and meta["attempts"] == 2176
        and meta["max_abs"] == 0,
        "Incomplete replay",
    )
    cfg = json.loads((parent / "study.json").read_text())["config"]
    folder = OUT / "vote_replication_scores"
    m = json.loads((folder / "manifest.json").read_text())
    require(
        m["study"] == meta["id"] and m["files"]["scores.csv"] == file_hash(folder / "scores.csv"),
        "Unexpected score source",
    )
    trials = read(parent / "trials.csv")
    missing = [
        "/".join(r[k] for k in ("task", "seed", "model")) for r in trials if r["status"] == "failed"
    ]
    require(sorted(missing) == sorted(m.get("failed", [])), "Different failure inventory")
    data = collect(trials, read(folder / "scores.csv"))
    tests, pairs = compute(data, cfg["tasks"], cfg["seeds"])
    summaries = []
    for t in ["all", *cfg["tasks"]]:
        for model in cfg["models"]:
            matched = [
                v for (task, arm, s), v in data.items() if arm == model and t in (task, "all")
            ]
            summaries.append(
                dict(
                    task=t,
                    model=model,
                    fits=len(matched),
                    **{k: fmean(r[k] for r in matched) for k in matched[0]},
                )
            )
    write_csv(folder / "summary.csv", summaries)
    write_csv(folder / "pairs.csv", pairs)
    write_csv(folder / "contrasts.csv", tests)
    for f in ("detection", "execution"):
        a = [r for r in tests if r["family"] == f]
        print(f, sum(r["passes"] for r in a), "/", len(a))


if __name__ == "__main__":
    run()
