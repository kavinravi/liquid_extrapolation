"""Paired outcomes for three pulse laws, with 261 predeclared comparisons."""

import json
from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.exchange_contrasts import TRUNKS, passes
from scripts.exposure_contrasts import load, rows
from scripts.interference_depth import MODELS as REPLAY
from scripts.interference_depth import SPLITS
from scripts.sweep_summary import OUT, index
from study.run import file_hash

STUDIES = dict(mix="interference_replication", scan="interference_scan", soft="interference_soft")
PREFIXES = ("", "scan_", "plain_")
MODELS = ("shared", "memory", "state", "power", "local", *(p + m for p in PREFIXES for m in TRUNKS))
RULES = ("signed", "cache2", "cache4", "scan2", "scan4")


def models():
    for m in TRUNKS:
        for c in ("scan_" + m, "plain_" + m, "shared"):
            yield m, c
    for c in ("memory", "state", "power", "local"):
        yield "shared", c
    for p in PREFIXES:
        for m in TRUNKS[1:]:
            yield p + m, p + "swiglu"
        for m in ("cfc", "liquid"):
            yield p + m, p + "gru"


def comparisons():
    for m in MODELS:
        yield "design", ("cross", m, "saved"), ("blind", m, "saved")
    for m, c in models():
        yield "model", ("cross", m, "saved"), ("cross", c, "saved")
    for m in ("shared", *TRUNKS):
        for r in RULES:
            yield "continuation", ("cross", m, "full"), ("cross", m, r)


def depth_rules(split):
    n = int(split[5:]) if split.startswith("large") else 4
    return ("full", "signed", *(key + str(i) for key in ("cache", "scan") for i in range(1, n + 1)))


def panel(law, study):
    report = OUT / study / "report"
    state = index(report)
    require(
        state["complete"] == state["planned"] == state["replayed"] == 640 and state["max_abs"] == 0,
        "Incomplete checkpoint verification",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    require(set(cfg["models"]) == set(MODELS) and len(cfg["seeds"]) == 16, "Unexpected cohort")
    seeds = cfg["seeds"]
    scores = OUT / (study + "_scores")
    depth = OUT / (study + "_depth")
    require(
        json.loads((depth / "manifest.json").read_text())["rate_source"]
        == file_hash(scores / "manifest.json"),
        "Different rate archive",
    )
    trials = dict(rows(report / "trials.csv"))
    data = {}
    for key, r in load(scores, state["id"]):
        require(
            key in trials
            and all(r[k] == trials[key][k] for k in ("attempt", "trial", "id_ok"))
            and abs(float(r["large8_terminal"]) - float(trials[key]["primary"])) < 1.0e-12,
            "Wrong trial",
        )
        t, m, s = key
        d = t.split("_")[-1]
        require(
            t == f"interference_{law}_{d}" and (d, m, s) not in data, "Duplicate or misplaced fit"
        )
        data[d, m, s] = r
    require(
        data.keys() == {(d, m, s) for d in ("blind", "cross") for m in MODELS for s in seeds},
        "Missing fit",
    )
    seen = set()
    for (t, m, s), r in load(depth, state["id"]):
        d = t.split("_")[-1]
        fit = data[d, m, s]
        split, rule = r["split"], r["rule"]
        key = (d, m, s, split, rule)
        require(
            t == fit["task"] and fit["trial"] == r["trial"] and key not in seen, "Unpaired replay"
        )
        seen.add(key)
        if split in ("id", "cross", "wide") and rule not in ("cache1", "scan1"):
            require(float(r["peak"]) < 2.0e-10, "Changed calibration")
        if rule == "full":
            require(
                abs(float(r["terminal"]) - float(fit[split + "_double"])) < 2.0e-7,
                "Double replay mismatch",
            )
        fit[split + "_" + rule] = r["terminal"]
    require(
        seen
        == {
            (d, m, s, k, u)
            for d in ("blind", "cross")
            for m in REPLAY
            for s in seeds
            for k in SPLITS
            for u in depth_rules(k)
        },
        "Incomplete recursion",
    )
    return seeds, data


def pair(data, s, a, b):
    left, right = (data[d, m, s] for d, m, _ in (a, b))
    require(
        all(
            left[k] == right[k]
            for k in (
                "large8_zero",
                "small8_zero",
                "true_state",
                "true_power",
                "true_local",
                "bend",
            )
        ),
        "Unpaired targets",
    )

    def values(split):
        return tuple(
            float(row[split + "_" + ("terminal" if rule == "saved" else rule)])
            for row, rule in ((left, a[2]), (right, b[2]))
        )

    p, q = values("large8")
    u, v = values("small8")
    return dict(
        seed=s,
        candidate=p,
        baseline=q,
        benefit=q - p,
        mild=v - u,
        zero=float(left["large8_zero"]),
        qualified=all(r["attempt"] == "1" and r["id_ok"] == "True" for r in (left, right)),
        residual=all(
            float(r["id_terminal"]) < 0.5 * float(r["id_baseline"]) for r in (left, right)
        ),
    )


def main():
    tests = []
    pairs = []
    fingerprints = []
    common = None
    for law, study in STUDIES.items():
        seeds, data = panel(law, study)
        if common is None:
            common = seeds
        require(common == seeds, "Different seed sets")
        for s in seeds:
            for d in ("blind", "cross"):
                for m in TRUNKS:
                    x, y = (data[d, c, s] for c in (m, "scan_" + m))
                    fingerprints.append(
                        dict(
                            law=law,
                            design=d,
                            seed=s,
                            model=m,
                            trace=x["trace_sha"] == y["trace_sha"],
                            weights=x["weights_sha"] == y["weights_sha"],
                            matched_gap=abs(float(x["large8_ablated"]) - float(y["large8_double"])),
                        )
                    )
        for kind, a, b in comparisons():
            tags = dict(
                law=law,
                kind=kind,
                design=a[0],
                model=a[1],
                rule=a[2],
                control_design=b[0],
                control=b[1],
                control_rule=b[2],
            )
            group = [pair(data, s, a, b) for s in seeds]
            pairs.extend(tags | r for r in group)
            stat = effect([r["benefit"] for r in group])
            stat["raw_p"] = stat["p"]
            stat.update(
                {k: fmean(r[k] for r in group) for k in ("candidate", "baseline", "mild", "zero")}
            )
            for key in ("qualified", "residual"):
                stat[key] = sum(r[key] for r in group)
            if stat["qualified"] < 16:
                stat["p"] = 1.0
            tests.append(tags | stat)
    require(len(tests) == 261, "Different family size")
    holm(tests)
    for t in tests:
        t["passes"] = passes(t)
        t["passes_residual"] = t["passes"] and t["residual"] == 16
    for law, study in STUDIES.items():
        for label, table in (
            ("contrasts", tests),
            ("contrast_seeds", pairs),
            ("fingerprints", fingerprints),
        ):
            write_csv(OUT / study / (label + ".csv"), [r for r in table if r["law"] == law])
        for kind in ("design", "model", "continuation"):
            group = [t for t in tests if t["law"] == law and t["kind"] == kind]
            print(
                study,
                kind,
                len(group),
                sum(r["passes"] for r in group),
                sum(r["passes_residual"] for r in group),
            )


if __name__ == "__main__":
    main()
