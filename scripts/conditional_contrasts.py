"""The 162 paired tests of response degree, propagation, FFN and training design."""

import json
import math
from statistics import fmean

from conditional import LAWS
from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.conditional_scores import NAME
from scripts.exposure_contrasts import load, rows
from scripts.sweep_summary import OUT, index

GROUPS = {
    "basis": ("pooled", "mlp", "line", "basis_input", "basis_scan", "soft_basis", "hybrid"),
    "quadratic": ("basis", "mlp", "quadratic_input", "quadratic_scan", "quadratic_soft"),
    "hybrid": ("hybrid_input", "hybrid_scan", "swiglu", "gru", "cfc", "affine", "liquid"),
    "liquid": ("affine", "swiglu", "gru", "cfc"),
}
DESIGN = (
    "quadratic",
    "quadratic_input",
    "quadratic_scan",
    "quadratic_four",
    "quadratic_soft",
    "basis",
    "line",
    "mlp",
    "hybrid",
    "gru",
    "swiglu",
    "liquid",
)


def comparisons():
    for law in LAWS:
        task = "conditional_" + law
        for m, controls in GROUPS.items():
            for c in controls:
                yield task, m, task, c, "joint"
        for m in ("basis", "quadratic"):
            yield task, m, task, m + "_four", "third"
    for m in DESIGN:
        yield "conditional_open", m, "conditional_blind", m, "joint"


def pair(a, b, split):
    mild = "mild" if split == "joint" else "third_mild"
    for key in (split, mild):
        require(
            a["bank_" + key]
            and a["bank_" + key] == b["bank_" + key]
            and a["zero_" + key] == b["zero_" + key],
            "Different evaluation cases",
        )
    av, bv = float(a[split]), float(b[split])
    zero = float(a["zero_" + split])
    diff = float(b[mild]) - float(a[mild])
    require(
        all(0 <= v < math.inf for v in (av, bv, zero)) and math.isfinite(diff), "Invalid endpoints"
    )
    return dict(
        candidate=av,
        baseline=bv,
        zero=zero,
        benefit=bv - av,
        mild=diff,
        candidate_id=a["id_ok"] == "True",
        control_id=b["id_ok"] == "True",
        first=a["attempt"] == b["attempt"] == "1",
    )


def passes(r):
    return (
        r["qualified"] == 16
        and r["low"] > 0
        and r["p_holm"] < 0.05
        and r["benefit"] >= max(0.01, 0.1 * r["baseline"])
        and r["mild"] >= 0
    )


def compute(data, seeds):
    require(len(seeds) == len(set(seeds)) == 16, "Different seed panel")
    tests, pairs = [], []
    for t, m, u, c, split in comparisons():
        tags = dict(task=t, model=m, control_task=u, control=c, split=split)
        group = [tags | dict(seed=s) | pair(data[t, m, s], data[u, c, s], split) for s in seeds]
        pairs.extend(group)
        tests.append(tags | estimate(group))
    finish(tests, 162)
    return tests, pairs


def estimate(group):
    stat = effect([r["benefit"] for r in group])
    stat["raw_p"] = stat["p"]
    stat["qualified"] = sum(r["candidate_id"] and r["control_id"] and r["first"] for r in group)
    if stat["qualified"] < 16:
        stat["p"] = 1.0
    for k in ("candidate", "baseline", "zero", "mild"):
        stat[k] = fmean(r[k] for r in group)
    for k in ("candidate", "baseline"):
        stat[k + "_beats_zero"] = fmean(r[k] < r["zero"] for r in group)
    return stat


def finish(tests, size):
    require(len(tests) == size, "Wrong family")
    holm(tests)
    for r in tests:
        r["passes"] = bool(passes(r))


def run():
    base = OUT / NAME
    report = base / "report"
    idx = index(report)
    require(
        idx["complete"] == idx["replayed"] == idx["planned"] == 2304 and idx["max_abs"] == 0,
        "Unverified trials",
    )
    cfg = json.loads((report / "study.json").read_text())["config"]
    trials = dict(rows(report / "trials.csv"))
    data = {}
    for key, row in load(OUT / "conditional_scores", idx["id"]):
        require(
            key not in data
            and all(row[k] == trials[key][k] for k in ("trial", "id_ok", "attempt"))
            and abs(float(row["joint"]) - float(trials[key]["primary"])) < 1e-14,
            "Different trial",
        )
        data[key] = row
    require(data.keys() == trials.keys(), "Missing scores")
    expected = {(k, s) for k in data for s in ("joint", "mild", "third", "third_mild")}
    for key, m in rows(report / "metrics.csv"):
        s = m["split"]
        if m["metric"] == "terminal" and s in ("joint", "mild", "third", "third_mild"):
            require(abs(float(m["value"]) - float(data[key][s])) < 1e-14, "Different endpoint")
            expected.remove((key, s))
    require(not expected, "Incomplete metric table")
    tests, pairs = compute(data, cfg["seeds"])
    write_csv(base / "contrasts.csv", tests)
    write_csv(base / "contrast_seeds.csv", pairs)
    print(
        sum(r["passes"] for r in tests),
        "passed,",
        sum(r["qualified"] == 16 for r in tests),
        "eligible out of",
        len(tests),
    )


if __name__ == "__main__":
    run()
