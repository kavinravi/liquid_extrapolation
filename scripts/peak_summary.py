"""Check finite readout perturbations before summarizing each fitted peak model."""

from harness.storage import require
from latching.data import TESTS
from scripts.held_summary import read, save

SCORES = (
    "clean",
    "robust",
    "rising",
    "falling",
    "mean_absolute",
    "sensitivity",
    "separation",
)


def qualify(r, spec, split):
    dims, _, _ = TESTS[split]
    options = spec.get("kwargs", {})
    eligible = (
        spec.get("factory") in ("latching:Graft", "latching:Direct")
        and 0 < options.get("d", 0) <= dims
        and not options.get("global_context", False)
    )

    def get(k):
        return r[split + "_" + k]

    e = get("robust")
    require(
        get("clean") <= e + 2e-5
        and get("mean_absolute") <= e + 1e-12
        and e == max(get("rising"), get("falling")),
        "Invalid perturbed endpoints",
    )
    margin = 1 / (2 * (dims + 1)) - e
    if eligible and options["cell"] in ("input", "threshold", "affine"):
        require(margin <= 1e-5, "Input-only control breached the finite bound")
    r[split + "_eligible"] = int(eligible)
    r[split + "_cross"] = int(eligible and r["passed"] and margin > 1e-5)


def summarize(name="peak_pilot"):
    fields = {(k, "rmse"): k for k in ("id", "twice", "long", "history")}
    fields.update({(k, "terminal"): k + "_last" for k, _ in list(fields)})
    fields["id", "zero"] = "zero"
    fields.update({(k, s): k + "_" + s for k in TESTS for s in SCORES})
    cfg, trials = read(name, fields)
    for (_, model, _), r in trials.items():
        require(r["passed"] == (r["id"] < 0.5 * r["zero"]), "Changed ordinary gate")
        for split in TESTS:
            qualify(r, cfg["models"][model], split)
    return save(name, cfg, trials)


if __name__ == "__main__":
    for r in summarize():
        print(
            r["task"],
            r["model"],
            round(r["id"], 5),
            round(r["eight_clean"], 5),
            round(r["eight_robust"], 5) if r["eight_eligible"] else "-",
            round(r["eight_cross"] * r["n"]) if r["eight_eligible"] else "-",
        )
