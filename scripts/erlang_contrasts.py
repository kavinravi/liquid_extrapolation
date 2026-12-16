"""Matched commissioning follow-up with delays in attention and the feedforward slot."""

from itertools import product
from statistics import fmean

from harness.storage import require
from scripts import commission_contrasts as base
from scripts.compare import holm, write_csv
from scripts.sweep_summary import OUT

REPEATS = ("mass_command", "clock_lag_both")


def configuration(parent):
    models = {m: parent["models"][m] for m in REPEATS}
    for m in REPEATS:
        cfg = models[m]
        models[m + "_context"] = cfg | {"kwargs": cfg["kwargs"] | {"local": False}}
    for order, local, lag in product((2, 3, "mix"), (True, False), (False, True)):
        name = (
            f"erlang_{order}" + ("" if local else "_context") + ("_lag" if lag else "")
        )
        models[name] = dict(
            factory="delayed:Delayed", kwargs=dict(order=order, local=local, lag=lag)
        )
    return parent | dict(
        models=models,
        baseline=REPEATS[0],
        extra_sources=parent["extra_sources"] + ["notes/delayed_attention.md"],
    )


def merge(parent, more, seeds):
    repeats = set(product([base.TASK], REPEATS, seeds))
    require(set(parent).intersection(more) == repeats, "Expected two repeated controls")
    for key in repeats:
        a, b = parent[key], more[key]
        require(
            all(a[k] == b[k] for k in (*base.FIELDS.values(), "params", "passed")),
            "Changed repeated control",
        )
    checks = {}
    for r in (parent | more).values():
        base.verify(r, checks)
    return more | parent


def hypotheses(old, new):
    for case in base.hypotheses(old + new):
        if case[1] in new or case[2] in new:
            yield case


def main():
    dev = base.selection()
    require(dev["training"]["learning_rate"] == 0.003, "Selection changed")
    old = tuple(dev["models"]) + base.CONTROLS
    new = tuple(m for m in configuration(dev)["models"] if m not in REPEATS)
    require(len(new) == 14 and not set(new).intersection(old), "Wrong additions")
    raw = {}
    for name, seeds in base.BLOCKS.items():
        cfg, more = base.read(name.replace("commission_", "erlang_"), base.FIELDS)
        require(
            cfg == configuration(base.configuration(dev, name)), "Changed extension"
        )
        require(
            set(more) == set(product([base.TASK], cfg["models"], seeds)),
            "Incomplete grid",
        )
        raw.update(merge(base.panel(name, dev), more, seeds))
    data, means = {}, []
    for t, m in product(base.PANELS, old + new):
        d = data[t, m] = [
            base.reduce_panel(raw[base.TASK, m, s], t) for s in base.SEEDS
        ]
        avg = {
            k: (sum if k == "passed" else fmean)(r[k] for r in d)
            for k in d[0]
            if k not in ("task", "seed", "model")
        }
        means.append(dict(task=t, model=m, n=len(d), **avg))
    cases = list(hypotheses(old, new))
    require(len(cases) == len(set(cases)) == 60508, "Changed follow-up family")
    results = [base.contrast(*case, data) for case in cases]
    holm(results)
    for r in results:
        r["direction"] = base.direction(r)
    write_csv(OUT / "erlang_means.csv", means)
    write_csv(OUT / "erlang_contrasts.csv", results)
    print(len(results), "tests", sum(abs(r["direction"]) for r in results), "decisions")


if __name__ == "__main__":
    main()
