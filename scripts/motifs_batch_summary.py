"""Compare aggregation before projection and alternative final batch sizes."""

from functools import partial
from itertools import combinations, product

from harness.storage import require
from scripts import motifs_batch as study, motifs_gauss_summary as prev
from scripts.compare import write_csv
from scripts.motifs_recovery_replication import PARENT, SEEDS
from scripts.sweep_summary import OUT

main, prior = prev.main, prev.prior
MODELS = tuple("noisy_" + k for _, k in study.SPECS)


def comparisons():
    for (a, b), m in product(combinations(main.ORDERS, 2), MODELS):
        yield b, m, a, m
    for d in main.ORDERS:
        for m, base in product(MODELS, ("noisy_cold_direct", "noisy_copy_full")):
            yield d, m, d, base
        for i, j in ((1, 0), (3, 2), (3, 1)):
            yield d, MODELS[i], d, MODELS[j]


def compute(data, seeds=SEEDS):
    roster = list(comparisons())
    require(
        len(set(roster)) == len(roster) == 45
        and set(data)
        == set(product(main.PANELS, main.ORDERS, main.MODELS + prev.ALL + MODELS, seeds)),
        "Incomplete study",
    )
    tests, draws = main.compare(data, seeds, roster)
    thresholds, changes = prior.extra(data, seeds, MODELS)
    require(len(tests) == 630 and len(thresholds) == 32, "Incomplete testing family")
    prior.decide(tests, thresholds)
    return tests, draws, thresholds, changes


if __name__ == "__main__":
    for parent, folder, seeds in (
        ("motifs_pilot", "motifs_batch", (56991,)),
        (PARENT, study.NAME, SEEDS),
    ):
        data, means = prior.read(
            parent, folder, seeds, loader=partial(prev.tables, specs=study.SPECS), methods=MODELS
        )
        write_csv(OUT / folder / "means.csv", means)
        write_csv(OUT / folder / "exposed.csv", list(prev.exposed(data, MODELS)))
    previous, _ = prior.read(PARENT, study.SOURCE, SEEDS, loader=prev.tables, methods=prev.ALL)
    for name, items in zip(
        ("contrasts", "contrast_seeds", "thresholds", "threshold_seeds"),
        compute(previous | data),
        strict=True,
    ):
        print(name, len(items))
        write_csv(OUT / study.NAME / (name + ".csv"), items)
