"""Regenerate every commissioning bank and verify trial IDs across studies on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

from commission import installed
from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.commission_controls import BLOCKS, EVAL
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_audit import OUT, load
from study.run import put_data


def verify(task, seeds, size, groups):
    trials = {}
    for name, n in groups.items():
        root = OUT / name
        plan = load(root / "plan.json")
        identity = plan.pop("identity")
        cfg = plan["config"]
        require(
            identity == digest(plan)
            and cfg["tasks"] == [task]
            and cfg["seeds"] == list(seeds)
            and cfg["eval_size"] == size
            and cfg["case_seed"] is None
            and len(cfg["models"]) == n,
            f"Wrong commissioning plan in {name}",
        )
        entries = list(rows(root / "report/trials.csv"))
        trial = dict(entries)
        require(
            len(trial) == len(entries) == n * len(seeds), "Missing or duplicate trial"
        )
        trials[name] = identity, cfg["models"], trial
    for seed in seeds:
        with TemporaryDirectory() as folder:
            info = put_data(Path(folder), TASKS[task].batches(seed, size, 65536))
        ids = []
        for name, (identity, models, trial) in trials.items():
            for model in models:
                r = trial.pop((task, model, seed))
                key = f"{task}/{seed}/{model}"
                require(
                    r["status"] == "ok"
                    and r["study_id"] == identity
                    and r["trial"] == digest([identity, key, info]),
                    f"Bank mismatch at {name}/{key}",
                )
                ids.append(r["trial"])
        yield dict(
            task=task,
            seed=seed,
            fits=len(ids),
            records=digest(sorted(ids)),
            train=info["train"]["key"],
            evaluation=digest({k: v for k, v in info.items() if k != "train"}),
        )


def main():
    with installed():
        checks = list(
            verify(
                "commission_dev",
                range(113005, 113009),
                256,
                {"commission_dev_low": 32, "commission_dev_high": 32},
            )
        )
        for name, seeds in BLOCKS.items():
            checks.extend(
                verify(
                    "commission_test",
                    seeds,
                    EVAL,
                    {name: 32, name.replace("commission", "erlang"): 16},
                )
            )
    for key in ("train", "evaluation", "records"):
        require(
            len({r[key] for r in checks}) == len(checks) == 36, "Repeated seed or bank"
        )
    write_csv(OUT / "commission_inputs.csv", checks)
    print(sum(r["fits"] for r in checks), "matched trial IDs", digest(checks))


if __name__ == "__main__":
    main()
