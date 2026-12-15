"""Index original attempts. Recovery runs and smoke checks never enter the scientific means."""

import json
import lzma
from functools import lru_cache

import torch

from harness import build_model, get_task
from harness.cost import operations
from scripts.compare import OUT, load, row, write_csv
from scripts.replay_results import STUDIES
from study.run import configure


@lru_cache
def cost(name, arm, width, position, placement):
    task = get_task(name)
    spec = dict(builtin=arm)
    if task.family == "core":
        spec.update(position=position, placement=placement)
    model = build_model(task, spec, width)
    x = torch.ones(1, task.length, task.input_dim)
    x[..., -1] = task.dt_scale
    profile = operations(model, x)
    assert profile["forward_flops"] > 0
    return dict(params=sum(p.numel() for p in model.parameters()), **profile)


def trial(r, replays, recovered):
    cfg = r["config"]
    name = ("grid_" if r["study"] == "grids" else "") + cfg["task"]
    task = get_task(name)
    profile = cost(name, r["arm"], cfg["width"], cfg.get("position"), cfg.get("placement"))
    sha = r["record_sha256"]
    n = cfg["steps"] * cfg["batch_size"]
    entry = dict(
        study=r["study"],
        task=name,
        arm=r["arm"],
        seed=cfg["seed"],
        variant=cfg["variant"],
        record=sha,
        start=r["start"],
        end=r["end"],
        requested_steps=cfg["steps"],
        batch_size=cfg["batch_size"],
        length=task.length,
        width=cfg["width"],
        params=profile["params"],
        forward_flops=profile["forward_flops"],
        endpoint=task.primary,
        metric=task.metric,
        larger_is_better=task.classification,
    )
    if "error" in r:
        diagnostic = recovered.pop(sha)
        assert sha not in replays
        return entry | dict(
            status="failed",
            failed_update_reconstructed=diagnostic["step"],
            failure=r["error"].strip().splitlines()[-1],
        )
    replay = replays.pop(sha)
    assert profile["params"] == r["params"] and r["tokens"] == n * task.length
    assert replay["max_abs"] == 0 and not replay["flips"] and "check_error" not in replay
    m = r["metrics"]
    if task.family == "core":
        ok = row(r)["ok"]
    elif task.classification:
        ok = m["id"]["final"] >= 0.95
    else:
        ok = m["id"]["rmse"] < 0.5 * m["id"]["zero"]
    return entry | dict(
        status="ok",
        metrics_replayed=replay["metrics"],
        values_replayed=replay["values"],
        id_ok=bool(ok),
        id=m["id"][task.metric],
        primary=m[task.primary][task.metric],
        examples=n,
        labels=n if name.startswith("single_") else r["tokens"],
        tokens=r["tokens"],
        train_s=r["train_s"],
        total_s=r["total_s"],
        train_peak_bytes=r["train_peak_bytes"],
        peak_bytes=r["peak_bytes"],
        median_ms=r["ms"],
        last_loss=r["last_loss"],
        clips=r["clips"],
        max_grad=r["max_grad"],
        weights=r["files"]["weights.pt"],
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    configure()
    torch.manual_seed(0)
    with lzma.open(OUT / "replay.json.xz", "rt") as f:
        workers = json.load(f)["verified"]
    replays = {r["record"]: r for w in workers for r in w["records"]}
    recovered = {
        r["replay"]["failure"]: r["replay"] for r in json.loads((OUT / "recovery.json").read_text())
    }
    summaries, trials = [], []
    for study in STUDIES:
        runs = load(study)
        rows = [trial(r, replays, recovered) for r in runs]
        assert len({r["record"] for r in rows}) == len(rows)
        trials.extend(rows)
        valid = [r for r in rows if r["status"] == "ok"]
        summaries.append(
            dict(
                study=study,
                planned=len(rows),
                completed=len(valid),
                failed=len(rows) - len(valid),
                tasks=len({r["task"] for r in rows}),
                arms=len({r["arm"] for r in rows}),
                seeds=len({r["seed"] for r in rows}),
                variants=len({r["variant"] for r in rows}),
                id_passed=sum(r["id_ok"] for r in valid),
                **{
                    k: sum(r[k] for r in valid)
                    for k in (
                        "tokens",
                        "labels",
                        "examples",
                        "train_s",
                        "total_s",
                        "metrics_replayed",
                        "values_replayed",
                    )
                },
                updates=sum(r["requested_steps"] for r in valid),
            )
        )
    assert not replays and not recovered and len(trials) == 4296
    write_csv(OUT / "inventory.csv", trials)
    write_csv(OUT / "inventory_summary.csv", summaries)
    unique = sorted(
        {(r["task"], r["arm"], r["width"], r["params"], r["forward_flops"]) for r in trials}
    )
    print(len(unique), "model/task/width profiles")
    for k in (
        "planned",
        "completed",
        "failed",
        "id_passed",
        "tokens",
        "labels",
        "updates",
        "examples",
        "train_s",
        "total_s",
        "metrics_replayed",
        "values_replayed",
    ):
        print(k, sum(x[k] for x in summaries))


if __name__ == "__main__":
    main()
