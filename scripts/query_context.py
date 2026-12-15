"""Equal-size probes and a nested query-count ablation on the same frozen networks."""

import json
from pathlib import Path

import numpy as np
import torch

from aliasing import SHIFTS, installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import compare, geometry, load_study
from scripts.compare import effect, holm, write_csv
from scripts.time_input import evaluate, fit_steps
from src.evaluate import rollout
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

CONTROLS = ("reset", "shuffle", "fresh", "uniform")


def tapes(net, x, y):
    if x.shape != (32, 24, 5) or x[:, 0, :2].any() or not torch.equal(x[:, 1:, :2], y[:, :-1]):
        raise ValueError("Expected the original synthetic trajectories")
    yield "self", x, y
    for count in (1, 2, 4, 8, 16):
        yield f"n{count}", x[:count], y[:count]
    z = x.reshape(-1, 1, 5)
    yield "reset", z, net(z)
    order = torch.randperm(len(z), generator=torch.Generator().manual_seed(171311))
    shuffled = z[order].reshape_as(x)
    yield "shuffle", shuffled, net(shuffled)
    fresh = x.clone()
    labels = rollout(lambda q: net(q[:, -1:]), fresh, 2)
    fresh[:, 1:, :2] = labels[:, :-1]
    yield "fresh", fresh, labels
    uniform = z.clone()
    uniform[..., :2].uniform_(-1, 1, generator=torch.Generator().manual_seed(171313))
    yield "uniform", uniform, net(uniform)


def contrasts(rows, models, seeds):
    table = {(r["model"], r["cohort"], r["seed"], r["shift"]): r for r in rows}
    if len(table) != len(rows) or len(set(seeds)) != 12 or len(set(models)) != 5:
        raise ValueError("Invalid context comparison")
    tests = []
    for model in models:
        for control in CONTROLS:

            def scores(key, shift):
                return np.array([table[model, key, s, shift]["joint"] for s in seeds])

            a, b = (scores(k, "half") for k in (control, "self"))
            qualified = sum(
                all(table[model, k, s, "half"]["qualified"] for k in (control, "self"))
                for s in seeds
            )
            tests.append(
                dict(
                    model=model,
                    control=control,
                    qualified=qualified,
                    base=a.mean(),
                    mean=b.mean(),
                    mild=(scores(control, "near") - scores("self", "near")).mean(),
                    **effect(a - b),
                )
            )
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["low"] > 0
            and r["mild"] >= 0
            and r["benefit"] >= 0.1 * r["base"]
            and r["p_holm"] < 0.05
        )
    return tests


@torch.inference_mode()
def run():
    configure()
    root, meta, records = load_study("time_input")
    cfg = meta["config"]
    base = root.parent / "clock_queries"
    original = base / "manifest.json"
    manifest = json.loads(original.read_text())
    if manifest["studies"]["time_input"] != meta["identity"]:
        raise ValueError("Different source networks")
    out = root.parent / "query_context"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    for seed in cfg["seeds"]:
        truth, paths, flags = {}, {}, {}
        for task in cfg["tasks"]:
            world = task.split("_")[1]
            info = records[f"{task}/{seed}/unit"]["data"]
            bank = open_bank(root, {k: v for k, v in info.items() if k != "train"})
            for shift in SHIFTS:
                truth[world, shift] = bank[f"{shift}_{world}"][1].numpy()
            for model, spec in cfg["models"].items():
                r = records[f"{task}/{seed}/{model}"]
                folder = root / "trials" / r["key"] / "attempt-001"
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                )
                src = f"raw/scaled-{task}-{seed}-{model}.npz"
                if file_hash(base / src) != manifest["files"][src]:
                    raise ValueError(f"Corrupt synthetic tape {src}")
                save = {}
                with np.load(base / src, allow_pickle=False) as f:
                    args = [torch.from_numpy(f["self_" + k]) for k in ("queries", "labels")]
                    for method, x, y in tapes(net, *args):
                        w = fit_steps(x, y)
                        stats, extra, pred = evaluate(
                            bank | {"train": (x, y)}, r["references"]["id"]["persistence"], w, y
                        )
                        if method == "self":
                            for k, v in extra.items():
                                np.testing.assert_array_equal(v, f["self_" + k])
                        else:
                            if method in CONTROLS:
                                save[method + "_queries"] = x.numpy()
                            save.update({method + "_" + k: v for k, v in extra.items()})
                        details.append(
                            dict(
                                task=task,
                                seed=seed,
                                model=model,
                                method=method,
                                count=y.numel() // 2,
                                source_ok=r["id_ok"],
                                **stats,
                            )
                        )
                        flags[model, method] = (
                            flags.get((model, method), True) and r["id_ok"] and stats["id_ok"]
                        )
                        paths[world, model, method] = pred
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **save)
        for (model, method), ok in flags.items():
            for shift in SHIFTS:
                stats = geometry(
                    truth["low", shift],
                    truth["high", shift],
                    paths["low", model, method][shift],
                    paths["high", model, method][shift],
                )
                rows.append(
                    dict(cohort=method, model=model, seed=seed, qualified=ok, shift=shift, **stats)
                )
        print(seed, flush=True)
    summary, _ = compare(rows, primary="self", family_size=5)
    tests = contrasts(rows, cfg["models"], cfg["seeds"])
    for name, table in (
        ("scores", rows),
        ("projections", details),
        ("summary", summary),
        ("contrasts", tests),
    ):
        write_csv(out / (name + ".csv"), table)
    sources = {**manifest["sources"]}
    for p in (Path(__file__), ROOT / "notes/query_context.md"):
        sources[str(p.relative_to(ROOT))] = file_hash(p)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    write_json(
        out / "manifest.json",
        dict(
            studies={"time_input": meta["identity"]},
            upstream=file_hash(original),
            sources=sources,
            files=files,
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
