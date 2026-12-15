"""Extract two timed responses per mode using only a frozen network and artificial inputs."""

from pathlib import Path

import numpy as np
import torch

from aliasing import BASE, SHIFTS, controls, installed
from harness import build_model
from harness.storage import open_bank
from scripts.alias_scores import compare, geometry, load_study
from scripts.compare import write_csv
from scripts.time_input import evaluate
from scripts.transport_scores import fit_steps
from src.evaluate import rollout
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@torch.inference_mode()
def extract(net):
    u, m, t = controls(32, 113891)
    x = torch.stack((u * 0, u * 0, u, m, t * BASE), -1).float()
    y = rollout(net, x, 2)
    x[:, 1:, :2] = y[:, :-1]
    tapes = {"self": (x, y)}
    eye = torch.eye(3)
    for method, pts in (
        ("basis", torch.cat((eye, eye[:1] * 0))),
        ("symmetric", torch.cat((eye, -eye))),
    ):
        commands = torch.tensor([[mode, BASE * k / 32] for mode in (0, 1) for k in (31, 33)])
        v = torch.cat((pts.repeat(4, 1), commands.repeat_interleave(len(pts), 0)), -1)[:, None, :]
        tapes[method] = (v, net(v))
    return {k: (x, y, fit_steps(x, y)) for k, (x, y) in tapes.items()}


@torch.inference_mode()
def run():
    configure()
    out = ROOT / "results/local/clock_queries"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, details, studies = [], [], {}
    for kind, study in (("scaled", "time_input"), ("raw", "alias_varied")):
        root, meta, records = load_study(study)
        studies[study] = meta["identity"]
        cfg = meta["config"]
        if kind == "scaled":
            arms = list(cfg["models"])
        for seed in cfg["seeds"]:
            truth, paths, flags = {}, {}, {}
            for task in cfg["tasks"]:
                world = task.split("_")[1]
                trial = records[f"{task}/{seed}/unit"]
                info = {k: r for k, r in trial["data"].items() if k != "train"}
                bank = open_bank(root, info)
                for shift in SHIFTS:
                    truth[world, shift] = bank[f"{shift}_{world}"][1].numpy()
                for arm in arms:
                    rec = records[f"{task}/{seed}/{arm}"]
                    folder = root / "trials" / rec["key"] / "attempt-001"
                    net = build_model(task, cfg["models"][arm], cfg["training"]["width"]).eval()
                    net.load_state_dict(
                        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                    )
                    save = {}
                    for method, (x, y, w) in extract(net).items():
                        ref = rec["references"]["id"]["persistence"]
                        stats, extra, pred = evaluate(bank | {"train": (x, y)}, ref, w, y)
                        save[method + "_queries"] = x.numpy()
                        save.update({method + "_" + k: v for k, v in extra.items()})
                        details.append(
                            dict(
                                kind=kind,
                                seed=seed,
                                task=task,
                                model=arm,
                                method=method,
                                source_ok=rec["id_ok"],
                                **stats,
                            )
                        )
                        flags[arm, method] = (
                            flags.get((arm, method), True) and stats["id_ok"] and rec["id_ok"]
                        )
                        paths[world, arm, method] = pred
                    np.savez_compressed(raw / f"{kind}-{task}-{seed}-{arm}.npz", **save)
            for (arm, method), ok in flags.items():
                for shift in SHIFTS:
                    r = geometry(
                        truth["low", shift],
                        truth["high", shift],
                        paths["low", arm, method][shift],
                        paths["high", arm, method][shift],
                    )
                    rows.append(
                        dict(
                            cohort=kind + "_" + method,
                            model=arm,
                            seed=seed,
                            qualified=ok,
                            shift=shift,
                            **r,
                        )
                    )
            print(kind, seed, flush=True)
    summary, tests = compare(rows, primary="scaled_self", family_size=5)
    for name, table in (
        ("scores", rows),
        ("projections", details),
        ("summary", summary),
        ("contrasts", tests),
    ):
        write_csv(out / (name + ".csv"), table)
    files = {str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()}
    sources = [
        Path(__file__),
        ROOT / "scripts/time_input.py",
        ROOT / "scripts/transport_scores.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "notes/queries.md",
        ROOT / "transport/__init__.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            studies=studies,
            files=files,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
