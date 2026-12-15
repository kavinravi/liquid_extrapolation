"""Prospective paired gate sensitivity and frozen-weight interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.plan import load_config, source_hashes
from harness.storage import audit
from scripts.compare import effect, holm, write_csv
from scripts.partition import cases, score, summarize
from src.evaluate import rollout
from study.run import configure, file_hash

SEEDS = (913901, 913911, 913921, 913931)
PAIRS = (
    ("unit", "power"),
    ("unit", "odds"),
    ("unit", "linear"),
    ("linear", "power"),
    ("odds", "power"),
    ("constant", "two_stage"),
    ("power", "two_stage"),
    ("two_stage", "no_carry"),
    ("liquid", "affine"),
)


def contrasts(rows, seeds):
    bank = {(r["model"], r["seed"], r["spread"]): r for r in rows}
    if len(bank) != len(rows):
        raise ValueError("Duplicate result")
    results, pairs = [], []
    for a, b in PAIRS:
        diff = []
        for seed in seeds:
            entries = [bank[m, seed, d] for m in (a, b) for d in (4, 20)]
            narrow, wide, other_narrow, other_wide = [x["error"] for x in entries]
            diff.append(
                dict(
                    a=a,
                    b=b,
                    seed=seed,
                    joint_id=all(x["id_ok"] for x in entries),
                    narrow_a=narrow,
                    wide_a=wide,
                    narrow_b=other_narrow,
                    wide_b=other_wide,
                    benefit=(wide - narrow) - (other_wide - other_narrow),
                )
            )
        stats = effect([x["benefit"] for x in diff])
        averages = {
            k: np.mean([x[k] for x in diff]) for k in ("narrow_a", "wide_a", "narrow_b", "wide_b")
        }
        results.append(
            dict(a=a, b=b, joint_id=sum(int(x["joint_id"]) for x in diff), **averages, **stats)
        )
        pairs.extend(diff)
    holm(results)
    for r in results:
        r["passes"] = bool(
            r["joint_id"] == r["n"]
            and r["p_holm"] < 0.05
            and r["low"] > 0
            and r["benefit"] >= 0.005
            and r["wide_b"] < r["wide_a"]
        )
    return results, pairs


@torch.inference_mode()
def run(root, out):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    if (
        cfg != load_config("configs/time_gates.json")
        or source_hashes(cfg) != meta["sources"]
        or any(r["status"] != "ok" or r["previous"] for r in records)
    ):
        raise ValueError("Expected the complete original time-gate study")
    banks, labels, checks = zip(*(cases("switching", s) for s in SEEDS), strict=True)
    bank = {k: torch.cat([b[k] for b in banks]) for k in banks[0]}
    y = np.concatenate(labels)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(raw / "cases.npz", y=y, **{k: v.numpy() for k, v in bank.items()})
    rows = []
    for r in records:
        task, seed, name = r["key"].split("/")
        net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
        path = root / "trials" / r["key"] / "attempt-001" / "weights.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for label in [name] + {"unit": ["power"], "power": ["unit"]}.get(name, []):
            model = name
            if name != label:
                net.last.sub.rule = label
                model += "_to_" + label
            pred = {k: rollout(net, x, 1).numpy() for k, x in bank.items()}
            np.savez_compressed(raw / f"{seed}-{model}.npz", **pred)
            for spread, metrics in score(pred, y).items():
                rows.append(
                    dict(
                        task=task,
                        model=model,
                        seed=int(seed),
                        spread=spread,
                        trial=r["trial"],
                        id_ok=r["id_ok"],
                        **metrics,
                    )
                )
        print(r["key"], flush=True)
    means, _ = summarize(rows, len(cfg["seeds"]))
    results, pairs = contrasts(rows, cfg["seeds"])
    for name, table in (
        ("scores", rows),
        ("summary", means),
        ("contrasts", results),
        ("pairs", pairs),
    ):
        write_csv(out / f"{name}.csv", table)
    files = {
        str(p.relative_to(out)): file_hash(p) for p in [*out.glob("*.csv"), *raw.glob("*.npz")]
    }
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                study=meta["identity"],
                seeds=SEEDS,
                checks=checks,
                files=files,
                source=file_hash(Path(__file__)),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
