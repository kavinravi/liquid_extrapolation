"""Choose eight length-24 diagnostics per law from the first sweep, prior to fresh fits."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.evaluate import machine
from scripts.action_analysis import roll, trace
from scripts.action_execution import rows
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def choose(gaps, count=8):
    """Prefer new detections, then previously underrepresented fits. Ties use word order."""
    if not 0 < count <= len(gaps) or not np.isfinite(gaps).all():
        raise ValueError("Invalid score matrix")
    hits = gaps > 0.1
    coverage = np.zeros(hits.shape[1], int)
    selected = []
    for _ in range(count):
        gain = hits[:, coverage == 0].sum(1)
        repeat = hits @ (1 << (count - coverage))
        score = gain * (hits.shape[1] * 2**count + 1) + repeat
        score[selected] = -1
        i = int(score.argmax())
        selected.append(i)
        coverage += hits[i]
        yield i, int(gain[i]), int((coverage > 0).sum())


def candidates(bank):
    return np.array(
        sorted(
            {
                tuple(w[:i] + [0] * (24 - len(w)) + w[i:])
                for seqs in bank.values()
                for w in seqs
                if len(w) <= 24
                for i in range(1, len(w) + 1)
            }
        )
    )


def run(out):
    configure()
    labels = "challenge/minima.json"
    weights = "results/sweeps/action_weights/scores.csv"
    trials = "results/sweeps/action_sweep/report/trials.csv"
    plan = json.loads((OUT / "action_sweep/plan.json").read_text())
    records = dict(rows(ROOT / weights))
    models = plan["config"]["models"]
    (out / "raw").mkdir(parents=True, exist_ok=False)
    files, decisions = {}, []
    for world, bank in json.loads((ROOT / labels).read_text()).items():
        words = candidates(bank)
        a, b = (t.numpy() for t in machine(world))
        y = b[trace(a, words[:, 0], words[:, 1:])][:, -1]
        ids, logits = [], []
        for key, r in rows(ROOT / trials):
            if key not in records or not r["task"].endswith("_" + world) or r["id_ok"] != "True":
                continue
            fit = records[key]
            assert fit["trial"] == r["trial"]
            w, d = (np.array(json.loads(fit[k])) for k in ("transitions", "decoder"))
            params = models[r["model"]].get("kwargs", {})
            z = roll(
                6 * w,
                8 * d,
                words[:, 0],
                words[:, 1:],
                power=params.get("power", 1),
                logit=params.get("logits", False),
            )
            ids.append(key)
            logits.append(z[:, -1])
        probs = np.stack(logits, axis=1)
        target = (1 - 2 * y[:, None]) * (probs[:, :, 1] - probs[:, :, 0])
        f = out / "raw" / (world + ".npz")
        with f.open("xb") as stream:
            np.savez_compressed(stream, words=words, ids=np.array(ids), labels=y, terminal=probs)
        files[str(f.relative_to(out))] = file_hash(f)
        for rank, (i, added, covered) in enumerate(choose(target), 1):
            decisions.append(
                dict(
                    world=world,
                    rank=rank,
                    word=json.dumps(words[i].tolist()),
                    candidates=len(words),
                    fits=len(ids),
                    detected=int((target[i] > 0.1).sum()),
                    added=added,
                    covered=covered,
                    answer=int(y[i]),
                )
            )
        print(world, len(words), len(ids), covered, flush=True)
    write_csv(out / "scores.csv", decisions)
    files["scores.csv"] = file_hash(out / "scores.csv")
    paths = [
        labels,
        weights,
        trials,
        "scripts/probe_design.py",
        "scripts/action_analysis.py",
        "scripts/action_execution.py",
        "research/evaluate.py",
    ]
    write_json(
        out / "manifest.json",
        dict(study=plan["identity"], files=files, sources={k: file_hash(ROOT / k) for k in paths}),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
