"""Use the same deliberately repeated words for all 464 action models, with no fitting."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np
import torch

from extension import composition
from scripts.study_audit import verify_sources
from scripts.witnesses import words, witness
from src.pilot import ROOT
from study.run import configure, file_hash, utc, write_json
from supplement import cells

EXPORT = ("point_direct", "win2_cfc")


def score(x, y, values):
    n = x.shape[-1] - 4
    tokens = x[..., :-1].argmax(-1).numpy()
    results = {}
    for k, v in values.items():
        assert v.shape == (*y.shape, n) and np.isfinite(v).all()
        bad = witness(tokens, y, v, n)
        ok = v.argmax(-1) == y
        results[k] = dict(first=bad, exact=float(ok.all(1).mean()), failing=int((~ok).sum()))
    bad = results["fp32"]["first"]
    if bad:
        i, j = bad["example"], bad["length"] - 1
        results["reproduced"] = bool(values["fp64"][i, j].argmax() == bad["predicted"])
    return results


@torch.inference_mode()
def run(base, study):
    path = base / f"{study}.json.xz"
    packed = json.loads(lzma.decompress(path.read_bytes()))
    verify_sources(packed["hashes"], ROOT / f"configs/{study}.json")
    out = base / ("probe_" + study)
    out.mkdir(exist_ok=False)
    module = cells if study == "cells" else composition
    bank = {task: words(task) for task in composition.SIZES}
    arrays = {
        k + "_" + name: value.numpy()
        for k, pair in bank.items()
        for name, value in zip(("x", "y"), pair, strict=True)
    }
    np.savez(out / "cases.npz", **arrays)
    exports = {arm: {} for arm in EXPORT}
    summary = []
    for r in packed["runs"]:
        a, cfg = r["arm"], r["config"]
        task, seed = cfg["task"], cfg["seed"]
        x, y = bank[task]
        f = base / "runs" / study / r["key"] / a / "weights.pt"
        assert file_hash(f) == r["files"]["weights.pt"]
        net = module.model(a, cfg).eval()
        weights = torch.load(f, map_location="cpu", weights_only=True)
        net.load_state_dict(weights)
        if a in exports:
            exports[a].update({f"{task}_{seed}__{k}": v.numpy() for k, v in weights.items()})
        outputs = dict(fp32=net(x).numpy(), fp64=net.double()(x.double()).numpy())
        raw = out / f"{task}_{seed}_{a}.npz"
        np.savez(raw, **outputs)
        with np.load(raw) as sample:
            result = score(x, y.numpy(), dict(sample))
        summary.append(
            dict(arm=a, task=task, seed=seed, weights=file_hash(f), sha256=file_hash(raw), **result)
        )
        print(utc(), task, seed, a, result["fp32"]["exact"], flush=True)
    assert len(summary) == (240 if study == "cells" else 224)
    digests = {}
    for arm, data in exports.items():
        if data:
            file = out / (arm + ".npz")
            np.savez_compressed(file, **data)
            digests[arm] = file_hash(file)
    write_json(
        out / "report.json",
        dict(
            ledger=file_hash(path),
            cases=file_hash(out / "cases.npz"),
            exports=digests,
            records=summary,
            sources={
                p: file_hash(ROOT / p)
                for p in ("scripts/word_probes.py", "scripts/witnesses.py", "notes/word_probes.md")
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("study", choices=("cells", "composition"))
    configure()
    run(**vars(p.parse_args()))
