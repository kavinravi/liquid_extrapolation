"""Check all logged files, recompute scores, and export per-fit records without the large arrays."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from src.pilot import ROOT
from study.run import file_hash, groups


def verify_sources(hashes, config):
    for name, sha in hashes.items():
        path = config if name == "config" else ROOT / name
        if file_hash(path) != sha:
            previous = {
                "extension/run.py": ("run-v1.py.txt", "run-v2.py.txt"),
                "study/models.py": ("models-v1.py.txt",),
            }
            versions = ROOT / "results/study/versions"
            if not any(
                (versions / v).is_file() and file_hash(versions / v) == sha
                for v in previous.get(name, ())
            ):
                raise ValueError(f"Source mismatch {name}")


def verify_predictions(folder, targets):
    scores = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as outputs:
        assert set(outputs.files) == set(targets) | {
            k + "_path" for k, v in targets.items() if v.ndim == 3
        }
        for name, y in targets.items():
            logits = outputs[name].astype(np.float64)
            assert np.isfinite(logits).all()
            if y.ndim == 2:
                assert logits.shape[:2] == y.shape
                ok = logits.argmax(-1) == y
                scores[name] = dict(final=ok[:, -1].mean(), all=ok.mean())
            else:
                path = outputs[name + "_path"].astype(np.float64)
                assert logits.shape == path.shape == y.shape and np.isfinite(path).all()
                sq = (path - y) ** 2
                scores[name] = dict(
                    one=np.sqrt(((logits - y) ** 2).mean()),
                    rollout=np.sqrt(sq.mean()),
                    terminal=np.sqrt(sq[:, -1].mean()),
                    peak=np.abs(path).max(),
                )
        if "len64_g40_flip" in targets:
            a, b = "len64_g40", "len64_g40_flip"
            pa, pb = [outputs[k][:, -1].argmax(-1) for k in (a, b)]
            scores["paired"] = dict(
                both=((pa == targets[a][:, -1]) & (pb == targets[b][:, -1])).mean(),
                flip=(pa != pb).mean(),
            )
        if "id" in targets and targets["id"].ndim == 2:
            logits = outputs["id"].astype(np.float64)
            actual = np.take_along_axis(logits, targets["id"][..., None], -1)[..., 0]
            return scores, float((np.logaddexp.reduce(logits, axis=-1) - actual).mean())
    return scores, None


def verify_log(folder, record):
    cfg = record["config"]
    with np.load(folder / "training.npz", allow_pickle=False) as log:
        tokens = log["token_loss"]
        assert tokens.shape[:2] == (cfg["steps"], cfg["batch_size"])
        assert tokens.size == record["tokens"] and np.isfinite(tokens).all()
        assert all(len(log[k]) == cfg["steps"] and np.isfinite(log[k]).all() for k in log.files)
        np.testing.assert_allclose(
            tokens.mean((1, 2), dtype=np.float64), log["mean"], atol=1e-12, rtol=1e-12
        )
        assert (log["grad_norm"] > cfg["clip"]).sum() == record["clips"]
        assert log["mean"][-1] == record["last_loss"]
        assert np.all(np.diff(log["host_s"]) >= 0)
        return log["mean"].reshape(4, -1).mean(1).tolist()


def verify_data(root, data, checked):
    targets = {}
    for name, item in data.items():
        k = item["key"]
        path = root / "data" / (k + ".npz")
        if k not in checked:
            assert file_hash(path) == item["sha256"]
            with np.load(path, allow_pickle=False) as arrays:
                x, y = arrays["x"], arrays["y"]
                assert list(x.shape) == item["shape"] and x.shape[:2] == y.shape[:2]
                assert np.isfinite(x).all() and np.isfinite(y).all()
                h = hashlib.sha256()
                for a in (x, y):
                    h.update(f"(torch.Size({list(a.shape)}), torch.{a.dtype})".encode())
                    h.update(np.ascontiguousarray(a))
                assert h.hexdigest() == k, k
            checked[k] = item
        assert checked[k] == item
        if name != "train":
            with np.load(path, allow_pickle=False) as a:
                targets[name] = a["y"]
    return targets


def audit(config, base):
    plan = json.loads(config.read_text())
    root = base / plan["study"]
    expected = {f"{key}/{a}": cfg for _, key, cfg, arms in groups(plan) for a in arms}
    files = sorted([*root.rglob("record.json"), *root.rglob("error.json")])
    assert len(files) == len(expected)
    assert {str(p.parent.relative_to(root)) for p in files} == set(expected)
    hashes, checked, targets, records, envs = {}, {}, {}, [], {}
    pair, last_key = {}, None
    for file in files:
        folder = file.parent
        record = json.loads(file.read_text())
        key = record["key"]
        trial = key + "/" + record["arm"]
        assert trial == str(folder.relative_to(root)) and record["config"] == expected[trial]
        assert record["study"] == plan["study"]
        if not hashes:
            hashes = record["hashes"]
            verify_sources(hashes, config)
        assert record.pop("hashes") == hashes
        env = record.pop("device")
        shard = str(env["shard"])
        if "continuation_sha256" in record:
            assert plan["study"] == "structured"
            assert file_hash(ROOT / "scripts/continue_grid.py") == record["continuation_sha256"]
            shard += "-resumed"
        envs.setdefault(shard, env)
        assert envs[shard] == env
        record["shard"] = shard
        if last_key != key:
            pair = record["data"]
            targets = verify_data(root, pair, checked)
            last_key = key
        assert record["data"] == pair
        record["data"] = {n: d["key"] for n, d in pair.items()}
        record["record_sha256"] = file_hash(file)
        if file.name == "error.json":
            from scripts.continue_grid import numerical

            assert plan["study"] == "structured" and numerical(record["error"])
            assert {p.name for p in folder.iterdir()} == {"error.json"}
            records.append(record)
            continue
        assert set(record["files"]) == {"training.npz", "weights.pt", "predictions.npz"}
        for name, h in record["files"].items():
            assert file_hash(folder / name) == h
        record["loss_by_quarter"] = verify_log(folder, record)
        if "experiment" in plan:
            from extension.run import study_module

            with np.load(folder / "predictions.npz", allow_pickle=False) as outputs:
                assert set(outputs.files) == set(targets)
                predictions = dict(outputs)
                assert all(np.isfinite(output).all() for output in predictions.values())
                scores = study_module(plan).summarize(predictions, targets)
        else:
            scores, record["id_ce"] = verify_predictions(folder, targets)
        assert scores.keys() == record["metrics"].keys()
        for name, vals in scores.items():
            assert vals.keys() == record["metrics"][name].keys()
            for k, v in vals.items():
                np.testing.assert_allclose(v, record["metrics"][name][k], rtol=1e-10, atol=1e-12)
        records.append(record)
    return dict(study=plan["study"], hashes=hashes, data=checked, devices=envs, runs=records)


def save(records, out):
    payload = json.dumps(records, allow_nan=False, separators=(",", ":")).encode()
    out.write_bytes(lzma.compress(payload))
    failed = sum("error" in r for r in records["runs"])
    print(
        len(records["runs"]),
        "verified trials,",
        failed,
        "failures,",
        len(records["data"]),
        "datasets",
    )
    print(file_hash(out), out.stat().st_size, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save(audit(args.config, args.base), args.out)
