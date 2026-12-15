"""Export and independently validate the focal finite-state machines."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from scripts.certcheck import check_graph, check_network


def arrays(package, key):
    prefix = key + "__"
    return {name[len(prefix) :]: package[name] for name in package.files if name.startswith(prefix)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(rows):
    selected = [r for r in rows if r["m"] == 8 and r["arm"] == "point_cfc"]
    expected = {
        (t, s)
        for t in ("dihedral", "permutation")
        for s in (401, 419, 443, 463, 487, 509, 541, 563)
    }
    assert len(selected) == len(expected) and {(r["task"], r["seed"]) for r in selected} == expected
    for r in selected:
        assert r["status"] == "closed"
        yield r, f"{r['task']}_{r['seed']}", 4 if r["task"] == "dihedral" else 5


def export(base, graphs, dest):
    import torch

    report = json.loads((graphs / "certificates.json").read_text())
    tables = {}
    weights = {}
    for r, key, n in select(report["results"]):
        graphfile = graphs / r["file"]
        source = base / "base" / r["task"] / str(r["seed"]) / r["arm"] / "weights.pt"
        assert digest(source) == r["source"] and digest(graphfile) == r["sha256"]
        with np.load(graphfile, allow_pickle=False) as graph:
            assert check_graph(graph, n) == r["states"]
            tables.update({key + "__" + k: v for k, v in graph.items()})
        blob = torch.load(source, map_location="cpu", weights_only=True)
        weights.update({key + "__" + k: v.numpy() for k, v in blob.items()})
    np.savez_compressed(dest / "closures.npz", **tables)
    np.savez_compressed(dest / "cfccheckpoints.npz", **weights)
    print("Exported", len(tables), "arrays for the 16 machines")


def verify(base, weights_path=None):
    report = json.loads((base / "certificates.json").read_text())
    assert report["ledger"] == digest(base / "composition.json.xz")
    ledger = json.loads(lzma.decompress((base / "composition.json.xz").read_bytes()))
    identities = {
        (r["config"]["task"], r["config"]["seed"], r["arm"]): r["files"]["weights.pt"]
        for r in ledger["runs"]
    }
    for source, expected in report["scripts"].items():
        assert digest(Path(__file__).resolve().parents[1] / source) == expected
    total = transitions = 0
    with np.load(base / "closures.npz", allow_pickle=False) as tables:
        models = np.load(weights_path, allow_pickle=False) if weights_path else None
        for r, key, n in select(report["results"]):
            assert identities[(r["task"], r["seed"], r["arm"])] == r["source"]
            graph = arrays(tables, key)
            count = check_graph(graph, n)
            assert count == r["states"] and count * 3 + n == r["checked"]
            if models:
                weights = {k: v.astype(np.float64) for k, v in arrays(models, key).items()}
                check_network(graph, weights, r["arm"], n, r["m"])
            total += count
            transitions += count * 3 + n
        if models:
            models.close()
    print(
        "16 closed graphs,",
        total,
        "reachable pairs,",
        transitions,
        "edges including initialization",
    )
    if weights_path:
        print("Independent NumPy replay agreed on all transitions and outputs.")
    return total, transitions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("results/study"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--export", nargs=2, type=Path, metavar=("RUNS", "GRAPHS"))
    cfg = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run Python without -O to check all assertions")
    if cfg.export:
        export(*cfg.export, cfg.base)
    else:
        verify(cfg.base, cfg.weights)
