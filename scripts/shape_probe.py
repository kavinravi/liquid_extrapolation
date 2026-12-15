"""Resolve class changes under prefix truncation recorded by the ml2 replay probes."""

import argparse
import json
import time
from pathlib import Path

import torch

from harness import build_model, get_task
from harness.storage import open_bank, require
from study.run import configure, file_hash, resource_check, write_json


@torch.inference_mode()
def prefix_test(model, x):
    whole = model(x)
    changes = []
    maxima = []
    for cut in sorted({1, x.size(1) // 2, x.size(1) - 1}):
        a, b = whole[:, :cut], model(x[:, :cut])
        maxima.append(float((a - b).abs().max()))
        for i, j in torch.nonzero(a.argmax(-1) != b.argmax(-1)).tolist():
            changes.append(
                dict(cut=cut, row=i, token=j, full=a[i, j].tolist(), prefix=b[i, j].tolist())
            )
    return dict(max_abs=max(maxima), changes=changes)


def run(root, destination, device):
    configure()
    resource_check(device, root)
    require(not destination.exists(), "Choose a fresh destination")
    results = []
    start = time.monotonic()
    for shard in range(4):
        source = root / f"recheck-{shard}.json"
        rows = json.loads(source.read_text())["records"]
        for row in rows:
            for split, scores in row["checks"].items():
                if not scores.get("prefix_flips"):
                    continue
                require(row["study"] == "composition", "Unexpected study")
                base = root / "runs" / row["study"]
                path = base / row["key"] / row["arm"]
                require(file_hash(path / "record.json") == row["record"], "Wrong trial")
                record = json.loads((path / "record.json").read_text())
                require(
                    file_hash(path / "weights.pt") == record["files"]["weights.pt"], "Wrong weights"
                )
                cfg = record["config"]
                task = get_task(cfg["task"])
                net = build_model(task, row["arm"], cfg["width"])
                net.load_state_dict(
                    torch.load(path / "weights.pt", weights_only=True, map_location="cpu")
                )
                net.eval()
                x, _ = open_bank(base, record["data"])[split]
                x = x[:4]
                native = prefix_test(net.to(device), x.to(device))
                precise = prefix_test(net.cpu().double(), x.double())
                results.append(
                    dict(
                        key=row["key"],
                        arm=row["arm"],
                        record=row["record"],
                        split=split,
                        original=scores,
                        native=native,
                        precise=precise,
                        parent=file_hash(source),
                    )
                )
    require(results, "No recorded changes")
    write_json(
        destination,
        dict(
            rows=results,
            device=device,
            script=file_hash(Path(__file__)),
            torch=str(torch.__version__),
            elapsed=time.monotonic() - start,
        ),
    )
    print([(r["key"], len(r["native"]["changes"]), len(r["precise"]["changes"])) for r in results])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    run(**vars(parser.parse_args()))
