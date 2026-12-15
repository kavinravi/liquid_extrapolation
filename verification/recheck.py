"""Rebuild the numerical proof record from the actual balls and fitted float32 parameters."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from extension.composition import model
from scripts.closures import arrays, digest, select
from study.run import configure, write_json
from .cover import BASE, verify
from .real import Enclosure


@torch.inference_mode()
def pytorch(weights, enc, centers, task):
    net = model("point_cfc", dict(task=task, width=64))
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    net.double().eval()
    n = enc.n
    eye = torch.eye(n + 3, dtype=torch.float64)
    z = net.embed(eye)
    z = z + net.first(z)
    u = net.norm(z)
    np.testing.assert_allclose(enc.z, z.numpy(), rtol=0, atol=1e-12)
    pre = net.cell.backbone(torch.cat((u, torch.zeros_like(u)), dim=1))
    np.testing.assert_allclose(enc.offset, pre.numpy(), rtol=0, atol=1e-12)
    delta = 0.0
    for i in range(0, len(centers), 128):
        x = np.repeat(centers[i : i + 128], 3, axis=0)
        tokens = np.arange(len(x)) % 3 + n
        a = net.cell.backbone(torch.cat((u[tokens], torch.from_numpy(x)), 1))
        p, q, s, b = net.cell.heads(torch.nn.functional.silu(a)).chunk(4, 1)
        g = (0.24 * s + b).sigmoid()
        y = (1 - g) * p.tanh() + g * q.tanh()
        proposal = enc.linearize(x, tokens)[0]
        delta = max(delta, float(np.abs(y.numpy() - proposal).max()))
        result = net.head(z[tokens] + y).numpy().argmax(1)
        margins = enc.margin(proposal, tokens, result, np.zeros(len(x)))
        assert (margins > 0).all()
    assert delta < 1e-10
    return delta


def recheck():
    private = BASE / "private"
    weights = private / "cfccheckpoints.npz"
    source = json.loads((BASE / "certificates.json").read_text())
    rows = []
    files = sorted(Path("verification").glob("*.py"))
    hashes = {str(p): digest(p) for p in files}
    for src, key, n in select(source["results"]):
        start = time.monotonic()
        history = []
        for folder in (private / "covers", private / "cover_prefix"):
            report = folder / (key + ".json")
            if not report.is_file():
                continue
            record = json.loads(report.read_text())
            assert record["weights"] == digest(weights) and record["source"] == src["source"]
            history.extend(record["attempts"])
            if "checked" in record:
                break
        assert "checked" in record and record["key"] == key
        path = folder / (key + ".npz")
        assert digest(path) == record["sha256"]
        with np.load(weights) as archive, np.load(path) as data:
            params = arrays(archive, key)
            enc = Enclosure(params)
            assert enc.n == n
            cover = dict(data)
            delta = pytorch(params, enc, cover["centers"], src["task"])
            info = verify(enc, cover, check_shapes=True)
            for field in ("balls", "checked", "max_depth", "leaves"):
                assert info[field] == record["checked"][field]
        rows.append(
            dict(
                task=src["task"],
                seed=src["seed"],
                source=src["source"],
                file=str(path.relative_to(BASE)),
                sha256=digest(path),
                prefix=int(cover.get("prefix", 0)),
                attempts=history,
                pytorch_max_delta=delta,
                elapsed=time.monotonic() - start,
                **info,
            )
        )
        print(key, info, delta, flush=True)
    assert len(rows) == 16
    write_json(
        BASE / "continuous.json",
        dict(
            rows=rows,
            hashes=hashes,
            weights=digest(weights),
            parent=digest(BASE / "certificates.json"),
            numpy=np.__version__,
        ),
    )
    print("ALL", len(rows), sum(a["checked"] for a in rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    configure()
    recheck()
