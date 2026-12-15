"""Terminal binary filtering. Compare values, gradients, timing and memory on one shard."""

import argparse
import json
import math
import os
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch

from harness.plan import source_hashes
from harness.storage import require
from scripts.compare import write_csv
from src.pilot import environment, sync
from study.run import configure, file_hash, resource_check, utc, write_json

LAWS = ((1, 1), (2, 8), (4, 4), (8, 2), (3, 64), (3, 512))
TYPES = {"f32": torch.float32, "f64": torch.float64, "bf16": torch.bfloat16}
LENGTHS = (16, 256, 4096, 65536)
SOURCES = ["notes/filter_cost.md", "scripts/filter_cost.py"]


def methods(n, q, bits):
    yield from (("tree", 1), ("plain", 1), ("linear", 1), ("bounded", 1))
    if n <= 256 or (bits == "f32" and n <= 4096):
        yield "serial", 1
    for b in (4, 32, 256):
        if n // b >= 2 and q * b / n < 3:
            yield "sums", b
            yield "quadratic", b


def reference(x, k, g, sign):
    n, batch = x.shape
    a, b = math.exp(-k / n), g / math.sqrt(n)
    h = np.empty((n + 1, batch), dtype=float)
    h[0] = 0
    for i, r in enumerate(x.astype(float)):
        h[i + 1] = np.tanh(np.arctanh(a * h[i]) + b * r)
    end = h[-1]
    loss = (end - sign) ** 2
    y = a * h[1:-1]
    factors = a * (1 - h[1:-1] ** 2) / (1 - y * y)
    adj = np.empty_like(h[1:])
    adj[-1] = 2 * (end - sign) * (1 - end**2) / batch
    adj[:-1] = adj[-1] * np.cumprod(factors[::-1], axis=0)[::-1]
    grad_x = b * adj
    grad_k = -k / n * np.sum(adj[1:] * y / (1 - y * y))
    grad_g = np.sum(grad_x * x)
    return dict(out=end, loss=loss, gx=grad_x.T, params=np.array([grad_k, grad_g]))


def tree(a, b, c, d, normalize):
    # Rows are incoming signs, columns outgoing. Products compose in time order.
    while a.shape[-1] > 1:
        u, v = a[..., ::2], a[..., 1::2]
        w, z = b[..., ::2], b[..., 1::2]
        j, k = c[..., ::2], c[..., 1::2]
        lft, r = d[..., ::2], d[..., 1::2]
        a, b, c, d = u * v + w * k, u * z + w * r, j * v + lft * k, j * z + lft * r
        if normalize:
            total = (a + b) + (c + d)
            a, b, c, d = a / total, b / total, c / total, d / total
    low, high = (a + c).squeeze(-1), (b + d).squeeze(-1)
    return (high - low) / (high + low)


def block(x, k, g, b, correct):
    m = x.shape[1] // b
    rate = k / m
    t = torch.arange(1, b + 1, device=x.device, dtype=x.dtype) / b
    left, right = ((rate * s).sinh() / rate.sinh() for s in (1 - t, t))
    data = x.reshape(len(x), m, b)
    y, z = ((data * w).sum(-1) / math.sqrt(b) for w in (left, right))
    alpha = g / math.sqrt(m)
    cross = (left * right).mean() * alpha**2
    off = -0.5 * (-rate).expm1()
    diff = off * (cross * 2).exp()
    if correct:
        # K/B is a centered product of suffix sums. Only the two weight vectors enter.
        gram = (left**2).mean(), (left * right).mean(), (right**2).mean()
        ga, gb, gc = gram
        inv = 1 / (ga * gc - gb * gb)
        left_coef, right_coef = (gc * y - gb * z) * inv, (ga * z - gb * y) * inv
        triangle = (t[None, :] >= t[:, None]).to(x.dtype) / b
        p, s = (triangle @ w for w in (left, right))
        p, s = p - p.mean(), s - s.mean()
        f, e, h = 4 * (p * p).mean(), 4 * (p * s).mean(), 4 * (s * s).mean()
        trace = (gc * f - 2 * gb * e + ga * h) * inv
        xi = (
            f * left_coef * left_coef
            + 2 * e * left_coef * right_coef
            + h * right_coef * right_coef
            - trace
        )
        diff = diff * (1 + 0.5 * alpha**2 * xi)
    a = alpha * (y + z)
    c = alpha * (y - z)
    shift = torch.maximum(a.abs(), c.abs())
    diag = 1 - off
    return tree(
        diag * (-a - shift).exp(),
        diff * (-c - shift).exp(),
        diff * (c - shift).exp(),
        diag * (a - shift).exp(),
        True,
    )


def prediction(x, params, mode, b):
    n = x.shape[1]
    require(
        n >= 2 and n & (n - 1) == 0 and b <= n // 2 and b > 0 and n % b == 0,
        "Expected dyadic sizes",
    )
    k, g = params.exp().unbind()
    if mode in ("sums", "quadratic"):
        return block(x, k, g, b, mode == "quadratic")
    val = (g / math.sqrt(n)) * x
    if mode in ("tree", "plain"):
        off = -0.5 * (-k / n).expm1()
        shift = val.abs() if mode == "tree" else 0
        neg, pos = (-val - shift).exp(), (val - shift).exp()
        return tree((1 - off) * neg, off * pos, off * neg, (1 - off) * pos, mode == "tree")
    a = (-k / n).exp()
    if mode == "serial":
        h = torch.zeros_like(x[:, 0])
        for u in val.unbind(1):
            h = (torch.atanh(a * h) + u).tanh()
        return h
    require(mode in ("bounded", "linear"), "Unknown recurrence")
    if mode == "bounded":
        val = val.tanh()
        a = a * (1 - val.abs())
    else:
        a = a.expand_as(val)
    while val.shape[-1] > 1:
        val = val[..., 1::2] + a[..., 1::2] * val[..., ::2]
        a = a[..., 1::2] * a[..., ::2]
    return (val if mode == "bounded" else val.tanh()).squeeze(-1)


def arrays(output, loss, x, params):
    result = dict(out=output, loss=loss)
    if x.grad is not None:
        result.update(gx=x.grad, params=params.grad)
    return {
        k: v.detach().cpu().numpy()
        if v.dtype != torch.bfloat16
        else v.detach().float().cpu().numpy()
        for k, v in result.items()
    }


def report(raw, ref):
    finite = all(np.isfinite(v).all() for v in raw.values())
    row = dict(
        finite=finite,
        out_finite=np.isfinite(raw["out"]).sum(),
        input_grad_finite=np.isfinite(raw["gx"]).sum(),
        loss=raw["loss"].mean(dtype=float),
    )
    for k, title in (("out", "error"), ("gx", "input"), ("params", "parameters")):
        diff = raw[k].astype(float) - ref[k]
        base = np.linalg.norm(ref[k])
        if np.isfinite(diff).all():
            row[title + "_maximum"] = np.max(np.abs(diff))
            row[title + "_rmse"] = np.sqrt(np.mean(diff**2))
            row[title + "_relative"] = np.linalg.norm(diff) / base if base else None
        row[title + "_base"] = base
    return row


def measure(x, params, target, mode, b, device, check):
    count = 2 if check else 4 if (mode == "serial" and x.shape[1] == 4096) else 7
    skip = 1 if count <= 4 else 2
    samples = {}
    row = {}
    for grad in (False, True):
        name = "backward" if grad else "forward"
        times = []
        peaks = []
        for j in range(count):
            params.grad = x.grad = None
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            start = time.perf_counter()
            with torch.set_grad_enabled(grad):
                output = prediction(x, params, mode, b)
                loss = (output - target) ** 2
                if grad:
                    loss.mean().backward()
            sync(device)
            elapsed = 1000 * (time.perf_counter() - start)
            times.append(elapsed)
            if device == "cuda":
                peaks.append(torch.cuda.max_memory_allocated())
            values = arrays(output, loss, x, params)
            for key, v in values.items():
                if key in samples:
                    require(
                        np.array_equal(samples[key], v, equal_nan=True),
                        f"Nonrepeatable {mode} {key}",
                    )
                else:
                    samples[key] = v
            del output, loss, values
        row[name + "_ms"] = float(np.median(times[skip:]))
        row[name + "_peak"] = max(peaks) if peaks else None
        row.update({f"{name}_ms_{j}": v for j, v in enumerate(times)})
        row.update({f"{name}_bytes_{j}": v for j, v in enumerate(peaks)})
    return samples, row


def draws(seed, n, batch):
    rng = np.random.default_rng([seed, n])
    return dict(z=rng.standard_normal((n, batch)), u=rng.random((n, batch)))


def expected(check):
    return [
        (k, q, n, bits)
        for k, q in (LAWS[:2] if check else LAWS)
        for n in ((16, 256) if check else LENGTHS)
        for bits in TYPES
    ]


def run(out, shard, device):
    require(0 <= shard < 4, "Invalid shard")
    configure()
    check = device == "cpu"
    if not check:
        require(
            socket.gethostname().split(".")[0] == "fowler-lpw-ml-2"
            and os.getenv("CUDA_VISIBLE_DEVICES") == str(shard),
            "Unexpected location",
        )
        require("RTX PRO 6000 Blackwell" in torch.cuda.get_device_name(), "Incorrect GPU")
    folder = out / "raw" / f"shard{shard}"
    folder.mkdir(parents=True)
    raw = folder / "arrays"
    raw.mkdir(parents=True)
    resource_check(device, out)
    env = environment(device)
    env.update(precision=list(TYPES), host=socket.gethostname(), index=shard)
    seed = 26401 + shard
    rng = random.Random(seed)
    rows = []
    files = {}

    def save(name, data):
        path = raw / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, **data)
        files[str(path.relative_to(out))] = file_hash(path)

    jobs = list(dict.fromkeys((k, q, n) for k, q, n, _ in expected(check)))
    rng.shuffle(jobs)
    done = set()
    for i, (k, q, n) in enumerate(jobs):
        resource_check(device, out)
        print(i + 1, len(jobs), seed, k, q, n, utc(), flush=True)
        data = draws(seed, n, 8 if check else 32)
        if n not in done:
            save(str(n), data)
            done.add(n)
        change = data["u"] < -0.5 * np.expm1(-k / n)
        change[0] = data["u"][0] < 0.5
        sign = np.cumprod(1 - 2 * change, axis=0, dtype=np.int8)
        readings = (data["z"] + math.sqrt(q / n) * sign).astype(np.float32)
        ref = reference(readings, k, math.sqrt(q), sign[-1])
        require(all(np.isfinite(v).all() for v in ref.values()), "Invalid reference")
        stem = f"{n}_{k}_{q}"
        save(stem, dict(x=readings, sign=sign, **ref))
        for bits in rng.sample(list(TYPES), len(TYPES)):
            resource_check(device, out)
            dtype = TYPES[bits]
            x = torch.tensor(readings.T.copy(), device=device, dtype=dtype, requires_grad=True)
            params = torch.tensor(
                [math.log(k), 0.5 * math.log(q)], device=device, dtype=dtype, requires_grad=True
            )
            target = torch.tensor(sign[-1], device=device, dtype=dtype)
            arrays = {}
            group = list(methods(n, q, bits))
            for mode, b in rng.sample(group, len(group)):
                values, timing = measure(x, params, target, mode, b, device, check)
                rec = report(values, ref)
                if bits == "f64" and mode in ("serial", "tree"):
                    require(
                        rec["finite"] and rec["error_maximum"] < 1e-9, "Double precision identity"
                    )
                rows.append(
                    dict(
                        seed=seed,
                        k=k,
                        q=q,
                        n=n,
                        batch=len(x),
                        bits=bits,
                        mode=mode,
                        block=b,
                        **rec,
                        **timing,
                    )
                )
                arrays.update({f"{mode}_{b}_{key}": v for key, v in values.items()})
            save(stem + "_" + bits, arrays)
            del arrays, x, params, target
    write_csv(folder / "scores.csv", rows)
    files[str((folder / "scores.csv").relative_to(out))] = file_hash(folder / "scores.csv")
    write_json(
        folder / "manifest.json",
        dict(
            hardware=env,
            seed=seed,
            files=files,
            ended=utc(),
            sources=source_hashes(dict(extra_sources=SOURCES, models={})),
        ),
    )
    print(
        len(rows),
        "measurements",
        sum(not x["finite"] for x in rows),
        "nonfinite",
        utc(),
        flush=True,
    )


def merge(out, check):
    import csv

    records = []
    files = {}
    hardware = []
    sources = source_hashes(dict(extra_sources=SOURCES, models={}))
    for shard in range(1 if check else 4):
        seed = 26401 + shard
        folder = out / "raw" / f"shard{shard}"
        info = json.loads((folder / "manifest.json").read_text())
        require(
            info["seed"] == seed
            and info["sources"] == sources
            and info["hardware"]["index"] == shard
            and info["hardware"]["device"] == ("cpu" if check else "cuda"),
            "Configuration mismatch",
        )
        hardware.append(info["hardware"] | dict(ended=info["ended"]))
        expected_files = {str(p.relative_to(out)) for p in (folder / "arrays").glob("*.npz")} | {
            "raw/" + folder.name + "/scores.csv"
        }
        require(
            set(info["files"]) == expected_files
            and all(file_hash(out / name) == v for name, v in info["files"].items()),
            "Corrupt shard",
        )
        files.update(info["files"])
        files["raw/" + folder.name + "/manifest.json"] = file_hash(folder / "manifest.json")
        with (folder / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = sorted(
            (
                int(r["seed"]),
                int(r["k"]),
                int(r["q"]),
                int(r["n"]),
                r["bits"],
                r["mode"],
                int(r["block"]),
            )
            for r in rows
        )
        expected_rows = sorted(
            (seed, k, q, n, bits, method, b)
            for k, q, n, bits in expected(check)
            for method, b in methods(n, q, bits)
        )
        require(keys == expected_rows, "Missing configurations")
        records.extend(rows)
    require(
        not (out / "manifest.json").exists() and not (out / "scores.csv").exists(),
        "Result already exists",
    )
    write_csv(out / "scores.csv", records)
    files["scores.csv"] = file_hash(out / "scores.csv")
    write_json(
        out / "manifest.json", dict(hardware=hardware, ended=utc(), sources=sources, files=files)
    )
    print("verified", len(records), len(files), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    if args.shard is None:
        merge(args.out, args.device == "cpu")
    else:
        run(args.out, args.shard, args.device)
