"""Construct all short two-center codes and check their forward and rounding errors."""

from collections import Counter

from mpmath import mp
import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def equations(bits, p, q):
    """Two interleaved equations per cycle, with q[0] and p[-1] prescribed."""

    def angles(h, k):
        x = h - k + mp.mpf(".25")
        y = mp.sqrt(h - x * x)
        d = (h + k - mp.mpf(".25")) / (2 * y)
        return mp.atan2(-y, x), mp.atan2(-y, x - 0.5), d / h, -d / k, 1 / y

    f, left, diag, right = [], [], [], []
    slope = 5 * mp.pi
    a, _, da, _, u = angles(p[0], q[0])
    for i in range(len(bits) - 1):
        b, c, db, dc, v = angles(p[i], q[i + 1])
        an, d, dan, dd, t = angles(p[i + 1], q[i + 1])
        f.extend(
            (
                slope * p[i] - (3 + 4 * bits[i]) * mp.pi / 2 + a - b,
                slope * q[i + 1] - 3 * mp.pi / 2 + c - d,
            )
        )
        left.extend((-u, v))
        diag.extend((slope + da - db, slope + dc - dd))
        right.extend((v, -t))
        a, da, u = an, dan, t
    return f, left, diag, right


def solve(bits):
    centers = [mp.mpf(3 + 4 * b) / 10 for b in bits]
    p = centers.copy()
    q = [mp.mpf(".25")] + [mp.mpf(".30")] * (len(bits) - 1)
    for it in range(12):
        f, left, diag, right = equations(bits, p, q)
        residual = max(map(abs, f), default=mp.zero)
        if residual < mp.eps**0.75:
            return p, q, residual, it
        for j in range(1, len(f)):
            r = left[j] / diag[j - 1]
            diag[j] -= r * right[j - 1]
            f[j] -= r * f[j - 1]
        f[-1] /= diag[-1]
        for j in range(len(f) - 2, -1, -1):
            f[j] = (f[j] - right[j] * f[j + 1]) / diag[j]
        for j in range(len(p) - 1):
            p[j] -= f[2 * j]
            q[j + 1] -= f[2 * j + 1]
            require(
                abs(p[j] - centers[j]) <= 0.03 and abs(q[j + 1] - 0.30) <= 0.08,
                "Exited code rectangle",
            )
    raise ValueError("Unresolved equation residual")


def exact(start, n):
    z = mp.mpc(0)
    result = []
    for u, h in [(0.5, start)] + [(0, 10), (0.5, 10)] * (n - 1):
        e = z - u
        z = u + e * mp.exp(mp.j * h * mp.pi * (1 + 2 * abs(e) ** 2) / 4)
        if u:
            result.append(z.real)
    return result


def forward(starts, n, dtype, parts):
    x = np.zeros(len(starts), dtype=dtype)
    y = x.copy()
    path = []
    for u, h, count in [(0.5, np.asarray(starts, dtype=dtype), 1)] + [
        (0, 10 / parts, parts),
        (0.5, 10 / parts, parts),
    ] * (n - 1):
        for _ in range(count):
            dx = x - u
            theta = (1 + 2 * (dx**2 + y**2)) * dtype(np.pi / 4) * h
            a, b = np.cos(theta), np.sin(theta)
            x, y = u + a * dx - b * y, b * dx + a * y
        if u:
            path.append(x)
    require(x.dtype == y.dtype == dtype and np.isfinite(x).all(), "Changed precision or overflow")
    return np.stack(path, 1)


def collisions(codes, bits):
    counts = Counter(codes)
    positives = Counter(c for c, b in zip(codes, bits, strict=True) if b)
    errors = sum(min(positives[c], n - positives[c]) for c, n in counts.items())
    return dict(
        unique=len(counts),
        collisions=sum(n > 1 for n in counts.values()),
        minimum_error=errors / len(bits),
    )


def build(n):
    bits = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    data, words, codes = [], [], []
    for i, row in enumerate(bits.tolist()):
        p, q, residual, it = solve(row)
        s = mp.acos(1 - 2 * p[0]) / (3 * mp.pi / 8)
        truth = [h - k + 0.25 for h, k in zip(p, q, strict=True)]
        gap = max(abs(a - b) for a, b in zip(exact(s, n), truth, strict=True))
        require(gap < mp.mpf("1e-30"), "Forward integration missed")
        require(
            all(x >= 0.54 if b else x <= 0.36 for x, b in zip(truth, row, strict=True)), "Bit error"
        )
        for dtype in (np.float32, np.float64):
            rounded = dtype(float(s))
            require(abs(float(rounded) - s) < float(np.spacing(rounded)) / 2, "Duration rounding")
        data.append(
            dict(
                p=p,
                q=q,
                truth=truth,
                rounded32=exact(float(np.float32(float(s))), n),
                rounded64=exact(float(s), n),
            )
        )
        words.append(
            dict(
                n=n,
                word=format(i, "0" + str(n) + "b"),
                start=s,
                residual=residual,
                iterations=it,
                max_gap=gap,
                last=truth[-1],
            )
        )
        codes.append([int(mp.nint(mp.ldexp(s, b))) for b in range(1, 97)])
        if i % 2:
            diff = abs(s - words[i - 1]["start"])
            require(0 < diff <= mp.mpf(10) ** (1 - n), "Wrong pair distance")
            words[i]["pair_gap"] = words[i - 1]["pair_gap"] = diff
    arrays = {k: np.asarray([[str(v) for v in r[k]] for r in data]) for k in data[0]}
    target = arrays["truth"].astype(float)
    paths = {k: arrays[k].astype(float) for k in ("rounded32", "rounded64")}
    for name, dtype in (("single", np.float32), ("double", np.float64)):
        for parts in (1, 10):
            key = f"{name}_{parts}"
            paths[key] = arrays[key] = forward([float(r["start"]) for r in words], n, dtype, parts)
    scores = []
    for k, path in paths.items():
        delta = path[:, -1].astype(float) - target[:, -1]
        errors = (path[:, -1] > 0.45) != bits[:, -1]
        scores.append(
            dict(
                n=n,
                mode=k,
                rmse=np.mean(delta**2) ** 0.5,
                max_abs=abs(delta).max(),
                bit_error=errors.mean(),
            )
        )
        for j, r in enumerate(words):
            r[k] = float(path[j, -1])
    code_rows = [
        dict(n=n, b=b, **collisions(c, bits[:, -1]))
        for b, c in enumerate(zip(*codes, strict=True), 1)
    ]
    arrays["codes"] = np.array(codes, dtype="S32")
    require(
        arrays["codes"].shape == (2**n, 96) and max(max(r) for r in codes) < 10**32,
        "Code storage",
    )
    return words, scores, code_rows, arrays


def main():
    folder = OUT / "linked"
    raw = ROOT / "results/local/linked/raw"
    raw.mkdir(parents=True)
    folder.mkdir()
    files = {}
    tables = {"words": [], "scores": [], "codes": []}
    with mp.workdps(100):
        for n in range(1, 11):
            words, scores, codes, data = build(n)
            for key, group in zip(tables, (words, scores, codes), strict=True):
                tables[key].extend(group)
            path = raw / f"n{n}.npz"
            np.savez_compressed(path, **data)
            files["raw/" + path.name] = file_hash(path)
            print(n, len(words), float(max(r["max_gap"] for r in words)), flush=True)
        for name, items in tables.items():
            path = folder / (name + ".csv")
            write_csv(path, items)
            files[path.name] = file_hash(path)
    sources = {p: file_hash(ROOT / p) for p in ["scripts/linked.py", "notes/linked_test.md"]}
    write_json(folder / "manifest.json", dict(files=files, sources=sources, precision=100))


if __name__ == "__main__":
    main()
