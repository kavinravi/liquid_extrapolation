"""Integer costs, indistinguishable pairs and local conditioning on one short clock."""

from itertools import product
from math import cos, sin

import numpy as np
from scipy.linalg import block_diag, expm, logm

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from scripts.switch_cover import counts
from scripts.switch_orders import contains


def budgets(d, q, skew):
    cap = d - int(skew)
    full = q**cap
    prev, now, extra = 0, 1, 0
    for _ in range(cap):
        extra += now
        prev, now = now, now + (q - 1) * prev
    k = d // 2 - 1
    covers = sum(counts(q, k, False)[:cap])
    lower = max(d * cap, d * k + (d * q**k + covers - 1) // covers)
    drop = 1 + (q ** (cap - 1) - 1) // (q - 1)
    assert lower <= d * min(extra, drop)
    return dict(
        d=d,
        q=q,
        skew=skew,
        cap=cap,
        top=d * full,
        lower=d * full + lower,
        single=d * (full + drop),
        sparse=d * (full + extra),
        all=d * (q * full - 1) // (q - 1),
        overhead=extra / full,
    )


def plane(angle):
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s], [s, c]])


def admissible(steps, skew, limit):
    gen = logm(steps)
    assert np.isrealobj(gen)
    norm = np.linalg.norm(gen, 2, axis=(-2, -1)).max()
    sym = np.linalg.eigvalsh((gen + gen.swapaxes(-2, -1)) / 2)
    assert norm < limit and sym.max() < 1e-12 and (not skew or sym.min() > -1e-12)
    np.testing.assert_allclose(expm(gen), steps, rtol=0, atol=2e-13)
    return norm


def hidden_length(d, skew):
    """Change one column in a cyclic trajectory and realize it with a legal step."""
    cap = d - int(skew)
    g = np.full(d, 0.7 / np.sqrt(d))
    if skew:
        r = block_diag(*(plane(1.32 * (i + 1) / (d // 2)) for i in range(d // 2)))
        if d % 2:
            r = block_diag(r, 1.0)
    else:
        r = np.diag(np.linspace(0.28, 0.95, d))
    x = np.column_stack([np.linalg.matrix_power(r, j) @ g for j in range(cap + 1)])
    for j in range(cap + 1):
        if skew:
            normal = np.linalg.qr(np.delete(x, j, axis=1), mode="complete")[0][:, -1]
            flip = np.eye(d) - 2 * np.outer(normal, normal)
            step, start = flip @ r @ flip, flip @ g
        else:
            y = x.copy()
            y[0, j] += 0.005 * np.linalg.svd(x[:, :d], compute_uv=False)[-1]
            step = np.linalg.solve(y[:, :d].T, y[:, 1:].T).T
            start = y[:, 0]
        norm = admissible(np.stack((r, step)), skew, 1.5)
        assert np.linalg.norm(start) < 1
        pred = np.column_stack([np.linalg.matrix_power(step, i) @ start for i in range(cap + 1)])
        gaps = np.linalg.norm(pred - x, axis=0)
        other = np.delete(gaps, j).max()
        assert other < 2e-13 and gaps[j] > 1e-12
        yield dict(d=d, skew=skew, cap=cap, hidden=j, norm=norm, gap=gaps[j], elsewhere=other)


def hidden_pattern(pattern, skew):
    k = len(pattern)
    d = 2 * (k + 1)
    cap = d - int(skew)
    theta = 0.6 / cap
    path = np.tile(np.eye(k + 1), (3, 1, 1))
    for i, b in enumerate(pattern[::-1]):
        cols = path[b, :, i : i + 2]
        cols[:] = cols @ plane(0.4 / (k * cap))
    steps = np.kron(plane(theta), path)
    normal = np.kron(plane(theta * cap)[:, 1], np.eye(k + 1)[:, -1])
    flip = np.eye(d) - 2 * np.outer(normal, normal)
    pair = np.stack((steps, flip @ steps @ flip))
    norm = admissible(pair, skew, 1.1 / cap)
    v = np.tile(np.eye(d)[:, 0:1], (2, 1, 1))
    hidden = anchor = seen = largest = top = 0.0
    queries = 0
    for m in range(1, cap + 1):
        v = (pair @ v[:, None]).transpose(0, 2, 1, 3).reshape(2, d, -1)
        diff = v[0] - v[1]
        np.testing.assert_allclose(diff, np.outer(normal, normal @ diff), rtol=0, atol=1e-14)
        gap = np.linalg.norm(diff, axis=0)
        queries += len(gap)
        if m == cap:
            top = gap.max()
            continue
        visible = np.array([contains(w, pattern) for w in product(range(3), repeat=m)])
        hidden = max(hidden, gap[~visible].max(initial=0))
        anchor = max(anchor, gap[0])
        seen += int(visible.sum())
        if m == k:
            largest = gap[visible].item()
    assert max(hidden, top) < 1e-13 and largest > 1e-9
    if any(pattern):
        assert anchor < 1e-13
    return dict(
        d=d,
        skew=skew,
        pattern="".join("ABC"[b] for b in pattern),
        norm=norm,
        queries=queries,
        shorter_covered=int(seen),
        target_gap=largest,
        missing=hidden,
        anchor=anchor,
        top=top,
    )


def linearize(d, skew, rates):
    """Scaled derivatives in every free step and sensor direction around a chain."""
    cap = d - int(skew)
    r = np.tile(np.eye(d), (3, 1, 1))
    for i, t in enumerate(rates):
        if skew:
            cols = r[(i + 1) % 3, :, i : i + 2]
            cols[:] = cols @ plane(t)
        else:
            r[(i + 1) % 3, i + 1, i] = t
    if not skew:
        r *= np.exp(-0.5 / cap)
    admissible(r, skew, 1.4 / cap)
    scale = np.cumprod(np.r_[1.0, rates])
    basis = []
    for i, j in product(range(d), repeat=2):
        if skew and i >= j:
            continue
        col = np.zeros((d, d))
        col[j, i] = 1 / scale[i]
        basis.append(col - col.T if skew else col)
    n = len(basis)
    p = d + 3 * n
    dx = np.zeros((3, p, d, d))
    for b in range(3):
        dx[b, d + b * n : d + (b + 1) * n] = r[b] @ basis
    v = np.eye(d)[0:1] * 0.7
    jac = np.eye(d, p)[None]
    length = [np.zeros(1, dtype=int)]
    other = [np.zeros(1, dtype=int)]
    table = [jac]
    for _ in range(cap):
        jac = (r[:, None] @ jac + np.einsum("bpij,wj->bwip", dx, v)).reshape(-1, d, p)
        v = (v @ r.transpose(0, 2, 1)).reshape(-1, d)
        table.append(jac)
        length.append(np.full(len(v), len(length)))
        other.append((other[-1] + np.array([[0], [1], [1]])).ravel())
    return r, dx, np.concatenate(table), np.concatenate(length), np.concatenate(other)


def amplification(d, skew, label, rates):
    _, _, jac, length, other = linearize(d, skew, rates)
    p = jac.shape[-1]
    cap = length.max()
    ortho, upper = np.linalg.qr(jac.reshape(-1, p))
    assert np.min(np.abs(upper.diagonal())) > 1e-10

    def gain(keep):
        # Orthonormalizing the full response makes its norm the parameter norm.
        data = ortho[np.repeat(keep, d)]
        smallest = np.linalg.eigvalsh(data.T @ data)[0]
        assert smallest > 1e-10
        return 1 / np.sqrt(smallest)

    sparse = (length == cap) | (length + other < cap)
    assert d * sparse.sum() == budgets(d, 3, skew)["sparse"]
    row = dict(d=d, skew=skew, case=label, product=np.prod(rates), p=p, sparse=gain(sparse))
    for m in range(1, cap):
        row[f"omit_{m}"] = gain((length != m) | (other == 0))
    return row


if __name__ == "__main__":
    costs = [
        budgets(d, q, s)
        for d, q, s in product(
            (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128), (2, 3, 4, 6), (False, True)
        )
    ]
    lengths = [r for d, s in product(range(2, 8), (False, True)) for r in hidden_length(d, s)]
    pairs = [
        hidden_pattern(w, s)
        for k in (1, 2, 3)
        for w in product(range(3), repeat=k)
        for s in (False, True)
    ]
    linear = []
    for d, s in product(range(2, 8), (False, True)):
        t = 0.16 / (d - int(s))
        for label, rates in (
            ("even", np.full(d - 1, t)),
            ("unequal", np.geomspace(t, 1e-12, d - 1)),
            ("weak", np.full(d - 1, 1e-12)),
        ):
            linear.append(amplification(d, s, label, rates))
    for label, rows in zip(
        ("budgets", "lengths", "patterns", "local"), (costs, lengths, pairs, linear), strict=True
    ):
        write_csv(OUT / f"switch_depth_{label}.csv", rows)
        print(label, len(rows))
