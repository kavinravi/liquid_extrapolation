"""Propose failure words for the fresh action models. All proposals require exact checking."""

import csv
import json
from functools import cached_property

import numpy as np

from harness.storage import require
from research.evaluate import machine
from scripts.action_analysis import softmax
from scripts.action_execution import rows
from scripts.sweep_audit import check
from scripts.sweep_summary import OUT, index

PARENT = OUT / "vote_replication"
SCORES = OUT / "vote_replication_scores"


def majority(p, count):
    for _ in range(count):
        p = p * (1 - (p * p).sum(-1, keepdims=True) + p)
        p /= p.sum(-1, keepdims=True)
    return p


class Controller:
    def __init__(self, spec, w, decoder, world):
        name = spec["factory"]
        k = spec.get("kwargs", {})
        require(
            name
            in ("consensus:Majority", "research.policies:Simplex", "mixture:Mixture", "carry:Carry")
            and k.get("scale", 6) == 6,
            "Unexpected action controller",
        )
        self.w, self.decoder = w, decoder
        self.rules, self.colors = (a.numpy() for a in machine(world))
        n = self.n = len(self.colors)
        require(
            np.shape(w) == (3, n, n)
            and np.shape(decoder) == (n, 2)
            and np.isfinite(w).all()
            and np.isfinite(decoder).all(),
            "Invalid controller",
        )
        self.mix = name == "mixture:Mixture"
        self.early = k.get("early", False) or name == "carry:Carry"
        self.power = 0 if k.get("logits") else k.get("power", 2 if k.get("square") else 1)
        count = k.get("rounds", 0)
        self.rows = count if k.get("rows") else 0
        self.votes = count - self.rows

    @cached_property
    def tables(self):
        logits = np.array(self.w, float) * 6
        return majority(softmax(logits), self.rows) if self.power else logits

    @cached_property
    def score(self):
        z = np.array(self.decoder, float) * 8
        if self.mix:
            z = softmax(z)
        return z[:, 1] - z[:, 0]

    def update(self, p):
        if not self.power:
            q = softmax(p)
        elif self.power > 1:
            q = p**self.power
            q /= q.sum(-1, keepdims=True)
        else:
            q = majority(p, self.votes)
        return q, p if self.early else q


def panel():
    meta = index(PARENT / "report")
    config = json.loads((PARENT / "plan.json").read_text())["config"]["models"]
    trials = {k: r for k, r in rows(PARENT / "report/trials.csv") if r["model"] != "point_gru"}
    source = json.loads((SCORES / "manifest.json").read_text())
    require(source["study"] == meta["id"] and len(trials) == 2048, "Inconsistent trial list")
    file = SCORES / "parameters.csv"
    check(file, source["files"][file.name])
    with file.open() as f:
        for row in csv.DictReader(f):
            key = row["key"]
            t = trials.pop(key)
            require(
                t["trial"] == row["trial"] and t["status"] == "ok" and t["attempt"] == "1",
                "Different trial",
            )
            yield (
                key,
                t,
                Controller(
                    config[t["model"]],
                    json.loads(row["transitions"]),
                    json.loads(row["decoder"]),
                    t["task"].split("_")[-1],
                ),
            )
    require(not trials, "Missing controllers")


def candidate(c, limit=64, width=1):
    """Keep trajectories with large wrong coordinates or small true color margins."""
    n = c.n
    s = np.arange(n)
    h = np.eye(n)
    word = s[:, None]
    observed = h
    for t in range(limit):
        gap = (observed @ c.score) * (1 - 2 * c.colors[s])
        if gap.max() > 1e-7:
            return word[gap.argmax()].tolist()
        if len(s) > width * n * n:
            scores = h.copy()
            scores[np.arange(len(h)), s] = gap
            keep = []
            for i in range(n):
                idx = np.flatnonzero(s == i)
                if len(idx) > width:
                    idx = idx[np.unique(np.argpartition(-scores[idx], width - 1, axis=0)[:width])]
                keep.append(idx)
            j = np.concatenate(keep)
            s, h, word = s[j], h[j], word[j]
        h, observed = c.update((h @ c.tables).reshape(-1, n))
        word = np.column_stack((np.tile(word, (3, 1)), np.repeat(np.arange(3), len(h) // 3)))
        s = c.rules[:, s].reshape(-1)
    return None


def repeat(c):
    """Positive linear kernels eventually wash out differences. Test powers of two."""
    assert not c.votes and c.power == 1
    step = c.tables[0]
    for k in range(31):
        gap = (step @ c.score) * (1 - 2 * c.colors)
        if gap.max() > 1e-7:
            return int(gap.argmax()), 1 << k
        step = step @ step
        step /= step.sum(1, keepdims=True)
    return None


def graph(c, tolerance, limit):
    """Merge close representatives sharing a target, then enclose all merged histories."""
    states = list(range(c.n))
    pool = np.empty((c.n, limit, c.n))
    pool[:, 0, :] = np.eye(c.n)
    groups = [[i] for i in states]
    centers = list(np.eye(c.n))
    edges = []
    for i, x in enumerate(centers):
        h, _ = c.update(((x / x.sum()) @ c.tables))
        row = []
        for a, t in enumerate(c.rules[:, states[i]].tolist()):
            y = h[a] / h[a, t]
            group = groups[t]
            if tolerance is None:
                row.append(t)
                continue
            errors = np.max(np.abs(pool[t, : len(group)] - y), 1)
            j = errors.argmin()
            if errors[j] > tolerance:
                if len(centers) >= limit:
                    raise ArithmeticError("Representative limit")
                pool[t, len(group)] = y
                group.append(len(centers))
                j = -1
                centers.append(y)
                states.append(t)
            row.append(group[j])
        edges.append(row)
    return np.stack(centers), np.array(states), np.array(edges).T


def vote_box(lo, hi, count):
    for _ in range(count):

        def noise(x):
            d = x.sum(-1, keepdims=True)
            return d - (x * x).sum(-1, keepdims=True) / d

        a, b = noise(lo), noise(hi)
        v, u = np.where(lo <= 1, a, b), np.where(hi <= 1, b, a)
        lo, hi = lo * (v + lo) / (v + 1), hi * (u + hi) / (u + 1)
    return lo, hi


def boxes(c, tolerance=None, limit=2048, scale=1 << 29, *, refine=False):
    from scripts.ratio_certificate import advance
    from scripts.vote_check import CUTS, PARTS

    h, s, edges = graph(c, tolerance, limit)
    lo = np.maximum(0, np.floor(h * scale - 3) / scale)
    hi = np.ceil(h * scale + 3) / scale
    anchor = np.arange(len(s)), s
    lo[anchor] = hi[anchor] = 1
    active = anchor[0]
    for _ in range(2500):
        x, y = lo.copy(), hi.copy()
        for a, (f, e) in enumerate(zip(c.tables, edges, strict=True)):
            for start in range(0, len(active), 512):
                cur = active[start : start + 512]
                idx = e[cur]
                p, q = advance(lo[cur], hi[cur], f, s[idx], c.power)
                p, q = vote_box(p, q, c.votes)
                if refine and a in CUTS:
                    source, axes2 = CUTS[a]
                    parts = PARTS
                    selected = np.flatnonzero(s[cur] == source)
                    for block in range(0, len(selected), max(1, 512 // parts**2)):
                        sub = selected[block : block + max(1, 512 // parts**2)]
                        bottom, r = lo[cur[sub]], hi[cur[sub]]
                        splits = np.zeros((parts * parts, 1, c.n))
                        splits[:, 0, axes2] = np.indices((parts, parts)).reshape(2, -1).T
                        axes = np.isin(np.arange(c.n), axes2)
                        step = (r - bottom) / parts
                        left = (bottom + step * splits).reshape(-1, c.n)
                        right = (r + step * (splits - (parts - 1) * axes)).reshape(-1, c.n)
                        a0, b0 = advance(
                            left, right, f, np.full(len(left), c.rules[a, source]), c.power
                        )
                        a0, b0 = vote_box(a0, b0, c.votes)
                        p[sub] = a0.reshape(parts * parts, -1, c.n).min(0)
                        q[sub] = b0.reshape(parts * parts, -1, c.n).max(0)
                np.minimum.at(x, idx, p)
                np.maximum.at(y, idx, q)
        x = np.where(x < lo, np.maximum(np.floor(x * scale - 2) / scale, 0), lo)
        y = np.where(y > hi, np.ceil(y * scale + 2) / scale, hi)
        x[anchor] = y[anchor] = 1
        if not np.isfinite(y).all() or y.max() > 4:
            raise ArithmeticError("Wide box")
        active = np.flatnonzero(((x != lo) | (y != hi)).any(1))
        if not len(active):
            return dict(
                states=s.tolist(),
                refine=refine,
                edges=edges.tolist(),
                scale=scale,
                lo=(lo * scale).astype(np.int64).tolist(),
                hi=(hi * scale).astype(np.int64).tolist(),
            )
        lo, hi = x, y
    raise ArithmeticError("Search did not close")
