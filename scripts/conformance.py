"""Exhaust the deterministic machines compatible with the sparse training observations."""

import json
import lzma
from collections import Counter, defaultdict, deque
from functools import cache
from itertools import product
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "results/sweeps/sparse_pilot"


def children(h):
    length, i, s = h
    return [(length + 1, i, s + bytes([a])) for a in range(3)]


def covers(prefixes, extra):
    """Every shortest, then lexicographically least access forest has this form."""
    if not extra:
        yield prefixes
        return
    for history in prefixes:
        for child in children(history):
            if child > prefixes[-1]:
                yield from covers(prefixes + [child], extra - 1)


def follow(move, i, s):
    for a in s:
        i = move[3 * i + a]
    return i


def failure(move, emit, rows):
    return next(((i, s, y) for i, s, y in rows if emit[follow(move, i, s)] != y), None)


def exhaustive(n, rows, maximum):
    roots = [(0, i, b"") for i in range(n)]
    obs = defaultdict(dict)
    for i, s, y in rows:
        if i not in range(n) or any(a > 2 for a in s) or y not in (0, 1):
            raise ValueError("Invalid training row")
        for k in range(min(maximum + 1, len(s)) + 1):
            if obs[k, i, s[:k]].setdefault(s[k:], y) != y:
                raise ValueError("Inconsistent observations")

    @cache
    def compatible(u, v):
        a, b = obs[u], obs[v]
        return all(a[s] == b[s] for s in a.keys() & b.keys())

    if any(compatible(u, v) for u in roots for v in roots if u != v):
        raise ValueError("Training data do not separate the initial markers")
    if any(b"" not in obs[h] for h in roots):
        raise ValueError("Missing marker color")
    colors = [obs[h][b""] for h in roots]
    base = []
    for h in roots:
        for child in children(h):
            eligible = [j for j, r in enumerate(roots) if compatible(child, r)]
            if len(eligible) != 1:
                raise ValueError("Could not identify a unique minimal table")
            base.append(eligible[0])
    if failure(base, colors, rows):
        raise ValueError("Small machine does not fit all labels")

    @cache
    def project(h):
        return follow(base, h[1], h[2])

    exclusions = {}
    results = []
    for extra in range(maximum + 1):
        counts = Counter()
        for reps in covers(roots, extra):
            counts["forests"] += 1
            states = list(map(project, reps))
            index = {r: i for i, r in enumerate(reps)}
            edges = [w for rep in reps for w in children(rep)]
            targets = [project(w) for w in edges]
            opts = [
                (index[w],)
                if w in index
                else tuple(j for j, r in enumerate(reps) if r < w and compatible(w, r))
                for w in edges
            ]
            labels = [(obs[r][b""],) if b"" in obs[r] else (0, 1) for r in reps]
            if all(
                len(y) == 1 and y[0] == colors[q] for q, y in zip(states, labels, strict=True)
            ) and all(
                all(states[j] == t for j in allowed)
                for t, allowed in zip(targets, opts, strict=True)
            ):
                continue
            counts["unresolved"] += 1
            for move in product(*opts):
                wrong = next((e for e, j in enumerate(move) if states[j] != targets[e]), None)
                for emit in product(*labels):
                    counts["assignments"] += 1
                    if wrong is None and all(emit[j] == colors[q] for j, q in enumerate(states)):
                        continue
                    counts["defects"] += 1
                    if wrong is not None and any(
                        emit[follow(move, move[wrong], s)] != y
                        for s, y in obs[edges[wrong]].items()
                    ):
                        counts["local"] += 1
                        continue
                    if failure(move, emit, exclusions) is None:
                        counterexample = failure(move, emit, rows)
                        if counterexample is None:
                            raise ValueError(
                                f"Compatible alternative at {n + extra} states: {move} {emit}"
                            )
                        exclusions[counterexample] = None
                    counts["other"] += 1
        results.append(dict(states=n + extra, **counts))
    return dict(move=base, emit=colors, counts=results)


def difference(base, colors, move, emit, starts):
    todo = deque((i, j, [i]) for i, j in enumerate(starts))
    seen = set()
    while todo:
        i, j, word = todo.popleft()
        if colors[i] != emit[j]:
            return word
        if (i, j) in seen:
            continue
        seen.add((i, j))
        for a in range(3):
            todo.append((base[3 * i + a], move[3 * j + a], [*word, a]))
    return None


def diversion(model, rows, extra):
    """Split one marker and redirect one short prefix to another existing state."""
    base, colors = model["move"], model["emit"]
    n = len(colors)
    suffixes = defaultdict(list)
    for i, s, y in rows:
        if len(s) >= extra:
            suffixes[i, s[:extra]].append((s[extra:], y))
    for i in range(n):
        for word in product(range(3), repeat=extra):
            for dest in range(n):
                if dest == follow(base, i, word) or any(
                    colors[follow(base, dest, s)] != y for s, y in suffixes[i, bytes(word)]
                ):
                    continue
                move, emit, starts = base.copy(), colors.copy(), list(range(n))
                starts[i] = n
                state = i
                for k, a in enumerate(word):
                    emit.append(colors[state])
                    move.extend(base[3 * state : 3 * state + 3])
                    move[3 * (n + k) + a] = n + k + 1 if k + 1 < extra else dest
                    state = base[3 * state + a]
                mismatch = difference(base, colors, move, emit, starts)
                if not mismatch or failure(move, emit, ((starts[i], s, y) for i, s, y in rows)):
                    raise ValueError("Invalid alternative")
                return dict(starts=starts, move=move, emit=emit, word=mismatch)
    raise ValueError("No diversion found")


def check():
    data = json.loads(lzma.decompress((BASE / "observations.json.xz").read_bytes()))
    if sum(row[3] for row in data["rows"]) != 24576:
        raise ValueError("Wrong observation count")
    rows = [(i, bytes(map(int, s)), y) for i, s, y, _ in data["rows"]]
    model = exhaustive(8, rows, 3)
    return dict(observations=len(rows), **model, alternative=diversion(model, rows, 4))


if __name__ == "__main__":
    result = check()
    if result != json.loads((BASE / "boundary.json").read_text()):
        raise ValueError("Boundary certificate mismatch")
    print(json.dumps(result, indent=2))
