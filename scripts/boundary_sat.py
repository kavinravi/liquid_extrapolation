"""Optional independent consistency check using z3-solver 4.15.4 and a fixed training subset."""

import json
import lzma
from functools import cache
from pathlib import Path

import z3

BASE = Path(__file__).resolve().parents[1] / "results/sweeps/sparse_pilot"
W = ("", "1", "2", "11")
TESTS = sorted(set(W).union({a + s for s in W for a in "012"}))


def challenge(m):
    observations = json.loads(lzma.decompress((BASE / "observations.json.xz").read_bytes()))["rows"]
    indices = json.loads((BASE / "challenge_indices.json").read_text())
    bank = {(observations[i][0], observations[i][1]): observations[i][2] for i in indices}
    reference = json.loads((BASE / "boundary.json").read_text())

    def color(i, s):
        for a in s:
            i = reference["move"][3 * i + int(a)]
        return reference["emit"][i]

    if (
        len(bank) != 3496
        or len({tuple(color(i, s) for s in W) for i in range(8)}) != 8
        or any(bank[i, s] != color(i, s) for i in range(8) for s in W)
    ):
        raise ValueError("Missing separating observations")
    solver = z3.SolverFor("QF_BV")
    solver.set(timeout=180000)
    states = range(m)

    def bit(x, i):
        return z3.Extract(i, i, x) == 1

    cols = [[z3.BitVec(f"t{a}_{j}", m) for j in states] for a in range(3)]
    edges = [[bit(v, q) for v in col] for q in states for col in cols]
    for edge in edges:
        solver.add(z3.PbEq([(v, 1) for v in edge], 1))
    # Assign additional states in order of first discovery. Pad unused rows with arcs to markers.
    active = [z3.BoolVal(True) if i < 8 else z3.Bool(f"active{i}") for i in states]
    for j in range(8, m):
        solver.add(active[j] == z3.Or([e[j] for e in edges[: 3 * j]]))
        for k, e in enumerate(edges):
            solver.add(z3.Implies(e[j], z3.And(active[j], active[k // 3])))
            if j > 8:
                solver.add(z3.Implies(e[j], z3.Or([v[j - 1] for v in edges[:k]])))

    @cache
    def output(s):
        vec = z3.BitVec("out_" + s, m)
        if s:
            child = output(s[1:])
            mask = z3.BitVecVal(0, m)
            for j, col in enumerate(cols[int(s[0])]):
                mask = mask | z3.If(bit(child, j), col, 0)
            solver.add(vec == mask)
        return vec

    def agrees(q, i):
        return z3.And([bit(output(s), q) == bool(color(i, s)) for s in TESTS])

    solver.add(
        z3.Or([z3.And(active[q], z3.Not(z3.Or([agrees(q, i) for i in range(8)]))) for q in states])
    )
    for (i, s), label in bank.items():
        solver.add(bit(output(s), i) == bool(label))
    result = solver.check()
    if result == z3.unknown:
        raise RuntimeError(solver.reason_unknown())
    print(z3.get_version_string(), len(bank), m, result, flush=True)
    return result


if __name__ == "__main__":
    if challenge(11) != z3.unsat or challenge(12) != z3.sat:
        raise ValueError("Unexpected alternative-machine result")
