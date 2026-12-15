"""A two-cycle where Newton interpolation of an exact nonexpansive map amplifies errors."""

from decimal import Decimal, localcontext
from pathlib import Path

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

ONE = Decimal(1)
HALF = Decimal("0.5")
W = ONE / 32
FIRST = Decimal("1.25")


def flow(x, c, duration=ONE):
    u = (x - c) / W
    v = (-duration / W).exp() * (u.exp() - (-u).exp()) / 2
    mag = (abs(v) + (1 + v * v).sqrt()).ln()
    return c + W * mag.copy_sign(v)


def slope(x, c, duration):
    u = (x - c) / W
    v = (-duration / W).exp()
    return v * (u.exp() + (-u).exp()) / (4 + (v * (u.exp() - (-u).exp())) ** 2).sqrt()


def step(rule, x, c):
    if rule == "true":
        return flow(x, c, HALF)
    d = flow(x, c) - x
    if rule == "linear":
        return x + d / 2
    if rule == "newton":
        return x + d / 2 - (flow(x + d, c) - x - 2 * d) / 8
    if rule == "staged":
        z = x - d / 2
        return x + (d + flow(z, c) - z) / 4
    raise ValueError(rule)


def experiment(pairs, exponents):
    with localcontext() as ctx:
        ctx.prec = 80
        second = step("newton", Decimal(0), FIRST) - FIRST
        growth = (3 + 6 * slope(0, FIRST, ONE) - slope(0, FIRST, 2 * ONE)) / 8
        assert growth > Decimal("1.124999")
        rows = []
        for e in exponents:
            for rule in ("true", "linear", "newton", "staged"):
                initial = ONE / (1 << e)
                x, y = -initial, initial
                for i in range(2 * pairs + 1):
                    center = FIRST if i % 2 == 1 else second
                    if i:
                        x, y = step(rule, x, center), step(rule, y, center)
                    extent = abs(y - x) / 2
                    if rule != "newton" and extent > initial + Decimal("1e-66"):
                        raise ArithmeticError("Unexpected expansion")
                    rows.append(
                        dict(
                            exponent=e,
                            rule=rule,
                            step=i,
                            center=center if i else None,
                            lower=x,
                            upper=y,
                            half_gap=extent,
                            amplification=extent / initial,
                        )
                    )
        return rows, dict(first=str(FIRST), second=str(second), derivative=str(growth))


def run():
    folder = OUT / "half_cycle"
    rows, info = experiment(160, (12, 24, 40))
    folder.mkdir(exist_ok=True)
    write_csv(folder / "positions.csv", rows)
    write_json(folder / "cycle.json", info)
    inputs = [Path(__file__), ROOT / "notes/offgrid_protocol.md"]
    write_json(
        folder / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in inputs},
            files={k: file_hash(folder / k) for k in ("positions.csv", "cycle.json")},
        ),
    )
    print(info)
    for r in rows:
        if r["step"] == 320:
            print(r["exponent"], r["rule"], float(r["half_gap"]), float(r["amplification"]))


if __name__ == "__main__":
    run()
