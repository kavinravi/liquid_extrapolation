"""Pack the locked magnetic history contrasts into a self-contained reading aid."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean

from harness.storage import require
from scripts.flux_history import MATERIALS, METHODS, OUT, PANEL, RULES, SEEDS
from study.run import file_hash


def rows(name):
    with (OUT / ("flux_" + name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def pack(scores, effects):
    require(file_hash(OUT / "flux_history.csv") == PANEL, "Changed histories")
    groups = list(rows("history"))
    scale = {r["task"]: float(r["scale"]) for r in rows("controls")}
    values = defaultdict(dict)
    for r in scores:
        rule, m, arm = r["rule"], r["material"], r["model"]
        band, a, _ = RULES[rule]
        split, s = int(r["separate"]), int(r["seed"])
        for k in ("inside", "outside", "overall", "policy"):
            if k == "policy" and arm != a:
                continue
            t = values[rule, split, arm, k, m]
            require(s in SEEDS and s not in t, "Changed seed")
            t[s] = float(r[k]) * scale[f"flux_{band}_{m.lower()}"]
    panels = {}
    for rule, (band, a, b) in RULES.items():
        panels[rule] = []
        for split in (0, 1):
            count = {}
            for m in MATERIALS:
                g = [
                    r
                    for r in groups
                    if r["material"] == m and int(r["separate"]) >= split
                ]
                count[m] = [sum(int(r[rule]) == i for r in g) for i in (1, 0)]
            panels[rule].append(
                dict(band=band, first=a, other=b, count=count, results={})
            )
    for r in effects:
        rule, split = r["rule"], int(r["separate"])
        p = panels[rule][split]
        c, k, a = r["control"], r["metric"], p["first"]
        e = p["results"].setdefault(c, {})
        require(
            c in METHODS
            and k not in e
            and r["model"] == a
            and r["otherwise"] == p["other"],
            "Changed comparison",
        )
        row = {
            x: float(r[x])
            for x in (
                "benefit",
                "low",
                "high",
                "wins",
                "ties",
                "qualified",
                "p_holm",
                "direction",
            )
        }
        if k != "difference":
            row["fields"] = {}
            for m in MATERIALS:
                x = values[rule, split, a, k, m]
                y = values[rule, split, c, "overall" if k == "policy" else k, m]
                require(len(x) == len(y) == len(SEEDS), "Incomplete measurements")
                u, v = map(geometric_mean, (x.values(), y.values()))
                require(
                    math.isclose(math.log(v / u), float(r[m]), abs_tol=1e-10),
                    "Changed units or pairing",
                )
                row["fields"][m] = [u, v]
        else:
            row["delta"] = {m: float(r[m]) for m in MATERIALS}
        e[k] = row
    for pair in panels.values():
        for p in pair:
            for c in METHODS:
                x = p["results"][c]
                if c == p["first"]:
                    require(set(x) == {"policy"}, "Missing self comparison")
                    continue
                require(
                    set(x) == {"policy", "inside", "outside", "difference"},
                    "Incomplete effects",
                )
                for m in MATERIALS:
                    i, j = x["inside"]["fields"][m]
                    u, v = x["outside"]["fields"][m]
                    require(
                        math.isclose(
                            math.log(j * u / (i * v)),
                            x["difference"]["delta"][m],
                            abs_tol=1e-10,
                        ),
                        "Mismatched group difference",
                    )
    return panels


def render(panels):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(panels, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    require(template.count("{{data}}") == 1, "Missing data slot")
    return template.replace("{{data}}", data)


if __name__ == "__main__":
    page = render(pack(rows("history_scores"), rows("history_effects")))
    (OUT / "magnetic.html").write_text(page)
