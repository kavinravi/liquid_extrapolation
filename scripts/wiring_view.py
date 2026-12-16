"""Build an offline view of the exact bounds for the two-sensor calibration experiment."""

import csv
import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.device_view import LABELS
from scripts.wiring_contrasts import FILE, NAMES, SEEDS, FLOORS, margins, OUT

REFERENCES = {
    "floor": "Without calibration",
    "quarter": "Half the RMS signal",
    "ridge_swiglu": "Ordinary SwiGLU",
    "filters": "180 filters",
}


def pack(model, reference, fits):
    result = margins(model, reference)
    for k, values in result.items():
        if k != "cap":
            np.testing.assert_allclose(
                values, [float(r[k]) for r in fits], rtol=1e-11, atol=1e-13
            )
    # Three coefficients give the normalized gain from any one fixed orientation.
    matrix = (reference - model).mean(1) / result["scale"][:, None]
    lowest = np.linalg.eigvalsh(matrix[:, [0, 1, 1, 2]].reshape(-1, 2, 2))[:, 0]
    np.testing.assert_allclose(lowest, result["common"], atol=1e-12)
    # The signed part with gain G is linear in G squared.
    negative = (result["double"] - result["variable"]) / 3
    return np.column_stack((matrix, lowest, result["variable"], negative)).tolist()


def data():
    with (OUT / "wiring_fits.csv").open() as f:
        fits = {
            (r["task"], r["model"], r["control"], int(r["seed"])): r
            for r in csv.DictReader(f)
        }
    with (OUT / "wiring_contrasts.csv").open() as f:
        tests = {
            (r["task"], r["model"], r["control"], r["metric"]): r
            for r in csv.DictReader(f)
        }
    require(len(fits) == 19968 and len(tests) == 1872, "Expected both full cohorts")
    with np.load(FILE, allow_pickle=False) as buf:
        grams = {k: buf[k] for k in buf}
    labels = LABELS | {"filters": "180 filters", "moments": "Moments · known family"}
    models = {k: labels[k] for k in grams if k not in FLOORS}
    panels = {}
    for i, t in enumerate(NAMES):
        view = {}
        for m in models:
            view[m] = {}
            for ref in REFERENCES:
                if m == ref:
                    continue
                checks = []
                for k in ("common", "variable", "double"):
                    r = tests[t, m, ref, k]
                    checks.append(
                        [int(r[a]) for a in ("qualified", "direction", "uniform")]
                    )
                rows = pack(
                    grams[m][i], grams[ref][i], [fits[t, m, ref, s] for s in SEEDS]
                )
                view[m][ref] = dict(rows=rows, checks=checks)
        panels[t.removeprefix("blend_").title()] = view
    return dict(panels=panels, models=models, refs=REFERENCES, seeds=SEEDS)


if __name__ == "__main__":
    path = Path(__file__).with_suffix(".html")
    page = path.read_text()
    require(page.count("%%DATA%%") == 1, "Missing report template")
    payload = json.dumps(data(), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (OUT / "wiring.html").write_text(page.replace("%%DATA%%", payload))
