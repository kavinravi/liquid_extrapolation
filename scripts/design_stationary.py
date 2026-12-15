"""Check the one interrupted line search directly against the stationarity equations."""

import csv
import json

import numpy as np
from scipy.optimize import root

from harness.storage import require
from scripts.calibration_design import decode, information, objective
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def run():
    src = OUT / "calibration_design"
    base = src / "manifest.json"
    path = src / "search.csv"
    require(
        file_hash(path) == json.loads(base.read_text())["files"]["search.csv"], "Changed search"
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    (failed,) = [r for r in rows if r["success"] != "True"]
    require([failed[k] for k in ("r", "s", "start")] == ["4", "1.0", "7"], "Different search")
    p = np.array(json.loads(failed["p"]))
    gaps = np.diff(json.loads(failed["x"]))
    init = np.log(np.r_[gaps[:-1] / gaps[-1], p[:-1] / p[-1]])
    trace = []

    def equations(t):
        f, g = objective(t, 1.0)
        trace.append(dict(t=json.dumps(t.tolist()), cost=f, gradient=json.dumps(g.tolist())))
        return g

    def hessian(t):
        # Several optimal logits are zero, so use absolute increments.
        return np.column_stack(
            [(equations(t + d) - equations(t - d)) / 2e-5 for d in 1e-5 * np.eye(len(t))]
        )

    opt = root(equations, init, jac=hessian, method="lm", options=dict(xtol=1.0e-11))
    x, p = decode(opt.x)
    hess = hessian(opt.x)
    curvature = np.linalg.eigvalsh((hess + hess.T) / 2)
    v = information(x, p, 1.0, 56)
    require(
        opt.success
        and abs(opt.fun).max() < 1e-10
        and curvature.min() > 0.01
        and abs(v / float(failed["info"]) - 1) < 1e-10,
        "Inconsistent stationary point",
    )
    dest = OUT / "design_stationary"
    dest.mkdir()
    write_csv(dest / "scores.csv", trace)
    result = dict(
        info=v, x=x.tolist(), p=p.tolist(), eigen=curvature.tolist(), gradient=opt.fun.tolist()
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/design_stationary.py"),
            sources={str(base.relative_to(ROOT)): file_hash(base)},
            files={"scores.csv": file_hash(dest / "scores.csv")},
            result=result,
        ),
    )
    print(result)


if __name__ == "__main__":
    run()
