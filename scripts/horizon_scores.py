"""When must the choice of a fixed command change with the duration of the hold?"""

from pathlib import Path

import numpy as np

from harness.storage import require
from plants import coefficients
from scripts.compare import write_csv
from scripts.history_controls import REFERENCES
from scripts.horizon_endpoints import VIEWS
from scripts.pause_transfer import BLOCKS, MODELS, TASKS, GRIDS, decide
from scripts.sweep_audit import OUT, LOCAL, load, sources, file_hash

BASE = (*MODELS, *REFERENCES, "true_rate")
METHODS = BASE + tuple(m + "_rate" for m in MODELS)


def scaled(pred, query):
    x = query[:, :, 1]
    length = x[:, :, 0, -1]
    y = x[0, :, 0, 0, None]
    return np.stack(
        (pred[0], y + length[1, :, None] / length[0, :, None] * (pred[0] - y))
    )


def score(pred, truth):
    """Integrate over common goals, including reversed or tied model outcomes."""
    require(
        pred.shape == truth.shape == (2, truth.shape[1], 2)
        and np.isfinite(pred).all()
        and np.isfinite(truth).all()
        and (truth[..., 0] < truth[..., 1]).all(),
        "Invalid alternatives",
    )
    cuts = np.concatenate((truth.mean(-1), pred.mean(-1))).T
    lo = np.full((len(cuts), 1), -1.0)
    edges = np.sort(np.concatenate((lo, cuts.clip(-1, 1), -lo), axis=-1))
    goals = (edges[:, 1:] + edges[:, :-1]) / 2
    weight = np.diff(edges, axis=1) / 2

    def choices(values):
        # A true or predicted tie always selects the lower command.
        threshold = values.mean(-1)[..., None]
        return (goals - threshold) * (values[..., 1:] - values[..., :1]) > 0

    best = choices(truth)
    guess = choices(pred)
    switch = best[0] != best[1]
    first, last = best != guess
    either = first | last

    def integrate(mask):
        return (mask * weight).sum(1).mean()

    mass = integrate(switch)
    require(0 < mass < 1, "Degenerate target split")
    short, long = integrate(first), integrate(last)
    return dict(
        ordinary=short,
        longer=long,
        change=long - short,
        average=(short + long) / 2,
        either=integrate(either),
        switch_miss=integrate(either & switch) / mass,
        stable_miss=integrate(either & ~switch) / (1 - mass),
        mass=mass,
        predicted=integrate(guess[0] != guess[1]),
        wrong_order=np.mean(pred[..., 0] >= pred[..., 1]),
    )


def check_spring(x, goal, hidden, query, seed):
    """For unclipped Hold the sign of the hidden velocity determines both answers."""
    a, b = coefficients("spring", seed)
    dt = query[:, :, 0, 0, -1]
    w = np.sqrt(1 - b * b)
    A = np.exp(-b * a * dt) * (np.cos(w * a * dt) + b * np.sin(w * a * dt) / w)
    B = np.exp(-b * a * dt) * np.sin(w * a * dt) / w
    inside = abs(goal) <= 0.75
    np.testing.assert_allclose(
        x[:, :, 0].mean(-1) - goal,
        B * hidden + (1 - A) * (goal.clip(-0.75, 0.75) - goal),
        rtol=0,
        atol=3e-15,
    )
    require(np.all(B > 0) and np.all(1 - A > 0), "Changed spring response")
    best = np.argmin(abs(x[:, :, 0] - goal[None, :, None]), -1)
    np.testing.assert_array_equal(
        best[:, inside], np.broadcast_to(hidden[inside] < 0, best[:, inside].shape)
    )


def evaluate():
    rows, diagnostics = [], []
    for ref in load(OUT / "pause_references.json").values():
        sources(ref)
    from scripts.pause_contrasts import verified
    from scripts.pause_transfer import SOURCES

    for study, seeds in BLOCKS.items():
        label = study[-1]
        n = f"pause_{label}"
        for ref in load(OUT / f"{n}_references.json").values():
            sources(ref)
        previous = {
            (
                r["task"],
                int(r["seed"]),
                r["previous"] + "_" + r["view"],
                r["model"],
                r["grid"],
            ): r
            for r in verified(OUT, "pause", study, SOURCES)
            if r["goal"] == "zero"
        }
        with np.load(OUT / f"private/horizon_{label}.npz", allow_pickle=False) as f:
            require(
                f["source"]
                == file_hash(Path(__file__).with_name("horizon_endpoints.py"))
                and f["receipt"] == file_hash(OUT / f"{n}_receipt.json")
                and f["study"] == load(OUT / study / "plan.json")["identity"],
                "Changed extraction",
            )
            for field, value in (
                ("seeds", seeds),
                ("tasks", TASKS),
                ("views", VIEWS),
                ("models", MODELS),
            ):
                np.testing.assert_array_equal(f[field], value)
            pred = f["prediction"]
            require(
                pred.shape == (4, 16, 3, 8, 2, 128, 2) and pred.dtype == np.float64,
                "Unexpected records",
            )
        for i, t in enumerate(TASKS):
            for j, s in enumerate(seeds):
                with np.load(
                    LOCAL / f"pause_controls/{t}_{s}.npz", allow_pickle=False
                ) as raw:
                    for k, view in enumerate(VIEWS):
                        tag = view[:2]
                        y, q, goal = (
                            raw[tag + key] for key in ("truth", "query", "goal")
                        )
                        data = dict(zip(MODELS, pred[i, j, k], strict=True))
                        np.testing.assert_array_equal(
                            q[:, :, 1, :, 1], np.broadcast_to([-0.5, 0.5], (2, 128, 2))
                        )
                        for m in MODELS:
                            for index, g in enumerate(GRIDS):
                                old = previous[t, s, view, m, g]
                                actual = decide(
                                    data[m][index], y[index, :, 1], goal[:, 1]
                                )
                                require(
                                    old["passed"] == "1"
                                    and all(
                                        abs(v - float(old[name])) < 1e-12
                                        for name, v in actual.items()
                                    ),
                                    "Mismatched frozen forecast",
                                )
                        if view.endswith("measured"):
                            if "spring" in t:
                                check_spring(y, goal[:, 0], raw[tag + "hidden"], q, s)
                            best = abs(y - goal[None, :, :, None]).argmin(-1)
                            flip = best[0] != best[1]
                            clipped = abs(goal[:, 0]) > 0.75
                            diagnostics.append(
                                dict(
                                    task=t,
                                    seed=s,
                                    view=view,
                                    n=len(goal),
                                    clipped=int(clipped.sum()),
                                    hold=int(flip[:, 0].sum()),
                                    unclipped_hold=int((flip[:, 0] & ~clipped).sum()),
                                    zero=int(flip[:, 1].sum()),
                                )
                            )
                        data.update({m: raw[tag + m][:, :, 1] for m in REFERENCES})
                        data["true_rate"] = scaled(y[:, :, 1], q)
                        data.update({m + "_rate": scaled(data[m], q) for m in MODELS})
                        require(tuple(data) == METHODS, "Changed method list")
                        for m, p in data.items():
                            rows.append(
                                dict(
                                    task=t,
                                    seed=s,
                                    view=view,
                                    model=m,
                                    **score(p, y[:, :, 1]),
                                )
                            )
    return rows, diagnostics


if __name__ == "__main__":
    results, actions = evaluate()
    require(len(results) == 7680 and len(actions) == 256, "Missing cases")
    write_csv(OUT / "horizon_scores.csv", results)
    write_csv(OUT / "horizon_actions.csv", actions)
    print(len(results), len(actions))
