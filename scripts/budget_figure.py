"""Forecast ratios for the matched training-time comparisons on all ten systems."""

from scripts.sweep_figures import (
    OUT,
    read,
    page,
    finish,
    INK,
    RULE,
    WARM,
    ACCENT,
    MUTED,
)


def plot():
    values = {
        (r["task"], r["model"]): float(r["longer"])
        for r in read(OUT / "budget_means.csv")
    }
    scores = {
        (r["task"], r["model"], r["baseline"]): r
        for r in read(OUT / "budget_outcomes.csv")
        if r["measure"] == "forecast"
    }
    tests = [
        ("Lag", "hidden"),
        ("Valve", "hidden"),
        ("Exchange", "hidden"),
        ("Spring", "hidden"),
        ("Lag", "visible"),
        ("Valve", "visible"),
        ("Exchange", "visible"),
        ("Spring", "visible"),
        ("Lag", "direct"),
        ("Valve", "direct"),
    ]
    assert len(values) == 120 and len(scores) == 40
    fig = page(
        "Extra training leaves a gap on three systems with hidden actuators",
        "Long-hold RMSE of each baseline divided by the graft’s RMSE   /   32 paired draws   /   Below 1 favors the baseline",
        7.35,
    )
    for i, (model, tag, title) in enumerate(
        [("liquid", "feedback", "Feedback"), ("two_stage_both", "stage", "Two-stage")]
    ):
        for j, (baseline, name) in enumerate([("swiglu", "SwiGLU"), ("gru", "GRU")]):
            ax = fig.add_axes([0.157 + 0.204 * (2 * i + j), 0.188, 0.184, 0.526])
            ax.set_title(name + " / " + title, fontsize=12, pad=12)
            ax.set_xscale("log", base=2)
            ax.set_xlim(0.26, 5.25)
            ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
            ax.minorticks_off()
            ax.set_ylim(9.67, -0.66)
            ax.grid(axis="x", c=RULE, linewidth=0.6, zorder=0)
            ax.axvline(1, color=MUTED, linewidth=1, zorder=1)
            ax.set_yticks(
                range(len(tests)),
                [n + "  ·  " + v for n, v in tests] if i + j == 0 else [],
            )
            for at in (3.5, 7.5):
                ax.axhline(at, c=RULE, lw=1)
            for y, (law, view) in enumerate(tests):
                t = "schedule_" + law.lower() + "_" + view
                r = scores[t, model, baseline]
                vals = [
                    values[t, f"{baseline}_{a}_{tag}"] / values[t, model]
                    for a in ("retrain", "extend")
                ]
                assert all(0.27 < v < 5.15 for v in vals)
                color = (
                    ACCENT
                    if r["matched_advantage"] == "1"
                    else WARM
                    if r["matched_reverse"] == "1"
                    else MUTED
                )
                ax.plot(vals, [y - 0.13, y + 0.13], c=color, lw=1.15, zorder=2)
                for a, shift, mark in zip(vals, [-0.13, 0.13], ["o", "s"], strict=True):
                    ax.scatter(
                        a,
                        y + shift,
                        s=33,
                        marker=mark,
                        c=color,
                        linewidth=0.9,
                        edgecolor="white",
                        zorder=3,
                    )
                if r["matched"] == "0":
                    ax.text(
                        4.66, y, "*", va="center", ha="center", color=INK, fontsize=14
                    )
    fig.text(
        0.039,
        0.099,
        "●  Repeated histories      ■  Extra histories",
        fontsize=11,
        c=INK,
    )
    fig.text(0.385, 0.099, "Graft wins", weight="bold", c=ACCENT)
    fig.text(0.504, 0.099, "Baseline wins", weight="bold", c=WARM)
    fig.text(0.636, 0.099, "No joint result", c=MUTED)
    fig.text(0.790, 0.099, "*  Time mismatch", c=INK)
    finish(
        fig,
        "budget_forecasts.png",
        "A win needs both training sets, both forecast tests and the time match. Baselines received 3.5× the updates for Feedback or 2.5× for Two-stage.",
    )


if __name__ == "__main__":
    plot()
