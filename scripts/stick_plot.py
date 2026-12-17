"""Hold the fitted predictor fixed, then vary feedback and computation separately."""

import numpy as np

from scripts.sweep_figures import (
    ACCENT,
    INK,
    OUT,
    RULE,
    WARM,
    finish,
    page,
    read,
)


def plot():
    root = OUT / "stick_pilot"
    data = {
        (a["model"].removeprefix("interval_"), a["change"], a["seed"]): float(
            a["terminal"]
        )
        for a in read(root / "intervention_fits.csv")
        if a["task"] == "stick_drag" and a["position"] == "both"
    }
    seeds = sorted({s for _, _, s in data})
    assert len(seeds) == 4

    def values(model, change):
        return np.array([data[model, change, s] for s in seeds])

    fig = page(
        "When more updates recover a liquid response",
        "Simulated drag after a reversal. Each test pairs the short hold with a 128-second hold at the same final setting.",
        h=6.35,
    )
    left = fig.add_axes([0.160, 0.231, 0.316, 0.439])
    right = fig.add_axes([0.565, 0.231, 0.305, 0.439])
    left.set_title("Change the fitted liquid rule", loc="left", pad=15, fontsize=14)
    right.set_title("Subdivide the long hold", loc="left", pad=15, fontsize=14)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
    left.set_xlim(0, 0.194)
    left.set_xticks([0, 0.04, 0.08, 0.12, 0.16], ["0", ".04", ".08", ".12", ".16"])
    left.grid(axis="x", color=RULE)
    left.set_ylim(4.58, -0.58)
    left.set_yticks(
        range(5),
        [
            "Original",
            "Jump to rest",
            "Input only",
            "Freeze the rate",
            "Remove stopping",
        ],
        fontsize=12,
    )
    left.set_xlabel("Terminal RMSE", labelpad=7)
    for j, key in enumerate(["original", "limit", "input", "freeze", "remove"]):
        v = values("adaptive", key)
        color = ACCENT if j == 0 else INK
        left.plot(
            [0, v.mean()], [j, j], color=color, alpha=0.13, lw=12, solid_capstyle="butt"
        )
        left.scatter(
            v,
            j + np.linspace(-0.125, 0.125, 4),
            facecolors="white",
            s=40,
            edgecolor=color,
            zorder=4,
        )
        left.plot(v.mean(), j, marker="D", color=color, ms=7, zorder=5)
        left.text(
            v.max() + 0.005,
            j,
            f"{v.mean():.4f}".lstrip("0"),
            va="center",
            weight="bold",
            color=color,
        )
    right.set_ylim(0, 0.168)
    right.set_xlim(-0.4, 9.48)
    right.grid(axis="y", color=RULE)
    right.set_yticks([0, 0.04, 0.08, 0.12, 0.16], ["0", ".04", ".08", ".12", ".16"])
    right.set_xticks([0, 2, 5, 9], ["4", "16", "128", "2,048"])
    right.set_xlabel("Recurrent updates per block", labelpad=7)
    right.set_ylabel("Terminal RMSE", labelpad=5)
    for model, color, label, dy, marker in [
        ("liquid4", INK, "Full feedback", 0.005, "o"),
        ("power4", WARM, "Timed GRU", -0.006, "s"),
        ("frozen4", ACCENT, "Rate refreshed", 0.010, "D"),
    ]:
        v = np.array(
            [
                values(model, k).mean()
                for k in ("original", "split4", "split32", "split512")
            ]
        )
        right.plot([0, 2, 5, 9], v, color=color, lw=2.4, marker=marker, ms=6, zorder=3)
        right.text(
            9.45,
            v[-1] + dy,
            label,
            color=color,
            va="center",
            fontsize=11.5,
            weight="bold",
        )
    one = values("adaptive", "original").mean()
    right.axhline(one, color=ACCENT, ls="--", lw=1.3)
    right.text(
        9.45, one - 0.012, "Liquid, 1 step", color=ACCENT, va="center", fontsize=11.5
    )
    finish(
        fig,
        "stick_motion.png",
        "Left, circles show four devices and diamonds show means. Right, each model trained with four updates. Points show means. Lower error is better.",
    )


if __name__ == "__main__":
    plot()
