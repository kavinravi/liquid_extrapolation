"""Render the development curves from the three local metric records."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results/pilot"
PANELS = [
    ("register", "A   Extra distractors", "gap", ["0", "12", "24"]),
    ("pendulum", "B   Pendulum stiffness", "k", ["0.75–1.25", "1.50–1.75", "2.00–2.25"]),
    ("switching", "C   Sampling interval (s)", "dt", ["0.15–0.35", "0.40–0.50", "0.55–0.65"]),
    ("switching", "D   Regime duration (samples)", "dwell", ["2–4", "5–6", "7–8"]),
]
STYLES = [
    ("swiglu", "SwiGLU", "#274B8A", "s"),
    ("gru", "GRU", "#B94913", "^"),
    ("cfc", "CfC", "#00776F", "o"),
]


def plot():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.145, top=0.805, hspace=0.72, wspace=0.30)
    ink = "#172D45"
    fig.text(0.04, 0.94, "Extrapolation across three tasks", fontsize=18, weight="bold", color=ink)
    fig.text(
        0.04,
        0.895,
        "One training seed  ·  512 sequences per point  ·  Each curve begins in distribution",
        color="#465969",
        fontsize=11,
    )
    for ax, (task, title, shift, labels) in zip(axes.flat, PANELS, strict=True):
        report = json.loads((ROOT / task / "metrics.json").read_text())
        assert report["config"]["seed"] == 17 and report["config"]["eval_size"] == 512
        splits = ["id", shift + "1", shift + "2"]
        metric = "final_accuracy" if task == "register" else "rollout_rmse"
        for arm, name, color, marker in STYLES:
            values = [report["runs"][arm]["metrics"][s][metric] for s in splits]
            assert len(values) == 3 and all(v >= 0 for v in values)
            ax.plot(
                labels,
                values,
                label=name,
                color=color,
                lw=2,
                marker=marker,
                ms=7,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
        ax.set_title(title, loc="left", pad=10, fontsize=12, weight="bold", color=ink)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DCE3EA")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, colors="#43576B", labelsize=10, pad=6)
        ax.margins(x=0.10)
        if task == "register":
            ax.set_ylabel("Final-bit accuracy", color=ink)
            ax.set_ylim(0.80, 1.013)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylabel("24-step rollout RMSE", color=ink)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 0.984),
        ncol=3,
        frameon=False,
        labelcolor=ink,
    )
    fig.text(
        0.04,
        0.03,
        "Higher accuracy and lower RMSE are better. A–C are primary. D is a second shift on the system in C.",
        fontsize=10,
        color="#465969",
    )
    fig.savefig(ROOT / "curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
