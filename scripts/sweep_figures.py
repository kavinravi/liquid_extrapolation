"""Render the counterexample and paired replication directly from compact exports."""

import csv
import json

import numpy as np

from scripts.study_figures import ACCENT, INK, MUTED, RULE, WARM, page, plt
from src.pilot import ROOT

OUT = ROOT / "results/sweeps"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def finish(fig, name, note):
    fig.text(0.039, 0.047, note, color=MUTED, fontsize=10)
    fig.canvas.draw()
    for label in fig.texts:
        box = label.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def trajectory(row, q):
    table, colors = map(np.asarray, row["target"])
    w = np.asarray(row["weights"]) * row["scale"]
    p = np.exp(w - w.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    y = row["sequence"][0]
    h = np.eye(len(colors))[y]
    state, visible = [], []
    for i, a in enumerate(row["sequence"]):
        if i:
            h = (h @ p[a]) ** q
            h /= h.sum()
            y = table[a, y]
        logits = 8 * h @ row["decoder"]
        prob = np.exp(logits - logits.max())
        state.append(h[y])
        visible.append(prob[colors[y]] / prob.sum())
    return np.array(state), np.array(visible)


def hidden():
    root = OUT / "sparse_pilot"
    fits = json.loads((root / "witnesses.json").read_text())["fits"]
    example = fits["single_mixed_probe_echo8/2421/square"]
    mass, color = trajectory(example, 2)
    repaired, visible = trajectory(example, example["selected"])
    assert min(color[:-1]) > 0.5 > color[-1] and mass[-2] < 0.05
    assert min(repaired) > 0.99 and min(visible) > 0.5
    fig = page(
        "A correct color can hide a failing memory",
        "Eight hidden states share two colors. The model learned every transition, yet waits let the state drift.",
        h=6.3,
    )
    ax = fig.add_axes([0.074, 0.225, 0.436, 0.44])
    ax.set_title("One 37-token failure", loc="left", pad=19, fontsize=14)
    xs = np.arange(1, 38)
    for i, a in enumerate(example["sequence"]):
        if i and a:
            ax.axvspan(i + 0.6, i + 1.4, facecolor=RULE, alpha=0.65)
    ax.set_xlim(0.5, 37.5)
    ax.set_ylim(-0.015, 1.065)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 37])
    ax.tick_params(pad=6)
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    ax.plot(xs, color, color=INK, lw=2.3, label="True color probability")
    ax.plot(xs, mass, color=WARM, lw=2.6, label="True state mass")
    ax.plot(xs, repaired, color=ACCENT, lw=2.2, ls=(0, (3, 2)), label="State after correction")
    ax.scatter([37], [color[-1]], s=40, color=INK, zorder=5)
    ax.annotate(
        f"Color drops to {color[-1]:.0%}",
        xy=(37, color[-1]),
        xytext=(24, 0.57),
        arrowprops=dict(arrowstyle="->", color=INK),
        fontsize=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.018, -0.14),
        frameon=False,
        ncol=3,
        fontsize=10,
        handlelength=1.7,
        columnspacing=1.2,
    )
    right = fig.add_axes([0.575, 0.225, 0.387, 0.44])
    right.set_title("Token error on 4,096-step probes", loc="left", pad=19, fontsize=14)
    right.axis("off")
    right.set_xlim(0, 1)
    right.set_ylim(0, 6)
    table = read(root / "scores.csv")
    cols = [
        ("fit64", "Fitted"),
        ("power16", "q = 16"),
        ("temperature16", "Row ×16"),
        ("certified", "Chosen q"),
    ]
    right.text(0.0, 5.58, "Fit", weight="bold", color=MUTED, fontsize=10, va="center")
    for j, (_, label) in enumerate(cols):
        right.text(
            0.355 + j * 0.182,
            5.58,
            label,
            weight="bold",
            color=MUTED,
            fontsize=10,
            ha="center",
            va="center",
        )
    for i, (key, row) in enumerate(fits.items()):
        data = [
            r
            for r in table
            if "/".join([r["task"], r["seed"], r["model"]]) == key and r["split"].endswith("4096")
        ]
        y = 4.62 - i
        name = key.split("_")[1].title()
        right.text(0, y, f"{name}, q = {row['trained']}", va="center", fontsize=10.5)
        right.axhline(y + 0.5, color=RULE, lw=0.9)
        for j, (policy, _) in enumerate(cols):
            selected = [r for r in data if r["policy"] == policy]
            assert len(selected) == 3 and sum(int(r["tokens"]) for r in selected) == 98304
            error = sum(int(r["errors"]) for r in selected) / 98304
            x = 0.355 + j * 0.182
            right.fill_between(
                [x - 0.083, x + 0.083],
                y - 0.425,
                y + 0.425,
                color=WARM if error else ACCENT,
                alpha=0.08 + error * 0.5 if error else 0.075,
            )
            right.text(
                x,
                y,
                f"{error:.1%}" if error else "0%",
                va="center",
                ha="center",
                color=INK if error else ACCENT,
                weight="bold" if not error else "normal",
                fontsize=10.5,
            )
    fig.text(
        0.575,
        0.137,
        "Hard execution also had zero errors in all five fits.",
        fontsize=10,
        color=MUTED,
    )
    finish(
        fig,
        "hidden_state.png",
        "Shading marks active commands. One training seed. Five of 16 structured fits recovered the rule. Each error rate covers 98,304 correlated positions.",
    )


def switching():
    rows = read(OUT / "stage_check/report/metrics.csv")
    names = {
        "gru": "GRU",
        "stack": "Two GRUs",
        "constant": "Fixed clock",
        "liquid": "Liquid",
        "affine": "Affine",
        "two_stage": "Two stage",
        "low_rank": "Low rank",
        "no_carry": "No carry",
    }
    fig = page(
        "Smaller steps narrow the gap between architectures",
        "Switching system, 12 paired training seeds. Lower rollout RMSE is better. All 96 fits passed the short-task check.",
        h=6.4,
    )
    ax = fig.add_axes([0.137, 0.215, 0.343, 0.46])
    ax.set_title("Same commands, different update counts", loc="left", pad=19, fontsize=13)
    ax.set_xlim(0, 0.20)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_yticks(range(8), list(names.values())[::-1])
    ax.set_ylim(-0.54, 7.55)
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    ax.tick_params(pad=7)
    for i, m in enumerate(reversed(names)):
        means = []
        for metric in ("rollout", "fine_rollout"):
            x = [
                float(r["value"])
                for r in rows
                if r["model"] == m and r["split"] == "dt2" and r["metric"] == metric
            ]
            assert len(x) == 12
            means.append(np.mean(x))
        ax.plot(means, [i, i], color="#b7c6cc", lw=2, zorder=1)
        for j, label in enumerate(("1 step", "3 steps")):
            ax.scatter(
                means[j], i, c=(WARM, ACCENT)[j], s=47, label=label if i == 0 else None, zorder=2
            )
    ax.legend(
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0, -0.14),
        frameon=False,
        handletextpad=0.1,
        columnspacing=1.3,
        fontsize=10,
    )
    right = fig.add_axes([0.570, 0.215, 0.385, 0.46])
    right.set_title("Two stage vs each alternative", loc="left", pad=19, fontsize=13)
    controls = read(OUT / "stage_check/contrasts.csv")
    comparisons = sorted(controls, key=lambda r: float(r["benefit"]))
    assert len(comparisons) == 7
    right.set_xlim(-0.033, 0.16)
    right.set_ylim(-0.54, 6.54)
    right.set_xticks([-0.02, 0, 0.04, 0.08, 0.12, 0.16])
    right.set_yticks([])
    right.tick_params(pad=7)
    right.axvline(0, color=INK, lw=1)
    right.grid(axis="x", color=RULE)
    right.set_axisbelow(True)
    for i, r in enumerate(comparisons):
        a, b, c = (float(r[k]) for k in ("low", "benefit", "high"))
        clr = ACCENT if r["passes_all"] == "True" else WARM if c < 0 else INK
        right.plot([a, c], [i, i], color=clr, lw=2)
        right.scatter(b, i, c=clr, s=43, zorder=3)
        label = names[r["baseline"]] + (" (3 steps)" if r["grid"] == "fine" else "")
        right.text(
            a - 0.006 if b > 0.08 else c + 0.006,
            i,
            label,
            va="center",
            ha="right" if b > 0.08 else "left",
            fontsize=10,
        )
    right.set_xlabel("RMSE reduction favoring two stage →", labelpad=12, fontsize=10)
    finish(
        fig,
        "switching.png",
        "Mean errors on 192 shared paths. Right panel compares one two-stage update with each alternative. Lines show 95% paired intervals across seeds.",
    )


def grids():
    fig = page(
        "Two steps per command gave the lowest mean error",
        "All eight models reached their minimum at two steps on 32 switching paths. Each curve averages 12 training seeds.",
        h=6.5,
    )
    left = read(OUT / "refinement/summary.csv")
    right = read(OUT / "partition/stage_check/summary.csv")
    models = {
        "gru": ("GRU", WARM),
        "constant": ("Fixed gate time", "#966326"),
        "liquid": ("Full feedback", INK),
        "two_stage": ("Two stage", ACCENT),
        "stack": ("Two GRUs", "#818FA1"),
        "low_rank": ("Low rank", "#818FA1"),
        "affine": ("Affine", "#818FA1"),
        "no_carry": ("No carry", "#818FA1"),
    }
    ax = fig.add_axes([0.087, 0.251, 0.38, 0.43])
    ax.set_title("Vary the number of updates", loc="left", pad=16, fontsize=13)
    ax.set_xticks([1, 2, 3, 4, 6])
    ax.set_ylim(0, 0.20)
    ax.set_yticks(np.arange(0, 0.201, 0.05))
    ax.set_ylabel("Endpoint RMSE", labelpad=8, fontsize=10)
    ax.set_xlabel("Equal steps per command", labelpad=9, fontsize=10)
    ax.axvspan(1.8, 3.2, facecolor="#E2F3EF", zorder=0)
    ax.text(2.5, 0.166, "Within training\nrange", ha="center", fontsize=9, color=ACCENT)
    bx = fig.add_axes([0.573, 0.251, 0.38, 0.43])
    bx.set_title("Keep three updates, vary their spacing", loc="left", pad=16, fontsize=13)
    bx.set_xticks(np.arange(6) * 0.04)
    bx.set_ylim(0.02, 0.061)
    bx.set_yticks(np.arange(0.02, 0.061, 0.01))
    bx.set_ylabel("Endpoint RMSE", labelpad=8, fontsize=10)
    bx.set_xlabel("Deviation from an even step of 0.24", labelpad=9, fontsize=10)
    for axes in (ax, bx):
        axes.set_axisbelow(True)
        axes.grid(axis="y", color=RULE)
        axes.tick_params(pad=6)
    handles = {}
    for i, (m, (name, color)) in enumerate(models.items()):
        counts = {
            int(r["folds"]): float(r["mean"])
            for r in left
            if r["model"] == m and r["intervention"] == "native" and r["seeds"] == "12"
        }
        spreads = {
            int(row["spread"]) / 100: float(row["error"])
            for row in right
            if row["model"] == m and row["spread"] != "coarse" and row["n"] == "12"
        }
        assert len(counts) == 5 and min(counts, key=counts.get) == 2 and len(spreads) == 6
        for axes, series in ((ax, counts), (bx, spreads)):
            (line,) = axes.plot(
                *zip(*sorted(series.items()), strict=True),
                color=color,
                lw=2 if i < 4 else 1.1,
                ls="-" if i < 4 else "--",
                zorder=5 if i < 4 else 2,
                marker=("o", "s", "^", "D")[i] if i < 4 else None,
                ms=5,
            )
        if i <= 4:
            handles[name if i < 4 else "Other four models"] = line
    fig.legend(
        handles.values(),
        handles,
        loc="center",
        bbox_to_anchor=(0.514, 0.126),
        ncol=5,
        frameon=False,
        columnspacing=2.5,
        fontsize=10,
    )
    finish(
        fig,
        "timing.png",
        "Left panel uses 32 longer-interval paths. Right panel uses 48 fresh paths with commands of duration 0.72, both orderings and 24 total updates.",
    )


def gates():
    fig = page(
        "The GRU learned to use elapsed time during training",
        "Changing the retention gate cut coarse rollout error in all 12 seeds. Changing it only at inference recovered little on irregular paths.",
        h=6.4,
    )
    metrics = read(OUT / "time_gates/report/metrics.csv")
    pairs = {}
    for r in metrics:
        if r["split"] == "dt2" and r["metric"] == "rollout" and r["model"] in ("unit", "power"):
            pairs.setdefault(r["seed"], {})[r["model"]] = float(r["value"])
    v = np.array([[r["unit"], r["power"]] for r in pairs.values()])
    assert v.shape == (12, 2) and (v[:, 0] > v[:, 1]).all()
    ax = fig.add_axes([0.092, 0.22, 0.325, 0.444])
    ax.set_title("Long intervals, one update each", loc="left", pad=20, fontsize=13)
    ax.set_xlim(-0.37, 1.37)
    ax.set_ylim(0, 0.226)
    ax.set_ylabel("Free rollout RMSE", fontsize=10, labelpad=8)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xticks([0, 1], ["Standard GRU", "Time-scaled GRU"])
    ax.tick_params(pad=7)
    ax.grid(axis="y", color=RULE)
    for row in v:
        ax.plot([0, 1], row, color="#becbd1", lw=1, marker="o", ms=4)
    means = v.mean(0)
    ax.plot([0, 1], means, color=INK, lw=2.2, zorder=4)
    for j, color in enumerate((WARM, ACCENT)):
        ax.scatter(j, means[j], s=85, color=color, zorder=5)
        ax.text(
            -0.07 if not j else 1.07,
            means[j],
            f"{means[j]:.4f}",
            ha="right" if not j else "left",
            va="center",
            color=color,
            weight="bold",
        )
    ax.text(
        0.43, 0.19, f"{1 - means[1] / means[0]:.1%} lower", weight="bold", fontsize=13, color=ACCENT
    )
    ax.text(0.43, 0.172, "mean error", fontsize=10.5, color=MUTED)

    data = read(OUT / "gate_intervals/summary.csv")
    bx = fig.add_axes([0.508, 0.172, 0.45, 0.492])
    bx.axis("off")
    bx.set_title("Same elapsed time, uneven spacing", loc="left", pad=20, fontsize=13)
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.text(0, 0.94, "Trained with", fontsize=10, weight="bold", color=MUTED)
    for j, label in enumerate(("Standard", "Time-scaled")):
        bx.text(
            0.418 + j * 0.386, 0.94, label + " at test", fontsize=10.5, ha="center", weight="bold"
        )
        bx.text(0, 0.722 - j * 0.35, label, va="center", fontsize=11)
    for i, name in enumerate(("unit", "unit_to_power", "power_to_unit", "power")):
        scores = {
            int(r["spread"]): float(r["error"])
            for r in data
            if r["model"] == name and r["spread"] in ("4", "20") and r["n"] == "12"
        }
        x, y = 0.418 + 0.386 * (i % 2), 0.722 - (i // 2) * 0.35
        color = ACCENT if name == "power" else INK
        bx.fill_between(
            [x - 0.184, x + 0.184],
            y - 0.16,
            y + 0.16,
            color=color,
            alpha=0.11 if name == "power" else 0.045,
        )
        bx.text(
            x,
            y + 0.032,
            f"{scores[20]:.4f}",
            color=color,
            weight="bold",
            va="center",
            ha="center",
            fontsize=17,
        )
        bx.text(
            x, y - 0.073, f"from {scores[4]:.4f} on narrow", color=MUTED, ha="center", fontsize=9.5
        )
    bx.text(
        0,
        0.05,
        "Large numbers show wide-spacing RMSE after 24 updates.",
        color=MUTED,
        fontsize=10.5,
    )
    finish(
        fig,
        "gates.png",
        "Two separate sets of 192 switching paths. Gray lines pair the same seed. Time scaling raises GRU retention to the elapsed time in nominal units.",
    )


def alias_floor():
    table = read(OUT / "alias_population.csv")
    x, lo, hi = np.array(
        [[float(r[k]) for k in ("duration", "extra_turn", "extra_32_turns")] for r in table]
    ).T
    empirical = np.array(
        [[float(r["duration"]), float(r["empirical"])] for r in table if r["empirical"]]
    )
    assert len(empirical) == 3 and hi[::32].max() == 0 and lo[32::1024].max() == 0
    fig = page(
        "A larger change in timing can be easier to predict",
        "Two oscillators agree at every training time. Between those times, even an ideal shared predictor can have substantial error.",
        h=6.35,
    )
    ax = fig.add_axes([0.083, 0.217, 0.395, 0.45])
    bx = fig.add_axes([0.565, 0.217, 0.39, 0.45])
    for a in (ax, bx):
        a.set_ylim(-0.018, 0.61)
        a.set_yticks([0, 0.2, 0.4, 0.6])
        a.grid(axis="y", color=RULE)
        a.set_xlabel("Interval relative to nominal spacing", labelpad=10, fontsize=10.5)
        a.tick_params(pad=6)
    ax.set_title("Train at 1× only  ·  one extra turn", loc="left", fontsize=13, pad=18)
    ax.set_ylabel("Minimum shared RMSE", fontsize=10.5, labelpad=8)
    ax.set_xlim(0.97, 3.03)
    ax.set_xticks([1, 1.5, 2, 2.5, 3])
    ax.plot(x[x >= 1], lo[x >= 1], color=ACCENT, lw=2.4)
    ax.scatter(*empirical.T, color=INK, zorder=5, s=44)
    ax.text(1.14, 0.534, "Population", weight="bold", fontsize=10, color=ACCENT)
    ax.annotate(
        "192 paths",
        xy=empirical[1],
        xytext=(1.62, 0.525),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=INK),
    )
    ax.annotate(
        "Identical again",
        xy=(2, 0.008),
        xytext=(2.38, 0.085),
        ha="center",
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=INK),
    )
    bx.set_title("Train at 31/32 and 33/32  ·  32 extra turns", loc="left", fontsize=13, pad=18)
    bx.set_xlim(0.966, 1.097)
    bx.set_xticks(np.arange(31, 36) / 32, ["31/32", "1", "33/32", "34/32", "35/32"])
    bx.axvspan(31 / 32, 33 / 32, color=INK, alpha=0.04)
    bx.plot(x[x <= 35 / 32], hi[x <= 35 / 32], color=WARM, lw=2.4)
    bx.scatter([31 / 32, 33 / 32], [0, 0], color=INK, zorder=5, s=42)
    bx.text(
        1 + 1 / 64,
        0.552,
        f"{hi[x == 1 + 1 / 64][0]:.3f}",
        ha="center",
        color=WARM,
        weight="bold",
        fontsize=10.5,
    )
    bx.text(1.0625, 0.552, "Population", ha="center", color=WARM, weight="bold", fontsize=10)
    finish(
        fig,
        "alias_floor.png",
        "Curves give the minimum root mean squared error over both laws, 24 commands and two coordinates. Dots on the right mark the two training times.",
    )


def ordering():
    from transport import schedule

    fig = page(
        "The same learned steps work better in a different order",
        "Predicting 1.125 nominal intervals takes 15 forward steps and 13 reverse steps. Interleaving them keeps intermediate times close to the target.",
        h=6.5,
    )
    ax = fig.add_axes([0.086, 0.235, 0.37, 0.44])
    ax.set_title("Two paths to the same time", loc="left", pad=20, fontsize=13)
    ax.set_xlabel("Operation in the compound update", labelpad=9, fontsize=10.5)
    ax.set_ylabel("Elapsed time in nominal intervals", labelpad=8, fontsize=10.5)
    seq = schedule(36)
    ax.set_xticks([0, 7, 14, 21, 28])
    ax.set_xlim(-0.5, 28.5)
    ax.set_ylim(-0.4, 16)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.tick_params(pad=6)
    ax.grid(axis="y", color=RULE)
    for values, color in ((sorted(seq, reverse=True), WARM), (seq, ACCENT)):
        ys = np.cumsum([0, *values]) / 32
        assert ys[-1] == 1.125 and len(ys) == 29
        ax.plot(ys, color=color, marker="o", ms=3.7, lw=1.75)
    ax.text(2.1, 12.9, "All forward steps first", fontsize=10.5, color=WARM, weight="bold")
    ax.text(9.4, 3.35, "Interleaved", color=ACCENT, weight="bold", fontsize=10.5)
    ax.text(16, 14.1, "14.53×", color=WARM, fontsize=10.5)

    bx = fig.add_axes([0.535, 0.225, 0.428, 0.45])
    bx.set_title("Mean joint error across 12 training seeds", loc="left", pad=20, fontsize=13)
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 5)
    bx.axis("off")
    for pos, label, color in (
        (0, "Model", MUTED),
        (0.265, "Time", MUTED),
        (0.513, "Grouped", WARM),
        (0.724, "Interleaved", ACCENT),
        (0.932, "Gain", MUTED),
    ):
        bx.text(
            pos,
            4.52,
            label,
            color=color,
            ha="left" if not pos else "center",
            weight="bold",
            fontsize=10,
        )
    rows = read(OUT / "transport_scores/orders.csv")
    assert len(rows) == 4
    for i, row in enumerate(sorted(rows, key=lambda r: (r["model"], r["shift"] == "half"))):
        y = 3.79 - 0.84 * i
        a, b = float(row["forward"]), float(row["balanced"])
        assert row["passes"] == "True" and row["wins"] == "12"
        bx.axhline(y + 0.42, color=RULE, lw=1)
        bx.text(
            0, y, "Affine" if row["model"] == "linear" else "Nonlinear", fontsize=10.5, va="center"
        )
        for pos, value, clr in (
            (0.265, "1.125×" if row["shift"] == "near" else "1.5×", INK),
            (0.513, f"{a:.5f}", INK),
            (0.724, f"{b:.5f}", ACCENT),
            (0.932, f"{1 - b / a:.0%}", ACCENT),
        ):
            bx.text(
                pos,
                y,
                value,
                color=clr,
                ha="center",
                va="center",
                weight="bold" if pos == 0.932 else "normal",
                fontsize=10.5,
            )
    bx.text(
        0,
        0.31,
        "Interleaving reduced error in all 12 pairs in every row.",
        fontsize=10.5,
        color=MUTED,
    )
    finish(
        fig,
        "ordering.png",
        "The matrices and number of steps are fixed within each comparison. RMSE averages two oscillators and 192 shared paths. Lower is better.",
    )


def queries():
    names = {
        "swiglu": "SwiGLU",
        "unit": "GRU",
        "power": "Timed GRU",
        "liquid": "Feedback",
        "two_stage": "Two stage",
    }
    a = read(OUT / "input_scores/summary.csv")
    b = read(OUT / "query_context/summary.csv")
    points = {
        (r["model"], r.get("method", r.get("cohort"))): float(r["joint"])
        for r in a + b
        if r["shift"] == "half"
    }
    floor = next(float(row["floor"]) for row in a if row["shift"] == "half")
    assert abs(floor - 0.4333) < 1e-4
    fig = page(
        "A small model can recover timing information from a Transformer",
        "Each teacher generates 32 trajectories. Four affine maps fitted to its predictions can be composed to reach a new time.",
        h=6.5,
    )
    ax = fig.add_axes([0.109, 0.22, 0.381, 0.443])
    ax.set_title("Joint RMSE at 1.5× time", loc="left", pad=39, fontsize=13)
    ax.set_xscale("log")
    ax.set_xlim(0.027, 3.1)
    ax.set_ylim(-0.5, 4.55)
    ax.set_yticks(range(4, -1, -1), names.values())
    ax.set_xticks(
        [0.03, 0.06, 0.1, 0.2, 0.5, 1, 2], ["0.03", "0.06", "0.1", "0.2", "0.5", "1", "2"]
    )
    ax.minorticks_off()
    ax.set_xlabel("Mean error on a log scale, lower is better", fontsize=10.5, labelpad=10)
    ax.tick_params(pad=7)
    ax.grid(axis="x", color=RULE)
    for i, model in enumerate(names):
        ax.plot(
            [points[model, "self"], points[model, "scaled"]],
            [4 - i] * 2,
            lw=2.6,
            color=RULE,
            zorder=1,
        )
    for key, label, col, marker in (
        ("self", "Student", ACCENT, "o"),
        ("raw", "Raw teacher", INK, "s"),
        ("scaled", "Scaled teacher", WARM, "^"),
    ):
        ax.scatter(
            [points[m, key] for m in names],
            range(4, -1, -1),
            label=label,
            color=col,
            s=67,
            marker=marker,
            zorder=3,
        )
    ax.legend(
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.01),
        frameon=False,
        fontsize=10.5,
        handletextpad=0.25,
        columnspacing=1.5,
    )
    ax.axvline(floor, color=MUTED, lw=1.4, ls="--")
    ax.text(
        floor * 0.94,
        1.95,
        "Regular-grid bound",
        rotation=90,
        ha="right",
        va="center",
        fontsize=9.5,
        color=MUTED,
        backgroundcolor="white",
    )

    bx = fig.add_axes([0.545, 0.22, 0.423, 0.443])
    bx.set_title("How the student gets its examples matters", loc="left", pad=39, fontsize=13)
    bx.set_xlim(0, 1)
    bx.set_ylim(-0.5, 4.55)
    bx.axis("off")
    cols = [
        (0, "Teacher", None),
        (0.291, "Self", "self"),
        (0.466, "Shuffle", "shuffle"),
        (0.641, "Reset", "reset"),
        (0.798, "Fresh", "fresh"),
        (0.953, "Uniform", "uniform"),
    ]
    for x, label, key in cols:
        color = ACCENT if key == "self" else MUTED
        bx.text(
            x,
            4.93,
            label,
            weight="bold",
            ha="center" if key else "left",
            color=color,
            fontsize=10,
            va="center",
        )
    for i, (m, label) in enumerate(names.items()):
        bx.axhline(4.5 - i, color=RULE)
        bx.text(0, 4 - i, label, fontsize=10.5, va="center")
        for x, _, key in cols[1:]:
            bx.text(
                x,
                4 - i,
                f"{points[m, key]:.3f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color=ACCENT if key == "self" else INK,
                weight="bold" if key == "self" else "normal",
            )
    bx.text(
        0,
        -1.26,
        "All students on the right use 768 scaled-teacher responses.",
        fontsize=10.1,
        color=MUTED,
    )
    finish(
        fig,
        "queries.png",
        "Each row averages 12 seeds on two oscillators. Shuffle and reset reuse the same inputs. Fresh and uniform use one-token contexts at new states.",
    )


def silver():
    rows = read(OUT / "silver_official/summary.csv")
    means = {(r["model"], int(r["length"]), r["split"]): 1000 * float(r["mean"]) for r in rows}
    assert len(means) == 272
    fig = page(
        "A small nonlinear regression wins on the measured circuit",
        "Silverbox high-amplitude tail, 8,475 samples. Every model starts from zero and receives excitation only. Lower error is better.",
        h=6.5,
    )
    ax = fig.add_axes([0.081, 0.24, 0.365, 0.445])
    ax.set_title("Giving each predictor more history", loc="left", fontsize=13, pad=20)
    ax.set_xlim(-0.13, 3.76)
    ax.set_ylim(0, 34)
    ax.set_xticks(range(4), ["64", "256", "1,024", "Full"])
    ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_ylabel("Mean tail RMSE (mV)", labelpad=9, fontsize=10.5)
    ax.set_xlabel("Samples per reset window", labelpad=9, fontsize=10.5)
    ax.tick_params(pad=7)
    ax.grid(axis="y", color=RULE)
    for m, c, ls in (("gru", MUTED, "--"), ("nonlinear", WARM, "-"), ("narx", ACCENT, "-")):
        ys = [means[m, k, "tail"] for k in (64, 256, 1024, 0)]
        ax.plot(range(4), ys, c=c, marker="o", ms=5, lw=2.35, ls=ls)
        ax.text(
            3.12,
            ys[-1] + (0.5 if m == "gru" else -0.4 if m == "nonlinear" else 0.5),
            f"{ys[-1]:.2f}",
            color=c,
            weight="bold",
            va="center",
            fontsize=10,
        )
    for x, y, label, c in (
        (1.56, 29, "Transformer GRU", MUTED),
        (1.24, 18.5, "Nonlinear pair", WARM),
        (0.05, 7, "NARX", ACCENT),
    ):
        ax.text(x, y, label, color=c, weight="bold", fontsize=10.5)
    bx = fig.add_axes([0.53, 0.22, 0.43, 0.465])
    bx.set_title("Uninterrupted prediction", loc="left", fontsize=13, pad=20)
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 7.7)
    bx.axis("off")
    for x, label in [(0, "Model"), (0.52, "Prefix"), (0.73, "Tail"), (0.934, "Arrow")]:
        bx.text(
            x,
            7.34,
            label,
            weight="bold",
            color=MUTED,
            fontsize=10,
            ha="left" if not x else "center",
        )
    for i, (m, name, color) in enumerate(
        (
            ("narx", "Nonlinear ARX", ACCENT),
            ("nonlinear", "Nonlinear pair", WARM),
            ("liquid", "Full feedback", INK),
            ("square_integral", "Integrated square", INK),
            ("gru", "Transformer GRU", INK),
            ("point_gru", "Point GRU", INK),
            ("arx", "Linear ARX", INK),
        )
    ):
        y = 6.6 - 0.94 * i
        bx.axhline(y + 0.46, color=RULE, lw=1)
        bx.text(0, y, name, va="center", fontsize=10.5, color=color)
        for x, split in [(0.52, "prefix"), (0.73, "tail"), (0.934, "arrow")]:
            bx.text(
                x,
                y,
                f"{means[m, 0, split]:.2f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color=color,
                weight="bold" if split == "tail" else "normal",
            )
    finish(
        fig,
        "silver.png",
        "Neural means use 12 seeds per model. Regression references are deterministic. The prefix and tail partition the same arrow record. All scores are in mV.",
    )


def balancing():
    data = read(OUT / "balancing/summary.csv")
    groups = {(r["source"], r["method"], r["shift"]): r for r in data}
    assert len(groups) == 210
    fig = page(
        "A backward step can expose a hidden instability",
        "The same 144 fitted models receive commands at new intervals. Each true system has two states. Reduction uses only the fitted weights.",
        h=6.45,
    )
    ax = fig.add_axes([0.074, 0.225, 0.395, 0.435])
    ax.set_title("Unusable path banks out of 144", loc="left", pad=19, fontsize=14)
    names = ("id", "inside", "near", "half", "double", "far", "mixed")
    labels = ("Fitted", "1×", "1.125×", "1.5×", "2×", "4.5×", "Mixed")
    for i, (m, label, color) in enumerate(
        [
            ("original", "Original", INK),
            ("cut1", "Keep ≥ 0.1%", WARM),
            ("cut10", "Keep ≥ 1%", ACCENT),
        ]
    ):
        y = [int(groups["all", m, k]["unusable"]) for k in names]
        if i == 2:
            assert max(y) == 0
            ax.scatter(range(7), y, color=color, label=label, zorder=4, s=34)
        else:
            bars = ax.bar(np.arange(7) + (i - 0.5) * 0.32, y, width=0.31, label=label, color=color)
            ax.bar_label(
                bars, labels=[str(v) if v else "" for v in y], color=color, fontsize=10, padding=3
            )
    ax.set_xticks(range(7), labels, fontsize=10)
    ax.set_yticks(range(0, 81, 20))
    ax.set_ylim(-2, 85)
    ax.tick_params(pad=7)
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(
        [handles[i] for i in (1, 2, 0)],
        [labs[i] for i in (1, 2, 0)],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.13),
        frameon=False,
        fontsize=10,
    )
    bx = fig.add_axes([0.545, 0.225, 0.415, 0.435])
    bx.set_title("Median RMSE at 1× and 2×", loc="left", pad=19, fontsize=14)
    bx.axis("off")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 6)
    for x, title in zip(
        (0, 0.40, 0.66, 0.94), ("States", "1× original", "1× reduced", "2× original"), strict=True
    ):
        bx.text(
            x,
            5.53,
            title,
            ha="right" if x else "left",
            va="center",
            weight="bold",
            color=MUTED,
            fontsize=11,
        )
    for i, d in enumerate([2, 3, 4, 8]):
        y = 4.5 - 1.05 * i
        bx.axhline(y + 0.54, color=RULE, lw=1)
        bx.text(0.01, y, str(d), va="center", weight="bold", fontsize=12)
        for x, m, k, color in [
            (0.4, "original", "inside", WARM),
            (0.66, "cut10", "inside", ACCENT),
            (0.94, "original", "double", INK),
        ]:
            val = float(groups["rank" + str(d), m, k]["median"])
            label = f"{val:.2e}" if val > 1e4 else f"{val:,.3g}" if val >= 1 else f"{val:.6f}"
            bx.text(
                x,
                y,
                label,
                ha="right",
                va="center",
                color=color,
                weight="bold" if x == 0.66 else "normal",
                fontsize=11.5,
            )
    bx.text(
        0.0,
        0.18,
        "1× needs inverse updates. 2× uses two forward updates.",
        color=MUTED,
        fontsize=10.5,
    )
    finish(
        fig,
        "balancing.png",
        "An unusable bank has a nonfinite prediction or RMSE above 10 times the zero predictor. A 1% relative singular value cutoff retained two states in every fit.",
    )


def fractional():
    folder = OUT / "fractional_replication_scores"
    summary = read(folder / "summary.csv")
    vals = {(r["task"][6:], r["model"], r["rule"], r["split"]): float(r["rmse"]) for r in summary}
    rows = [r for r in read(folder / "contrasts.csv") if r["family"] == "matched"]
    assert len(rows) == 16 and sum(r["passes"] == "True" for r in rows) == 12
    fig = page(
        "Changing the clock on a frozen recurrent model",
        "Every training command lasted one time step. At 1.5 steps, quadratic interpolation passed both matched comparisons on three of four systems.",
        h=6.7,
    )
    ax = fig.add_axes([0.158, 0.213, 0.325, 0.476])
    ax.set_title("RMSE reduction at equal cell calls", loc="left", pad=21, fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    ax.axvline(0, color=MUTED, lw=1)
    tasks = ["cascade", "oscillator", "duffing", "relay"]
    labels = []
    for j, (r, label, color, marker) in enumerate(
        [("blend", "vs linear blend", INK, "o"), ("remainder", "vs remainder", ACCENT, "D")]
    ):
        part = [x for x in rows if x["baseline"].endswith("/" + r)]
        x = [1 - float(a["candidate"]) / float(a["control"]) for a in part]
        ax.scatter(
            np.array(x) * 100,
            np.arange(8) + (0.125 if j == 0 else -0.125),
            s=48,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
        if not labels:
            labels = [
                a["task"][6:].capitalize()
                + " · "
                + ("GRU" if a["model"].startswith("gru/") else "feedback")
                for a in part
            ]
    for i in (1.5, 3.5, 5.5):
        ax.axhline(i, color=RULE, lw=0.8)
    ax.set_ylim(7.56, -0.56)
    ax.set_yticks(range(8), labels, fontsize=10)
    ax.set_xlim(-5, 65)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60], [f"{i}%" for i in range(0, 61, 10)], fontsize=10)
    ax.tick_params(pad=7)
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=10)
    bx = fig.add_axes([0.548, 0.213, 0.414, 0.476])
    bx.set_title("Feedback model and a physical prior", loc="left", pad=21, fontsize=14)
    bx.axis("off")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 7)
    for x, title in zip(
        [0, 0.397, 0.595, 0.762, 0.989],
        ["System", "Linear", "Quadratic", "Cubic", "Damped"],
        strict=True,
    ):
        bx.text(
            x,
            6.55,
            title,
            ha="right" if x else "left",
            va="center",
            weight="bold",
            color=MUTED,
            fontsize=10.5,
        )
    for i, t in enumerate(tasks):
        y = 5.45 - 1.1 * i
        bx.axhline(y + 0.55, color=RULE, lw=1)
        bx.text(0, y, t.capitalize(), va="center", fontsize=11)
        e = [vals[t, "liquid", r, "extended"] for r in ("blend", "quadratic", "cubic")] + [
            vals[t, "damped", "native", "extended"]
        ]
        for x, v in zip([0.397, 0.595, 0.762, 0.989], e, strict=True):
            bx.text(
                x,
                y,
                f"{v:.4f}",
                va="center",
                ha="right",
                fontsize=11,
                weight="bold" if v == min(e) else "normal",
                color=ACCENT if v == min(e) else INK,
            )
    bx.text(
        0,
        0.83,
        "Cubic uses three cell calls. Damped is separately trained.",
        color=MUTED,
        fontsize=10.5,
    )
    bx.text(
        0,
        0.28,
        "Each column reports mean RMSE at 1.5 steps. Lower is better.",
        color=MUTED,
        fontsize=10.5,
    )
    finish(
        fig,
        "fractional.png",
        "Left, the difference of mean errors divided by the comparator mean, across 12 paired seeds per system. Both controls use two evaluations of the same frozen cell.",
    )


def orders():
    folder = OUT / "latent_orders_scores"
    rows = read(folder / "scores.csv")
    group = [r for r in rows if r["shift"] == "half" and r["noise"] == "0.01"]
    fig = page(
        "Estimating the rotation removes most timing errors",
        "Each dot is one newly fitted system with noisy training labels. Only one state coordinate is observed. The test command lasts 1.5 steps.",
        h=6.5,
    )
    ax = fig.add_axes([0.078, 0.23, 0.42, 0.45])
    ax.set_title("RMSE by physical dimension", loc="left", pad=18, fontsize=14)
    colors = [INK, ACCENT, WARM]
    methods = [
        ("slow", "No turn correction"),
        ("phase", "Corrected"),
        ("labels_phase", "Regression"),
    ]
    for i, (m, label) in enumerate(methods):
        for j, n in enumerate(["1", "3", "4", "6"]):
            errs = sorted(float(r["rmse"]) for r in group if r["order"] == n and r["model"] == m)
            assert len(errs) == 12
            x = j + (i - 1) * 0.245
            ax.scatter(
                x + np.linspace(-0.054, 0.054, 12),
                errs,
                s=17,
                color=colors[i],
                alpha=0.65,
                label=label if not j else None,
            )
            ax.plot([x - 0.074, x + 0.074], [np.median(errs)] * 2, lw=2.5, color=colors[i])
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_ylim(1.0e-5, 1.1)
    ax.set_yticks(
        [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1], ["0.00001", "0.0001", "0.001", "0.01", "0.1", "1"]
    )
    ax.set_xticks(range(4), ["1 state", "3 states", "4 states", "6 states"])
    ax.grid(axis="y", color=RULE)
    ax.tick_params(pad=7, labelsize=10)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.115),
        ncol=3,
        columnspacing=1,
        fontsize=10,
        frameon=False,
        handletextpad=0,
    )
    bx = fig.add_axes([0.55, 0.23, 0.409, 0.45])
    bx.axis("off")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 6)
    bx.set_title("The largest errors change the ranking", loc="left", pad=18, fontsize=14)
    for x, title in zip(
        (0, 0.57, 0.776, 0.986), ("Predictor", "Median", "Mean", "Worst"), strict=True
    ):
        bx.text(
            x,
            5.58,
            title,
            ha="right" if x else "left",
            va="center",
            weight="bold",
            fontsize=10.5,
            color=MUTED,
        )
    for j, (m, title, color) in enumerate(
        [
            ("continuous", "Continuous fit", INK),
            ("slow", "No turn correction", INK),
            ("cut10", "Signed powers", INK),
            ("phase", "Corrected", ACCENT),
            ("labels_phase", "Regression", WARM),
        ]
    ):
        v = [float(r["rmse"]) for r in group if r["model"] == m]
        assert len(v) == 48
        y = 4.6 - j * 0.957
        bx.axhline(y + 0.492, color=RULE, lw=1)
        bx.text(0, y, title, va="center", color=color, fontsize=11)
        for x, w in zip([0.57, 0.776, 0.986], [np.median(v), np.mean(v), np.max(v)], strict=True):
            bx.text(
                x,
                y,
                f"{w:.5f}",
                ha="right",
                va="center",
                fontsize=11,
                color=color,
                weight="bold" if (w < 0.001 or (m == "labels_phase" and x > 0.6)) else "normal",
            )
    finish(
        fig,
        "orders.png",
        "Bars mark medians. The turn correction follows a reduction computed from the eight-state weights. Regression uses the first five labels and the true dimension.",
    )


def drive():
    root = OUT / "drive_scores"
    trials = read(root / "pairs.csv")
    tests = read(root / "contrasts.csv")
    assert len(tests) == 16 and all(r["passes"] == "False" for r in tests)
    fig = page(
        "The synthetic interpolation gain failed on measured speeds",
        "The motors held a voltage for 100 ms. Each model saw coarse labels only. The test uses 160 intermediate readings from two later input records.",
        h=6.5,
    )
    names = [
        ("gru_odd", "Attention GRU"),
        ("liquid_odd", "Attention feedback"),
        ("point_gru", "Point GRU"),
        ("point_liquid", "Point feedback"),
    ]
    for j, (base, name) in enumerate(
        [
            ("signed_linear", "Against linear interpolation"),
            ("signed_centered", "Against centered cubic"),
        ]
    ):
        ax = fig.add_axes([0.193 + j * 0.411, 0.275, 0.341, 0.39])
        ax.set_title(name, pad=25, loc="left", fontsize=14)
        ax.axvline(0, color=INK, lw=1.15)
        ax.set_xlim(-0.028, 0.033)
        ax.set_yticks(range(4), [a[1] for a in names] if j == 0 else [])
        ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
        ax.tick_params(pad=7)
        ax.set_ylim(3.48, -0.55)
        ax.grid(axis="x", color=RULE)
        ax.set_axisbelow(True)
        for i, (m, _) in enumerate(names):
            g = [r for r in trials if r["model"] == m and r["baseline"] == base]
            assert len(g) == 12
            z = np.array([float(r["main"]) for r in g])
            good = int((z > 0).sum())
            high = next(r for r in tests if r["model"] == m and r["baseline"] == base)
            lo, hi = [float(high[k]) for k in ("low", "high")]
            ax.scatter(
                z,
                np.linspace(i - 0.14, i + 0.14, 12),
                s=18,
                c=np.where(z > 0, ACCENT, WARM),
                alpha=0.67,
            )
            ax.plot([lo, hi], [i, i], color=INK, lw=2.5)
            ax.scatter([z.mean()], [i], marker="D", s=36, color=INK, zorder=4)
            ax.text(0.032, i, f"{good}/12", va="center", ha="right", fontsize=10, weight="bold")
            assert z.min() > -0.028 and z.max() < 0.021
        ax.text(0.032, -0.59, "Wins", color=MUTED, ha="right", fontsize=10, weight="bold")
        ax.set_xlabel("RMSE reduction from switching to quadratic", labelpad=10, fontsize=11)
    fig.text(
        0.193,
        0.121,
        "Each dot is a paired seed. Diamonds show means and lines show individual 95% intervals. Positive values favor quadratic.",
        fontsize=10.8,
        color=INK,
    )
    finish(
        fig,
        "drive.png",
        "Interpolation precedes the magnitude readout. One attention feedback fit failed the coarse validation check. All seeds are shown. The two records come from one device.",
    )


def pulse():
    src = OUT / "resonance_replication_scores/scores.csv"
    primary = [r for r in read(src) if r["task"] == "kick_nonlinear" and r["precision"] == "32"]
    other = [
        r
        for r in read(OUT / "resonance_replication_stress/scores.csv")
        if r["bits"] == "32" and r["cycles"] == "90"
    ]
    fig = page(
        "An early pulse can survive in one test and vanish in another",
        "Twelve nonlinear systems    /    Each model was trained on random 24-command sequences. Both tests use alternating switches.",
        h=6.7,
    )
    ax = fig.add_axes([0.09, 0.265, 0.37, 0.39])
    bx = fig.add_axes([0.575, 0.265, 0.37, 0.39])
    n = [1, 4, 8, 12, 16, 24, 32, 48]
    levels = [4, 9, 14, 19]
    controls = [
        ("gru", "GRU hybrid", INK, "o"),
        ("liquid", "Feedback hybrid", "#7E6FA9", "s"),
        ("free_nl", "Matrix, exponential weights", WARM, "^"),
        ("free16", "Matrix, squared weights", ACCENT, "D"),
    ]
    for m, name, color, mark in controls:
        scores = [r for r in primary if r["model"] == m]

        def mean(rows, k):
            assert len(rows) == 12 and len({r["seed"] for r in rows}) == 12
            return np.mean([float(r[k]) for r in rows])

        y = [
            mean([r for r in scores if r["split"] == "pulse" + str(step)], "terminal") for step in n
        ]
        ax.plot(n, y, marker=mark, color=color, lw=2.2, ms=5, label=name)
        y = [
            mean([r for r in other if r["model"] == m and r["exponent"] == str(k)], "both_signs")
            for k in levels
        ]
        bx.plot(levels, np.array(y) * 100, marker=mark, color=color, lw=2.2, ms=5)
        if m == "free16":
            assert round(384 * y[-1]) == 5
            bx.annotate(
                "5 of 384 pairs",
                (19, 100 * y[-1]),
                xytext=(15.9, 21),
                ha="center",
                fontsize=10.5,
                color=ACCENT,
                weight="bold",
                arrowprops=dict(arrowstyle="-", color=ACCENT),
            )
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.tick_params(pad=6)
    ax.set_title("One pulse from rest", loc="left", fontsize=14, pad=22)
    ax.set_yscale("log")
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
    ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.tick_params(axis="y", which="minor", left=False)
    ax.set_xlabel("Cycles after a shrinking initial pulse", labelpad=9)
    ax.set_ylabel("Mean terminal RMSE", labelpad=10)
    bx.set_title("After a common recentering input", loc="left", fontsize=14, pad=22)
    bx.set_xticks(levels, [r"$2^{-" + str(i) + "}$" for i in levels])
    bx.set_yticks(np.arange(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
    bx.set_ylim(-3, 105)
    bx.set_ylabel("Pairs with both signs correct", labelpad=10)
    bx.set_xlabel("Largest change to an early command", labelpad=9)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.082),
        ncol=4,
        frameon=False,
        fontsize=10.6,
    )
    finish(
        fig,
        "pulse.png",
        "Right panel uses a common 90-cycle continuation chosen with the true equations. A regression that knows those equations gets all signs right at every spacing.",
    )


def rounding():
    original = OUT / "resonance_replication_twins"
    recheck = OUT / "resonance_replication_recheck"
    trials = read(original / "scores.csv")
    passed = {r["seed"] for r in trials if r["certified"] == "True"}
    rows = [r for r in read(original / "paths.csv") if r["seed"] in passed] + read(
        recheck / "paths.csv"
    )
    seeds = sorted({r["seed"] for r in rows})
    assert len(passed) == 11 and len(seeds) == 12
    cycles = np.arange(193)
    curves = []
    for seed in seeds:
        data = {
            int(r["index"]): abs(float(r["q_a"]) - float(r["q_b"])) / 2
            for r in rows
            if r["seed"] == seed
        }
        assert len(data) == 391
        curves.append([data[6 + 2 * k] for k in cycles])
    curves = np.array(curves)
    assert curves[:, -1].min() > 1 / 3
    scores = read(OUT / "excitation/scores.csv")
    fig = page(
        "A shared history can hide a measurable difference",
        "In each of 12 pairs, two systems agreed on all 589,824 rounded training labels. A shared test input separated them.",
        h=6.9,
    )
    ax = fig.add_axes([0.092, 0.275, 0.405, 0.40])
    ax.set_title("With a fixed training set", loc="left", fontsize=14, pad=22)
    ax.fill_between(cycles, curves.min(0), curves.max(0), color=ACCENT, alpha=0.12)
    for y in curves:
        ax.plot(cycles, y, color=ACCENT, alpha=0.28, lw=1)
    ax.plot(cycles, np.median(curves, axis=0), color=ACCENT, lw=2.7)
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 5)
    ax.set_yticks(
        10.0 ** np.arange(-15, 1, 3),
        [r"$10^{" + str(i) + "}$" if i else "1" for i in range(-15, 1, 3)],
    )
    ax.set_xticks([0, 48, 96, 144, 192])
    ax.set_xlim(0, 192)
    ax.set_ylabel("Minimum paired RMSE", labelpad=7)
    ax.set_xlabel("Growth cycles after cancellation", labelpad=7)
    ax.text(
        0.97,
        0.12,
        "Median and range of 12 pairs",
        transform=ax.transAxes,
        ha="right",
        color=ACCENT,
        fontsize=10,
    )
    bx = fig.add_axes([0.605, 0.275, 0.35, 0.40])
    bx.set_title("With a choice of new probes", loc="left", fontsize=14, pad=22)
    stages = ["passive", "one", "two", "three"]
    for j, stage in enumerate(stages):
        z = [
            max(float(r[f + "_width"]) for f in ("d", "g", "eta"))
            for r in scores
            if r["stage"] == stage and r["sensor"] == "ideal"
        ]
        assert len(z) == 160 and min(z) > 0
        c = MUTED if not j else ACCENT
        bx.plot([j, j], [min(z), max(z)], lw=2, color=c)
        bx.scatter([j], [np.median(z)], marker="D", s=58, color=c, zorder=5)
    bx.set_xticks(range(4), ["Fixed", "Round 1", "Round 2", "Round 3"])
    bx.set_yscale("log")
    bx.set_ylim(1e-25, 1e-4)
    bx.set_yticks(
        10.0 ** np.arange(-24, -4, 4), [r"$10^{" + str(i) + "}$" for i in range(-24, -4, 4)]
    )
    bx.set_xlim(-0.4, 3.4)
    bx.set_ylabel("Widest parameter interval", labelpad=7)
    bx.set_xlabel("Median and range on 160 systems", labelpad=7)
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.tick_params(pad=6)
    fig.text(
        0.092,
        0.13,
        "The last round uniquely identified 160/160 systems with rounding only at the sensor. With intermediate rounding it identified 0/160.",
        color=INK,
        fontsize=11,
        weight="bold",
    )
    finish(
        fig,
        "rounding.png",
        "The two panels use different experiments. The right panel assumes the oscillator equations are known. Fixed and three-round designs each use 52 labels per system.",
    )


def symmetry():
    data = [
        r
        for r in read(OUT / "driven_replication_scores/scores.csv")
        if r["precision"] == "32" and r["split"] == "pulse32"
    ]
    fig = page(
        "Preserving rest helps a GRU hold a small pulse",
        "Terminal RMSE after 32 cycles. Each small dot represents a system, and each diamond marks the mean over 12 systems.",
        h=6.9,
    )
    models = [
        ("gru", "GRU"),
        ("odd_gru", "GRU, symmetric"),
        ("liquid", "Feedback"),
        ("odd_liquid", "Feedback, symmetric"),
        ("raw_radial", "Radial flow"),
        ("odd_radial", "Radial flow, symmetric"),
        ("raw_damped", "Damped matrices"),
        ("odd_damped", "Damped, symmetric"),
        ("free16", "12-parameter control"),
    ]
    for col, (task, name) in enumerate(
        (("kick_linear", "Linear dynamics"), ("kick_nonlinear", "Nonlinear dynamics"))
    ):
        ax = fig.add_axes([0.205 + col * 0.392, 0.243, 0.34, 0.452])
        rows = [r for r in data if r["task"] == task]
        zero = float(
            next(r for r in read(OUT / "driven_replication/contrasts.csv") if r["task"] == task)[
                "zero"
            ]
        )
        ax.axvline(zero, color=MUTED, lw=1.4, ls="--")
        ax.set_title(name, loc="left", pad=22, fontsize=14)
        for i, (key, label) in enumerate(models):
            values = [float(r["terminal"]) for r in rows if r["model"] == key]
            assert len(values) == 12 and min(values) > 0
            color = WARM if i == 8 else ACCENT if i % 2 else INK
            ax.scatter(
                values,
                i + np.linspace(-0.13, 0.13, 12),
                s=17,
                color=color,
                alpha=0.40,
                linewidths=0,
            )
            ax.scatter(
                np.mean(values),
                i,
                s=50,
                marker="D",
                color=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            ax.text(
                1.02,
                i,
                f"{np.mean(values):.4f}" if np.mean(values) < 0.01 else f"{np.mean(values):.3f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                fontsize=10,
            )
        for j in (1.5, 3.5, 5.5, 7.5):
            ax.axhline(j, color=RULE, lw=0.8, zorder=0)
        ax.set_yticks(range(9), [n for _, n in models] if col == 0 else [""] * 9)
        ax.set_ylim(8.6, -0.65)
        ax.set_xscale("log")
        ax.set_xlim(0.00012, 10)
        ax.set_xticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
        ax.set_xlabel("Terminal error, lower is better", labelpad=8)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.grid(axis="x", color=RULE)
        ax.set_axisbelow(True)
    fig.text(
        0.039,
        0.119,
        "Dashed lines show the zero predictor. Symmetric radial and damped models over-amplified the linear signal.",
        color=INK,
        weight="bold",
        fontsize=11,
    )
    finish(
        fig,
        "symmetry.png",
        "The 12-parameter model has a stronger prior. The paired tests compare ordinary and symmetric versions within each of the four neural families.",
    )


def signs():
    fixed = OUT / "sign_witness"
    pairs = read(fixed / "predictions.csv")
    summary = json.loads((fixed / "result.json").read_text())
    data = [r for r in read(OUT / "sign_feedback/scores.csv") if float(r["disturbance"]) == 0]
    assert len(pairs) == 65 and summary["largest"] == 1_066_213
    fig = page(
        "What changes when the next command depends on one bit?",
        "Each experiment records 924 signs. A fixed script leaves very different forecasts possible. Feedback narrows the range of compatible systems.",
        h=6.9,
    )
    ax = fig.add_axes([0.077, 0.27, 0.37, 0.405])
    bx = fig.add_axes([0.565, 0.27, 0.383, 0.405])
    ax.set_title("Same signs on a fixed script", loc="left", fontsize=14, pad=21)
    ax.plot([float(r["half_gap"]) for r in pairs], color=WARM, lw=2.4)
    ax.set_xlim(0, 64)
    ax.set_xticks(np.arange(0, 65, 16))
    ax.set_ylim(0, 0.34)
    ax.set_yticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    ax.set_xlabel("Growth cycles in the forecast", labelpad=8)
    ax.set_ylabel("Minimum paired RMSE", labelpad=9)
    ax.annotate(
        f"{summary['observed_floor']:.3f}",
        xy=(64, summary["observed_floor"]),
        xytext=(57, 0.204),
        color=WARM,
        weight="bold",
        fontsize=12,
        arrowprops=dict(arrowstyle="-", color=WARM),
    )
    ax.text(
        0.34,
        0.405,
        "Two systems from a group of\n1,066,213 with identical signs",
        transform=ax.transAxes,
        color=INK,
        fontsize=10.5,
    )
    bx.set_title("Adaptive commands and noisy signs", loc="left", fontsize=14, pad=21)
    cycles = sorted({int(r["cycles"]) for r in data})
    for simulator, color, name in (
        ("True", ACCENT, "Exact state"),
        ("False", WARM, "Floating-point state"),
    ):
        rates = []
        for n in cycles:
            group = [r for r in data if r["exact"] == simulator and int(r["cycles"]) == n]
            assert len(group) == 736
            rates.append(100 * np.mean([r["covered"] == r["unique"] == "True" for r in group]))
        bx.plot(cycles, rates, color=color, lw=2.6, marker="o", markersize=5, label=name)
    bx.set_xticks([0, 64, 96, 128, 160, 192, 224])
    bx.set_xlim(-3, 227)
    bx.set_ylim(-4, 106)
    bx.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    bx.set_xlabel("Feedback cycles per probe", labelpad=8)
    bx.set_ylabel("Correct, unique triplets", labelpad=8)
    bx.legend(loc="upper left", frameon=False, fontsize=10.5)
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.tick_params(pad=5)
    fig.text(
        0.039,
        0.125,
        "All 736 exact transcripts yielded a unique answer. Allowing for small state errors restored coverage on the simulator but left ambiguity.",
        color=INK,
        fontsize=10.8,
        weight="bold",
    )
    finish(
        fig,
        "signs.png",
        "Left uses a particular pair and a common 131-command input. Right assumes exact dynamics while decoding 184 systems under four sensor conditions.",
    )


def stability():
    rollouts = read(OUT / "half_cycle/positions.csv")
    checks = read(OUT / "offgrid/contrasts.csv")
    assert len(checks) == 24 and sum(r["passes"] == "True" for r in checks) == 4
    fig = page(
        "Two ways to change the clock of a learned recurrence",
        "The staged rule preserves a distance bound for nonexpansive maps. The accuracy test includes ordinary learned cells with no such guarantee.",
        h=7.25,
    )
    ax = fig.add_axes([0.085, 0.273, 0.353, 0.416])
    bx = fig.add_axes([0.615, 0.273, 0.332, 0.416])
    ax.set_title("An exact nonlinear transition", loc="left", fontsize=14, pad=20)
    for key, c, name in (
        ("newton", WARM, "Newton quadratic"),
        ("staged", ACCENT, "Two calls, staged"),
    ):
        group = [r for r in rollouts if r["rule"] == key and r["exponent"] == "40"]
        assert len(group) == 321
        y = np.array([float(r["half_gap"]) for r in group])
        ax.plot(y, lw=2.5, color=c, label=name)
        if key == "newton":
            assert y[-1] > 0.34
        else:
            assert y.max() <= 2**-40
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 5)
    ax.set_xlim(0, 320)
    ax.set_yticks(
        10.0 ** np.arange(-12, 1, 3),
        [r"$10^{" + str(k) + "}$" if k else "1" for k in range(-12, 1, 3)],
    )
    ax.set_xticks([0, 80, 160, 240, 320])
    ax.set_xlabel("Half-duration commands", labelpad=9)
    ax.set_ylabel("Half the distance between two states", labelpad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    ax.grid(axis="y", color=RULE)
    bx.set_title("Accuracy on fitted models", loc="left", fontsize=14, pad=20)
    bx.axvline(0, color=MUTED, lw=1.3)
    labels = []
    for j, (base, method, color, mark) in enumerate(
        (
            ("newton2", "staged2", INK, "o"),
            ("newton4", "staged4", ACCENT, "s"),
            ("staged2", "staged4", WARM, "D"),
        )
    ):
        selected = [
            r for r in checks if r["baseline"].endswith(base) and r["model"].endswith(method)
        ]
        assert len(selected) == 8
        for i, r in enumerate(selected):
            if j == 0:
                task = {
                    "cascade": "Cascade",
                    "oscillator": "Oscillator",
                    "duffing": "Duffing",
                    "relay": "Relay",
                }[r["task"][6:]]
                labels.append(
                    task + "   /   " + ("GRU" if r["model"].startswith("gru") else "Feedback")
                )
            val = 100 * float(r["benefit"]) / float(r["control"])
            label = (
                ("2 calls vs Newton", "4 calls vs Newton", "4 vs 2 staged calls")[j]
                if i == 0
                else None
            )
            bx.scatter(
                val, i + 0.205 * (j - 1), marker=mark, s=34, color=color, label=label, zorder=4
            )
    for k in (1.5, 3.5, 5.5):
        bx.axhline(k, color=RULE, lw=1)
    bx.set_ylim(7.55, -0.55)
    bx.set_xlim(-13, 44)
    bx.set_xticks(range(-10, 41, 10), [f"{x}%" for x in range(-10, 41, 10)])
    bx.set_yticks(range(8), labels)
    bx.tick_params(axis="y", length=0, pad=8, labelsize=10)
    bx.set_xlabel("Reduction in RMSE at 1.5 steps", labelpad=9)
    bx.set_axisbelow(True)
    bx.grid(axis="x", color=RULE)
    fig.legend(
        *bx.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.6, 0.108),
        fontsize=11,
    )
    finish(
        fig,
        "stability.png",
        "Left uses an alternating input constructed for the quadratic rule. Right shows 12-seed means. Only the four large positive changes passed all comparison criteria.",
    )


def multirate():
    data = read(OUT / "multirate_scores/scores.csv")
    tests = read(OUT / "multirate_scores/contrasts.csv")
    assert len(data) == 5140 and sum(r["passes"] == "True" for r in tests) == 7
    names = [
        ("block_gru", "linear", "GRU, interpolate"),
        ("block_gru", "shift", "GRU, shift window"),
        ("fine_gru", "shift", "GRU, fine steps"),
        ("block_liquid", "linear", "Feedback, interpolate"),
        ("block_liquid", "shift", "Feedback, shift window"),
        ("fine_liquid", "shift", "Feedback, fine steps"),
        ("fine_affine", "shift", "Affine, fine steps"),
        ("fine_swiglu", "shift", "SwiGLU, fine steps"),
        ("fir", "shift", "Linear filter"),
        ("quadratic", "shift", "Quadratic kernel"),
    ]
    fig = page(
        "Shifting the input window helps when labels are sparse",
        "Predict missing temperatures on the final fifth of each record. All methods receive the past 48 commands only.",
        h=7.0,
    )
    for x, k, color in ((0.214, 2, MUTED), (0.471, 4, ACCENT)):
        fig.text(x, 0.736, f"●  Label every {k} samples", color=color, fontsize=11, weight="bold")
    fig.text(0.725, 0.736, "Lines span the fitting seeds", fontsize=11, color=MUTED)
    for j, (tag, label, lims) in enumerate(
        [
            ("dryer", "Laboratory dryer", (0.065, 0.30)),
            ("exchanger", "Heat exchanger", (0.398, 0.682)),
        ]
    ):
        ax = fig.add_axes([0.206 + j * 0.408, 0.2, 0.352, 0.433])
        ax.set_title(label, loc="left", pad=14, fontsize=13)
        ax.set_ylim(len(names) - 0.46, -0.62)
        ax.set_yticks(range(len(names)), [t for _, _, t in names] if not j else [])
        ax.tick_params(pad=7)
        ax.set_xlim(*lims)
        ax.set_xlabel("RMSE in recorded units   ·   lower is better", labelpad=9)
        ax.grid(axis="x", color=RULE)
        for sep in (2.5, 5.5, 7.5):
            ax.axhline(sep, color=RULE, lw=1)
        for k, color, offset in ((2, MUTED, -0.127), (4, ACCENT, 0.127)):
            for i, (model, rule, _) in enumerate(names):
                a = [
                    float(r["rmse"])
                    for r in data
                    if r["task"] == f"sparse_{tag}_{k}"
                    and r["rule"] == rule
                    and r["model"] == model
                    and r["chosen"] == "True"
                    and r["split"] == "missing"
                ]
                assert len(a) == (12 if i < 8 else 1)
                assert min(a) > lims[0] and max(a) < lims[1], (tag, model, min(a), max(a))
                ax.plot(
                    [min(a), max(a)], [i + offset] * 2, lw=1.6, color=color, solid_capstyle="round"
                )
                ax.scatter(
                    np.mean(a),
                    i + offset,
                    s=36,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
    finish(
        fig,
        "multirate.png",
        "Points show mean error over 12 paired fits or one validation-selected filter. Each physical system supplies one recording.",
    )


def lifting():
    from fractions import Fraction

    table = read(OUT / "root_floor/knots.csv")
    x, y = [np.array([float(Fraction(r[key])) / 16 for r in table]) for key in ("x", "target")]
    a, b = [1.0], [1.0]
    for u in np.repeat([0, 1, 0, 1], 2):
        last = a[-1]
        a.append(1 - np.interp(1 - b[-1], x, y) if u else np.interp(b[-1], x, y))
        b.append(last)
    assert a[::2] == b[::2] and abs(b[1] - a[1] - 131 / 192) < 1e-12
    data = {r["method"]: r for r in read(OUT / "lift_scores/summary.csv") if r["part"] == "switch"}
    floor = float(data["mean"]["floor"])
    fig = page(
        "Two models agree at every full step and disagree halfway",
        "Alternating commands expose the missing information. One early reading tells us which coordinate to follow.",
        h=6.5,
    )
    ax = fig.add_axes([0.081, 0.244, 0.39, 0.422])
    ax.set_title("An exact pair of hidden systems", loc="left", pad=20, fontsize=14)
    for v, c, lab, marker in [(a, ACCENT, "A", "o"), (b, WARM, "B", "s")]:
        ax.plot(
            np.arange(9) / 2,
            v,
            color=c,
            lw=2.1,
            marker=marker,
            ms=6,
            markeredgecolor="white",
            label=lab,
        )
    ax.scatter(range(5), a[::2], s=85, facecolor=INK, edgecolor="white", zorder=5, label="Observed")
    ax.vlines(0.5, a[1], b[1], color=MUTED, linestyles="dotted", lw=1.5)
    ax.set_xticks(np.arange(9) / 2, ["0", "½", "1", "1½", "2", "2½", "3", "3½", "4"])
    ax.set_xlim(-0.075, 4.08)
    ax.set_ylim(0, 1.07)
    ax.set_xlabel("Elapsed steps", labelpad=7)
    ax.set_ylabel("Measured value", labelpad=6)
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.013), frameon=False, fontsize=10)
    ax.tick_params(pad=6)
    bx = fig.add_axes([0.643, 0.244, 0.308, 0.422])
    bx.set_title("Random switches at half time", loc="left", pad=20, fontsize=14)
    labels = [
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("liquid", "Feedback"),
        ("stable", "Scalar spline"),
        ("mean", "Lifted mean"),
        ("probe", "Lift + bit"),
        ("lookup_probe", "Lookup + bit"),
    ]
    bx.axvline(floor, color=WARM, ls="--", lw=1.5, zorder=1)
    bx.set_xlim(0, 0.5)
    bx.set_ylim(6.6, -0.7)
    bx.set_yticks(np.arange(len(labels)), [v for _, v in labels])
    bx.set_xticks(np.arange(0, 0.46, 0.1))
    bx.set_xlabel("Joint RMSE   ·   lower is better", labelpad=7)
    bx.set_axisbelow(True)
    bx.grid(axis="x", color=RULE)
    bx.axhline(4.5, color=RULE)
    bx.tick_params(pad=7)
    for j, (method, _) in enumerate(labels):
        value = float(data[method]["joint"])
        c = ACCENT if j >= 5 else INK
        assert (value < floor) == (j >= 5)
        bx.plot([0, value], [j, j], color=c, lw=2)
        bx.scatter([value], [j], s=43, color=c, clip_on=False)
        bx.text(
            value + 0.014,
            j,
            f"{value:.4f}" if value >= 1e-4 else f"{value:.7f}",
            va="center",
            fontsize=10,
            color=c,
        )
    bx.text(
        floor + 0.01, 5.66, "Limit without\nthe extra bit", color=WARM, va="center", fontsize=10
    )
    finish(
        fig,
        "lifting.png",
        "Left, constructed unit-scale example. Right, 12 fitting seeds on the same test paths. The bit assumes exactly these two possible systems.",
    )


def placement():
    root = OUT / "placement_cpu"
    data = {(r["task"], r["model"]): r for r in read(root / "contrasts.csv")}
    if len(data) != 27 or any(int(r["joint_id"]) != 12 for r in data.values()):
        raise ValueError("Placement comparison incomplete")
    fig = page(
        "Two recurrent blocks hurt the pendulum in every cell family",
        "Each point compares a variant to the same cell in the last block only. Right of zero favors the variant.",
        h=6.9,
    )
    panels = (
        ("register", "Register", "Accuracy gain, percentage points", 100, [-2, 0, 2, 4, 6, 8]),
        (
            "switching",
            "Switching",
            "Reduction in rollout RMSE",
            1,
            [-0.03, -0.02, -0.01, 0, 0.01, 0.02],
        ),
        (
            "pendulum",
            "Pendulum",
            "Reduction in rollout RMSE",
            1,
            [-0.08, -0.06, -0.04, -0.02, 0, 0.02],
        ),
    )
    labels = ["First block", "Both blocks", "No position bias"]
    yy = [10, 9, 8, 6, 5, 4, 2, 1, 0]
    for j, (task, title, label, scale, ticks) in enumerate(panels):
        ax = fig.add_axes([0.171 + 0.278 * j, 0.218, 0.244, 0.475])
        ax.set_title(title, loc="left", fontsize=14, pad=17)
        ax.set_ylim(-0.6, 10.6)
        ax.set_yticks(yy, labels * 3 if not j else [])
        ax.set_xticks(ticks)
        step = ticks[1] - ticks[0]
        ax.set_xlim(ticks[0] - 0.6 * step, ticks[-1] + 0.6 * step)
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTED, lw=1.25)
        for y in (3, 7):
            ax.axhline(y, color=RULE, lw=0.8)
        for i, (arm, name) in enumerate(
            (("gru", "GRU"), ("liquid", "Feedback"), ("two_stage", "Two stage"))
        ):
            if not j:
                ax.text(
                    -0.54,
                    yy[i * 3] + 0.8,
                    name,
                    transform=ax.get_yaxis_transform(),
                    fontsize=11,
                    weight="bold",
                )
            for n, slot in enumerate(("first", "both", "plain")):
                row = data[task, arm + "_" + slot]
                lo, z, hi = (float(row[k]) * scale for k in ("low", "benefit", "high"))
                assert ax.get_xlim()[0] <= lo <= z <= hi <= ax.get_xlim()[1]
                passed = row["passes_all"] == "True"
                negative = hi < 0 and float(row["p_holm"]) < 0.05
                color = ACCENT if passed else WARM if negative else INK
                y = yy[3 * i + n]
                ax.plot([lo, hi], [y, y], lw=2, color=color, alpha=0.92, solid_capstyle="round")
                ax.scatter(
                    [z],
                    [y],
                    marker="D" if passed else "o",
                    s=60 if passed else 35,
                    facecolor=color if negative or passed else "white",
                    edgecolor=color,
                    lw=1.6,
                    zorder=3,
                )
        ax.set_xlabel(label, labelpad=9)
    finish(
        fig,
        "placement.png",
        "Paired 95% intervals over 12 seeds. The diamond passed every criterion. Orange marks losses with adjusted p < 0.05 across 27 tests.",
    )


def delay():
    src = OUT / "delay_scores"
    raw = read(src / "scores.csv") + read(src / "controls.csv")
    arms = [
        ("token_gru", "Token GRU"),
        ("token_liquid", "Token feedback"),
        ("point_liquid", "Standalone feedback"),
        ("gru_fixed", "GRU + true lag"),
        ("liquid_fixed", "Feedback + true lag"),
        ("bins32", "32 block means"),
        ("local_learned", "MLP + learned lag"),
        ("linear_learned", "Formula + learned lag"),
    ]
    fig = page(
        "Knowing which input to retrieve changes the switching test",
        "Terminal RMSE at 64 writes and 64 reads. Each point is one fit. Diamonds show means. Lower is better.",
        h=6.7,
    )
    for col, (part, title) in enumerate(
        (("q64", "Independent signs"), ("same", "Replay the write signs"))
    ):
        ax = fig.add_axes([0.246 + col * 0.37, 0.204, 0.326, 0.488])
        ax.set_xscale("log")
        ax.set_title(title, loc="left", weight="bold", pad=17)
        (zero,) = [float(r["terminal"]) for r in raw if r["model"] == "zero" and r["split"] == part]
        ax.axvline(zero, color=MUTED, ls="--", lw=1.2)
        ax.text(zero, 7.8, "Zero", ha="right", va="bottom", fontsize=10, color=MUTED)
        for j, (m, label) in enumerate(arms):
            data = [float(r["terminal"]) for r in raw if r["model"] == m and r["split"] == part]
            assert len(data) == (1 if m == "bins32" else 12)
            y = 7 - j
            c = ACCENT if j >= 6 else (WARM if 3 <= j <= 5 else INK)
            ax.scatter(data, np.full(len(data), y), s=23, alpha=0.38, color=c, lw=0)
            ax.scatter(
                np.mean(data),
                y,
                color=c,
                s=57,
                marker="D",
                edgecolors="white",
                linewidths=0.85,
                zorder=4,
            )
        ax.set_xlim(5e-5, 0.65)
        ax.set_ylim(-0.6, 8.2)
        ax.set_yticks(range(7, -1, -1), [s for _, s in arms] if not col else [])
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5], [".0001", ".001", ".01", ".1", ".5"])
        ax.minorticks_off()
        ax.grid(axis="y", color=RULE, lw=0.75)
        ax.set_axisbelow(True)
    finish(
        fig,
        "delay.png",
        "Twelve seeds per model. The block average is deterministic. Dashed lines mark zero prediction. No planned comparison passed.",
    )


def calibration():
    clean = read(OUT / "pulse_recovery/scores.csv")
    stress = read(OUT / "hidden_band/stress.csv")
    fig = page(
        "How many calibration pulses resolve a faster command?",
        "All measurements use two intervals of 1/8 time unit per amplitude. The left and right panels use different systems and tests.",
        6.2,
    )
    a = fig.add_axes([0.085, 0.2, 0.374, 0.443])
    b = fig.add_axes([0.591, 0.2, 0.366, 0.443])
    a.set_title("A   Recovery on three nonlinear systems", loc="left", pad=18, fontsize=12.5)
    b.set_title(
        "B   Lower bounds from indistinguishable readings", loc="left", pad=18, fontsize=12.5
    )
    for axis in (a, b):
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.grid(axis="y", color=RULE)
        axis.set_axisbelow(True)
        axis.spines["bottom"].set_visible(False)
    for law, label, c, m in zip(
        ("abs", "cubic", "skew"),
        ("Absolute", "Cubic", "Asymmetric"),
        (WARM, INK, ACCENT),
        ("o", "s", "^"),
        strict=True,
    ):
        series = [
            r
            for r in clean
            if r["law"] == law
            and r["model"] == "recovered"
            and r["split"] == "128"
            and float(r["noise"]) == 0
        ]
        n = np.array([int(s["k"]) * 2 + 1 for s in series])
        assert len(n) == 8 and np.all(np.diff(n) > 0)
        a.plot(
            n, [float(s["conditional"]) for s in series], label=label, color=c, marker=m, ms=5, lw=2
        )
    a.set_xticks(n, [f"{j:,}" for j in n])
    a.set_ylim(1e-6, 0.18)
    a.set_ylabel("Conditional RMSE at 128 commands per unit", fontsize=10)
    a.set_xlabel("Calibration amplitudes", labelpad=8)
    a.legend(frameon=False, fontsize=9.5, loc="lower left")
    assert len(stress) == 15
    for j, label, c, m in zip(
        (0, 1, 2),
        ("33 amplitudes", "65 amplitudes", "129 amplitudes"),
        (MUTED, INK, ACCENT),
        ("o", "s", "^"),
        strict=True,
    ):
        series = sorted(
            [r for r in stress if int(r["pairs"]) == 2 ** (j + 5) + 1],
            key=lambda s: int(s["tokens"]),
        )
        assert len(series) == 3
        b.plot(
            [int(s["tokens"]) for s in series],
            [float(s["rms_floor"]) for s in series],
            color=c,
            marker=m,
            lw=2,
            ms=6,
            label=label,
        )
    b.set_xticks([5000, 20000, 80000, 320000], ["5,000", "20,000", "80,000", "320,000"])
    b.set_xlim(4000, 600000)
    b.set_ylim(0.00034, 0.034)
    b.set_yticks(
        [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02], [".0005", ".001", ".002", ".005", ".01", ".02"]
    )
    b.set_ylabel("Conditional RMSE floor for one of two plants", fontsize=10)
    b.set_xlabel("Commands over just under 8 time units", labelpad=8)
    b.legend(frameon=False, fontsize=9.5, loc="upper left")
    b.annotate(
        "0.0108",
        xy=(432208, 0.010799),
        xytext=(-11, 9),
        textcoords="offset points",
        ha="right",
        color=ACCENT,
        fontsize=10,
        weight="bold",
    )
    finish(
        fig,
        "calibration.png",
        "A   Noiseless recovery on 32 random drive histories.     B   Designed drives for each calibration grid.     Both panels average over every fair-sign payload.",
    )


def transport():
    root = OUT / "volume_replication_scores"
    tests = read(root / "contrasts.csv")
    scores = read(root / "scores.csv")
    assert len(tests) == 24 and sum(r["passes"] == "True" for r in tests) == 19
    fig = page(
        "Feedback beat GRU on all three clocks at 4× the switch rate",
        "Four times as many commands over the same horizon. Every learned clock uses the same transport equation and tracer history.",
        h=6.6,
    )
    ax = fig.add_axes([0.143, 0.21, 0.32, 0.458])
    ax.set_title("A    RMSE reduction from replacing the sublayer", loc="left", pad=21, fontsize=13)
    ax.set_xlim(-0.063, 0.37)
    ax.set_ylim(-0.7, 10.7)
    ax.tick_params(axis="y", pad=7)
    ax.axvline(0, c=INK, lw=1.2)
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    labels, ticks = [], []
    for i, (law, title) in enumerate(
        [("linear", "Linear"), ("abs", "Absolute"), ("cubic", "Cubic")]
    ):
        for j, (control, name) in enumerate(
            [("swiglu", "SwiGLU"), ("gru", "GRU"), ("affine", "Timed affine")]
        ):
            (q,) = (
                r
                for r in tests
                if r["task"] == "volume_" + law
                and r["model"] == "clock_liquid"
                and r["control"] == "clock_" + control
            )
            passed = q["passes"] == "True"
            v = [float(q[k]) for k in ("low", "benefit", "high")]
            pos = 10 - 4 * i - j
            ticks.append(pos)
            labels.append(name)
            color = ACCENT if passed else WARM
            ax.plot([v[0], v[2]], [pos] * 2, color=color, lw=2)
            ax.scatter(
                v[1],
                pos,
                facecolor=color if passed else "white",
                edgecolor=color,
                s=48,
                lw=1.6,
                zorder=5,
            )
            ax.text(
                v[-1] + 0.012,
                pos,
                f"{v[1]:.3f}",
                va="center",
                fontsize=9.5,
                color=color,
                weight="bold",
            )
        ax.text(
            -0.33,
            (9 - 4 * i + 0.7) / 11.4,
            title,
            rotation=90,
            transform=ax.transAxes,
            ha="center",
            va="center",
            weight="bold",
            fontsize=9,
        )
    ax.set_yticks(ticks, labels, fontsize=10)
    ax.set_xlabel("Control minus feedback   ·   positive favors feedback", fontsize=10, labelpad=9)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    b = fig.add_axes([0.563, 0.21, 0.389, 0.458])
    b.set_title("B    The advantage depends on the shift", loc="left", pad=21, fontsize=13)
    b.set_ylim(-0.011, 0.60)
    b.grid(axis="y", color=RULE)
    b.set_axisbelow(True)
    b.set_ylabel("Cubic actuator   ·   conditional RMSE", fontsize=10)
    b.set_xticks(
        np.arange(5),
        ["Training\nrate", "2×\nfaster", "4×\nfaster", "4×\nlonger", "Persistent\ndrives"],
        fontsize=10,
    )
    b.tick_params(axis="x", pad=8)
    for i, (model, name, color, marker) in enumerate(
        [
            ("gru", "GRU", INK, "s"),
            ("affine", "Timed affine", WARM, "^"),
            ("liquid", "Feedback", ACCENT, "o"),
            ("cubic", "Known family", "#7A63AA", "D"),
        ]
    ):
        for j, key in enumerate(["id", "twice", "four", "long", "persistent"]):
            values = np.array(
                [
                    float(r["conditional"])
                    for r in scores
                    if r["task"] == "volume_cubic"
                    and r["model"] == "clock_" + model
                    and r["split"] == key
                ]
            )
            assert len(values) == 12
            x = j + (i - 1.5) * 0.145
            b.plot([x, x], [values.min(), values.max()], color=color, alpha=0.62, lw=1.5)
            b.scatter(
                x,
                values.mean(),
                color=color,
                marker=marker,
                s=47,
                label=None if j else name,
                zorder=5,
            )
    b.legend(
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.027),
        ncol=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.4,
        columnspacing=1,
    )
    finish(
        fig,
        "transport.png",
        "A   Paired 95% intervals. Open circles missed a decision threshold.     B   Means and ranges over 12 training seeds. Lower is better.     Both panels use exact fair-sign risk.",
    )


def first_error():
    shortest = read(OUT / "action_shortest/scores.csv")
    key = "single_staged_probe_erase12/2591/linear"
    r = next(v for v in shortest if v["key"] == key)
    f = json.loads((OUT / "action-exec/proofs.json").read_text())["fits"][key]
    w = next(v for v in read(OUT / "action_weights/scores.csv") if v["trial"] == r["trial"])
    assert f["word"] is None and int(r["length"]) == 8 and f["power"] == 4
    example = dict(
        weights=json.loads(w["transitions"]),
        decoder=json.loads(w["decoder"]),
        scale=6,
        sequence=json.loads(r["word"]),
        target=[f["table"], f["colors"]],
    )
    assert example["sequence"] == [8, 0, 0, 0, 1, 1, 2, 1]
    mass, color = trajectory(example, 1)
    _, corrected = trajectory(example, 4)
    assert min(color[:-1]) > 0.5 > color[-1] and min(corrected) > 0.97
    lengths = np.array([int(v["length"]) for v in shortest])
    assert len(lengths) == 381 and (lengths <= 24).sum() == 364
    fig = page(
        "Most controllers can fail within the training horizon",
        "Each word starts with a marker. On every fitted controller, the search checks all shorter words before accepting a first error.",
        h=6.7,
    )
    ax = fig.add_axes([0.082, 0.236, 0.391, 0.437])
    ax.set_title("A    An eight-token mistake on the erasure task", loc="left", fontsize=13, pad=24)
    ax.axhline(0.5, c=MUTED, lw=1.1, ls=(0, (4, 4)))
    ax.grid(axis="y", color=RULE, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.01, 1.065)
    ax.set_xlim(0.77, 8.38)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(
        range(1, 9),
        ["Start 8", "Wait", "Wait", "Wait", "Cycle", "Cycle", "Erase", "Cycle"],
        fontsize=9.5,
    )
    ax.tick_params(pad=7)
    ax.plot(range(1, 9), color, "o-", c=INK, lw=2.6, ms=5, label="Correct color")
    ax.plot(range(1, 9), mass, "s-", c=WARM, lw=2.1, ms=4, label="Correct state")
    ax.plot(range(1, 9), corrected, c=ACCENT, lw=2.1, ls=(0, (4, 2)), label="Color with power 4")
    ax.annotate(
        f"Correct color falls to {color[-1]:.1%}",
        xy=(8, color[-1]),
        xytext=(3.6, 0.153),
        arrowprops=dict(arrowstyle="->", color=INK),
        weight="bold",
        fontsize=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.145),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.75,
        fontsize=9.6,
    )
    b = fig.add_axes([0.56, 0.236, 0.401, 0.437])
    b.set_title("B    Shortest error across all 384 controllers", loc="left", fontsize=13, pad=24)
    b.set_xlim(0, 69)
    b.set_ylim(-3, 103)
    b.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 67])
    b.set_yticks([0, 24, 48, 72, 96])
    b.axvspan(1, 24, color=RULE, alpha=0.5)
    b.axvline(24, color=MUTED, lw=1)
    b.text(22, 4, "Training ends", color=MUTED, fontsize=9.2, ha="right")
    b.set_axisbelow(True)
    b.grid(axis="y", color=RULE)
    b.tick_params(pad=6)
    b.set_xlabel("Tokens, including the marker", labelpad=9)
    b.set_ylabel("Controllers with a failure by this length", fontsize=10)
    for kind, name, c, style in [
        ("linear", "Linear", INK, "-"),
        ("square", "Square", ACCENT, (0, (5, 2))),
        ("fourth", "Fourth power", WARM, (0, (3, 1))),
        ("logit", "Logit", "#7A63AA", (0, (1, 1))),
    ]:
        counts = np.bincount(
            [int(v["length"]) for v in shortest if v["key"].endswith("/" + kind)], minlength=70
        ).cumsum()
        b.step(np.arange(70), counts, where="post", label=name, color=c, lw=2.5, linestyle=style)
    b.legend(frameon=False, loc="center right", ncol=1, bbox_to_anchor=(0.97, 0.42), fontsize=10)
    b.text(39, 75, "3 pass at every length", color=ACCENT, weight="bold", fontsize=10)
    finish(
        fig,
        "first_error.png",
        "A   State mass and softmax probability from the fitted weights.     B   Each update has 96 fits, including ID misses. Proofs use exact real arithmetic on stored weights.",
    )


def action_transfer():
    base = OUT / "action_transfer"
    data = [
        r for r in read(base / "scores.csv") if r["precision"] == "32" and r["horizon"] == "short"
    ]
    fits = {r["key"] for r in read(OUT / "action_execution/fits.csv") if r["id_ok"] == "True"}
    assert len(fits) == 292
    names = ["target", "relocated", "permuted", "ordinary"]
    labels = ["Other seeds’ failures", "Move waits", "Shuffle commands", "Ordinary draw"]
    colors = [ACCENT, WARM, "#63619b", INK]
    fig = page(
        "Short sequences that fail on one fit often expose another",
        "Every fit gets the same number of tests in each condition, with the same starting markers and lengths. All sequences have at most 24 tokens.",
        h=6.3,
    )
    ax = fig.add_axes([0.079, 0.222, 0.403, 0.464])
    ax.set_title("A    Expected number of fits caught out of 292", loc="left", fontsize=13, pad=22)
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    ax.axvline(128, ls="--", lw=1, color=MUTED, zorder=1)
    ax.set(
        xlim=(0, 256),
        ylim=(0, 265),
        xticks=[0, 32, 64, 96, 128, 160, 192, 224, 256],
        yticks=[0, 50, 100, 150, 200, 250],
    )
    for name, label, c in zip(names, labels, colors, strict=True):
        counts = np.array(
            [
                (int(v["words"]), int(v["mistakes"]))
                for v in data
                if v["key"] in fits and v["condition"] == name
            ]
        )
        assert len(counts) == 292 and counts[:, 0].min() >= 250
        n, misses = counts.T
        survives = np.maximum(0, 1 - misses[:, None] / (n[:, None] - np.arange(250)))
        found = (1 - np.cumprod(survives, axis=1)).sum(0)
        ax.plot(range(251), np.r_[0, found], label=label, c=c, lw=2.6)
        ax.plot(128, found[127], "o", color=c, ms=6)
        ax.text(
            123,
            found[127] + (11 if name != "permuted" else -19),
            f"{found[127]:.0f}",
            color=c,
            weight="bold",
            ha="right",
            fontsize=10,
        )
    ax.set_xlabel("Cases sampled per fit without replacement", labelpad=11)
    right = fig.add_axes([0.639, 0.222, 0.298, 0.464])
    right.set_title("B    Fits caught with all cases", loc="left", fontsize=13, pad=22)
    right.set(
        xlim=(0, 1.1),
        ylim=(-0.5, 3.5),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xticklabels=["0%", "25%", "50%", "75%", "100%"],
    )
    right.set_yticks([3, 2, 1, 0], ["Linear", "Square", "Fourth power", "Logit"])
    right.tick_params(pad=7)
    right.grid(axis="x", color=RULE)
    right.set_axisbelow(True)
    summary = read(base / "summary.csv")
    for y, cohort in enumerate(["logit_id", "fourth_id", "square_id", "linear_id"]):
        r = {
            p["condition"]: p
            for p in summary
            if p["precision"] == "32" and p["horizon"] == "short" and p["cohort"] == cohort
        }
        n = int(r["target"]["fits"])
        right.plot([0, 1], [y, y], color=RULE, lw=2, zorder=1)
        for i, (name, c) in enumerate(zip(names, colors, strict=True)):
            x = int(r[name]["detected"]) / n
            right.scatter(
                x, y, s=58, c=c, marker=["o", "s", "D", "o"][i], edgecolor="white", lw=0.6
            )
            if i == 0:
                right.text(
                    x,
                    y + 0.19,
                    f"{int(r[name]['detected'])}/{n}",
                    ha="center",
                    color=c,
                    fontsize=10,
                    weight="bold",
                )
    right.set_xlabel("Share of fits with a wrong final color", labelpad=11)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.50, 0.805),
        ncol=4,
        frameon=False,
        fontsize=10.7,
    )
    finish(
        fig,
        "action_transfer.png",
        "Both panels use all structured fits that passed the ordinary 24-token check. Each test bank excludes every source model trained with the evaluated seed.",
    )


def projected_flow():
    fitted = read(OUT / "galerkin/scores.csv")
    knots = read(OUT / "knot/scores.csv")
    fig = page(
        "How many numbers describe a nonlinear flow?",
        "Both fields contract every state difference. Smoothness changes the cost of predicting the response for any incoming state.",
        h=6.15,
    )
    axes = [fig.add_axes([left, 0.24, 0.375, 0.425]) for left in [0.097, 0.585]]
    for ax in axes:
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        ax.tick_params(pad=6)
    ax = axes[0]
    ax.set_title("A    Matrix recurrence", loc="left", fontsize=14, pad=22)
    for law, color, label in [("abs", WARM, "Absolute"), ("cubic", ACCENT, "Cubic")]:
        s = [r for r in fitted if r["law"] == law]
        x = sorted({int(r["modes"]) for r in s})
        err = [max(float(r["endpoint_peak"]) for r in s if int(r["modes"]) == k) for k in x]
        ax.plot(x, err, "o-", ms=5, lw=2.5, color=color)
        ax.text(
            49, err[-2] * (3 if law == "abs" else 6), label, color=color, weight="bold", fontsize=11
        )
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_ylim(5e-14, 1.6)
    ax.set_yticks(10.0 ** np.arange(-12, 1, 3))
    ax.set_ylabel("Largest endpoint error", labelpad=8)
    ax.set_xlabel("Recurrent coordinates", labelpad=9)
    ax = axes[1]
    ax.set_title("B    Absolute field with 128 successive holds", loc="left", fontsize=14, pad=22)
    for law, color, label in [
        ("uniform", WARM, "Even spacing"),
        ("adaptive", ACCENT, "Adaptive spacing"),
    ]:
        s = [r for r in knots if r["method"] == law and r["case"].startswith("switch_")]
        x = sorted({int(r["panels"]) for r in s})
        err = [max(float(r["peak"]) for r in s if int(r["panels"]) == k) for k in x]
        ax.plot(x, err, "o-", ms=5, lw=2.5, color=color)
        if law == "uniform":
            ax.text(26, 2.7e-5, label, color=color, weight="bold", fontsize=11)
        else:
            ax.text(11, 5e-8, label, color=color, weight="bold", fontsize=11)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(k) for k in x])
    ax.set_ylim(1e-9, 1e-2)
    ax.set_ylabel("Largest endpoint error", labelpad=8)
    ax.set_xlabel("Interpolation intervals per block", labelpad=9)
    finish(
        fig,
        "projected_flow.png",
        "A   Known dynamics, up to 4,096 commands.      B   Eight random words over time 1/8. Each node stores three values. The horizontal axes use different units.",
    )


def duration_input():
    data = read(OUT / "embedding_replication/scores.csv")
    tests = read(OUT / "exposure_replication_scores/contrasts.csv")
    fig = page(
        "The timer in the input can hide a feedback effect",
        "Train only at 1/8. Test on fresh commands at 1/32. The intervention holds the input feature at 1/8 and keeps the true interval everywhere else.",
        h=6.85,
    )
    left = fig.add_axes([0.152, 0.21, 0.293, 0.43])
    right = fig.add_axes([0.632, 0.21, 0.323, 0.43])
    models = (
        "hybrid_feedback",
        "hybrid_diag",
        "hybrid_pair",
        "hybrid_end",
        "token_affine",
        "token_liquid",
        "token_gru",
        "token_cfc",
        "token_swiglu",
    )
    labels = (
        "Mean, feedback",
        "Mean, diagonal",
        "Mean, paired",
        "Endpoint, feedback",
        "Affine",
        "Liquid",
        "GRU",
        "CfC",
        "SwiGLU",
    )
    for ax in (left, right):
        ax.grid(axis="x", color=RULE, linewidth=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(pad=6)
    for i, key in enumerate(models):
        y = []
        for alpha in (0, 1):
            vals = [
                float(r["rmse"])
                for r in data
                if r["model"] == key and r["split"] == "four" and int(r["alpha"]) == alpha
            ]
            assert len(vals) == 64
            y.append(np.mean(vals))
        left.plot(y, [i, i], lw=2, color=RULE)
        for x, col, name in zip(y, (ACCENT, WARM), ("Fixed input", "Original"), strict=True):
            left.plot(x, i, "o", color=col, ms=7, label=name if i == 0 else None)
    left.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        frameon=False,
        ncol=2,
        columnspacing=1.4,
        handletextpad=0.1,
    )
    left.set_xlim(0, 0.18)
    left.set_ylim(8.5, -0.5)
    left.set_yticks(range(9), labels)
    left.set_xticks(np.arange(5) * 0.04)
    left.set_xlabel("Mean test RMSE across the four laws", labelpad=9)
    right.axvline(0, lw=1.5, color=INK)
    for i, law in enumerate(("linear", "abs", "cubic", "skew")):
        for prefix, delta, col in [("", 0.128, WARM), ("fixed_", -0.128, ACCENT)]:
            (row,) = [
                r
                for r in tests
                if r["task"] == "exposure_" + law
                and r["model"] == prefix + "hybrid_feedback"
                and r["control"] == prefix + "hybrid_diag"
            ]
            low, hi, gain = [1000 * float(row[k]) for k in ("low", "high", "benefit")]
            right.plot([low, hi], [i + delta] * 2, color=col, lw=2)
            right.plot(gain, i + delta, "o", color=col, ms=7)
    right.set_xlim(-11, 11)
    right.set_xticks([-10, -5, 0, 5, 10])
    right.set_ylim(3.45, -0.45)
    right.set_yticks(range(4), ("Linear", "Absolute", "Cubic", "Asymmetric"))
    right.set_xlabel("Diagonal minus feedback RMSE  (× 1,000)", labelpad=9)
    right.text(0, 1.07, "← Diagonal better", ha="left", transform=right.transAxes, color=MUTED)
    right.text(1, 1.07, "Feedback better →", ha="right", transform=right.transAxes, color=MUTED)
    fig.text(0.04, 0.73, "A    Same weights, two inputs", fontsize=14, weight="bold")
    fig.text(0.525, 0.73, "B    Feedback versus diagonal dynamics", fontsize=14, weight="bold")
    finish(
        fig,
        "duration_input.png",
        "Each law uses 16 paired seeds. Bars show pointwise 95% intervals. Both mean cells use the same Transformer and 21,489 parameters. Smaller RMSE is better.",
    )


def rearrangement():
    data = read(OUT / "rearrangement/scores.csv")
    rows = [r for r in data if r["histories"] == "24576" and r["policy"] in ("hold", "reverse")]
    assert len(rows) == 160 and all(r["id_ok"] == "True" for r in rows)
    for r in rows:
        assert r["status"] == "ok"
    fig = page(
        "Reversing the ranks in one column reduces extrapolation error",
        "Within each training position, both designs use exactly the same commands. Responses come from the new histories.",
        h=6.45,
    )
    fig.text(0.04, 0.718, "A    Rank in each training position", fontsize=14, weight="bold")
    fig.text(0.5, 0.718, "B    Tracer error after a long reversal", fontsize=14, weight="bold")
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ranks", [INK, "#EFF4F6", "#C98225"])
    for k, (label, col) in enumerate((("Hold", WARM), ("Reverse", ACCENT))):
        a = fig.add_axes([0.042 + 0.207 * k, 0.271, 0.188, 0.322])
        u = np.tile(np.linspace(-1, 1, 8)[:, None], (1, 6))
        if k:
            u[:, 4] *= -1
        u[:, 5] = u[[3, 2, 5, 0, 7, 6, 1, 4], 5]
        a.pcolormesh(np.arange(7), np.arange(9), u, cmap=cmap, edgecolor="white", lw=1.2)
        a.add_patch(plt.Rectangle((4, 0), 1, 8, fc="none", ec=col, lw=2.6))
        a.set_xticks(np.arange(6) + 0.5, ["1", "2", "…", "22", "23", "24"])
        a.get_xticklabels()[4].set_color(col)
        a.get_xticklabels()[4].set_weight("bold")
        a.set_yticks([])
        a.set_title(label, loc="left", fontsize=12, color=col, pad=10)
        a.spines["bottom"].set_visible(False)
    fig.text(
        0.042,
        0.155,
        "Eight example ranks in the aligned half of the histories.\nDark blue is low, gold is high. The other half stays unchanged.",
        color=MUTED,
        fontsize=10.6,
    )
    ax = fig.add_axes([0.586, 0.24, 0.36, 0.398])
    ax.set_xscale("log")
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    for i, law in enumerate(("linear", "abs", "cubic", "skew", "edge")):
        for k, (kind, col) in enumerate((("hold", WARM), ("reverse", ACCENT))):
            sample = [r for r in rows if r["law"] == law and r["policy"] == kind]
            vals = np.array([float(r["tracer_1024"]) for r in sample])
            assert len(set(r["seed"] for r in sample)) == 16
            if not k:
                reference = vals.mean()
            else:
                ax.plot([vals.mean(), reference], [i, i], color=RULE, lw=2, zorder=1)
            ax.scatter(
                vals, i + np.linspace(-0.16, 0.16, 16), s=13, color=col, alpha=0.36, zorder=2
            )
            ax.plot(vals.mean(), i, "o", ms=9, color=col, mec="white", mew=1, zorder=3)
    assert min(float(r["tracer_1024"]) for r in rows) > 2e-7
    ax.set_xlim(2e-7, 1.06)
    ax.set_ylim(4.43, -0.43)
    ax.set_yticks(np.arange(5), ["Linear", "Absolute", "Cubic", "Asymmetric", "Edge"])
    ax.set_xlabel(
        "Mean RMS error at 1,024 steps per unit time     ·     lower is better", labelpad=8
    )
    finish(
        fig,
        "rearrangement.png",
        "Dots show 16 individual fits and their mean. Each fit used 24,576 histories of length 24. The test holds −1 for four time units, then +1 for four.",
    )


def clock_panels():
    from matplotlib.colors import LinearSegmentedColormap

    fig = page(
        "How much does one nonlinear update buy at 8× duration?",
        "Rows compare each alternative with a single nonlinear shear update. A ratio above 1 favors the nonlinear update.",
        h=6.8,
    )
    systems = ["cascade", "duffing", "oscillator", "relay"]
    models = ["shear", "paired", "damped", "gru", "midpoint"]
    cmap = LinearSegmentedColormap.from_list(
        "ratio", ["#D7885F", "#FFFAF6", "#FAFCFC", "#ECF8F7", "#43AC9E"]
    )
    for j, (study, seeds) in enumerate(
        zip(("clock_sweep", "clock_replication"), (12, 16), strict=True)
    ):
        data = read(OUT / study / "contrasts.csv")
        rows = {(r["task"], r["baseline"]): r for r in data if not r["task"].startswith("hold_")}
        assert len(rows) == 20 and all(
            r["model"] == "nonlinear" and int(r["n"]) == seeds for r in rows.values()
        )
        pos = 0.193 + 0.393 * j
        label = ("A    First panel    ·    12 seeds", "B    Fresh panel    ·    16 seeds")[j]
        fig.text(pos, 0.70, label, fontsize=14, weight="bold")
        a = fig.add_axes([pos, 0.22, 0.36, 0.376])
        a.set_xlim(0, 4)
        a.set_ylim(5, 0)
        a.set_xticks(np.arange(4) + 0.5, [k.title() for k in systems])
        a.xaxis.tick_top()
        a.tick_params(axis="both", pad=8)
        a.set_yticks(
            np.arange(5) + 0.5,
            ["Linear shear", "Paired modes", "Damped modes", "GRU, 8 calls", "Midpoint, 8 calls"]
            if not j
            else [""] * 5,
        )
        for y, m in enumerate(models):
            for x, t in enumerate(systems):
                r = rows[t, m]
                assert r["grid"] == ("fine" if y >= 3 else "coarse")
                value = float(r["control"]) / float(r["candidate"])
                color = cmap(float(np.clip(0.5 + np.log2(value) / 3, 0, 1)))
                a.add_patch(plt.Rectangle((x, y), 1, 1, fc=color, ec="white", lw=2))
                passed = r["passes_all"] == "True"
                a.text(
                    x + 0.5,
                    y + 0.5,
                    f"{value:.2f}" + (" *" if passed else ""),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color=INK,
                    weight="bold" if passed else "normal",
                )
        a.axhline(3, color=RULE, lw=2)
        a.spines["bottom"].set_visible(False)
    fig.text(
        0.041,
        0.126,
        "Each cell shows alternative RMSE divided by nonlinear RMSE. The first three alternatives use one call. Midpoint uses two field evaluations per call.",
        color=MUTED,
        fontsize=10.3,
    )
    finish(
        fig,
        "clock_panels.png",
        "* Passed all criteria in that panel, including ID, 10% lower error, no reversal at 3× duration and Holm correction over 20 paired tests. Training uses fresh commands.",
    )


def observed_cost():
    data = read(OUT / "observed_cost/scores.csv")
    assert len(data) == 648
    fig = page(
        "A parallel correction brings training closer to free rollout",
        "The left panel times training on simulated responses. The right perturbs the model’s own predictions by a known amount.",
        h=6.4,
    )
    left = fig.add_axes([0.086, 0.236, 0.37, 0.422])
    right = fig.add_axes([0.598, 0.236, 0.345, 0.422])
    fig.text(0.04, 0.72, "A    Forward and backward pass", fontsize=14, weight="bold")
    fig.text(0.535, 0.72, "B    Distance to the free gradient", fontsize=14, weight="bold")
    for ax in [left, right]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.grid(color=RULE)
        ax.set_axisbelow(True)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(pad=6)
    for model, label, col, marker in [
        ("roll", "Free", INK, "o"),
        ("pair", "Previous mean", WARM, "s"),
        ("scan", "One correction", ACCENT, "D"),
    ]:

        def series(ax, times, x):
            points = []
            for value in x:
                group = [
                    r
                    for r in data
                    if r["law"] == "cubic"
                    and r["mode"] == model
                    and int(r["bits"]) == (32 if times else 64)
                    and int(r["length"]) == (value if times else 128)
                    and float(r["amplitude"]) == (0.0 if times else value)
                ]
                assert len(group) == 3
                pts = [float(r["ms" if times else "gradient_gap"]) for r in group]
                points.append(np.median(pts))
                ax.scatter([value] * 3, pts, c=col, s=19, alpha=0.38)
            ax.plot(x, points, color=col, marker=marker, ms=7, lw=2, mec="white", label=label)

        series(left, True, [24, 128, 512, 1024])
        if model != "roll":
            series(right, False, [1e-2, 1e-3, 1e-4])
    left.set_xticks([24, 128, 512, 1024], labels=["24", "128", "512", "1,024"])
    left.set_yticks([3, 10, 30, 100], labels=["3", "10", "30", "100"])
    left.set_ylim(2, 190)
    left.set_xlabel("Commands in each of 32 histories", labelpad=8)
    left.set_ylabel("Milliseconds  ·  log scale", labelpad=5)
    left.legend(loc="upper left", frameon=False, fontsize=10.5)
    right.set_xticks([0.01, 0.001, 0.0001], ["0.01", "0.001", "0.0001"])
    right.set_xlim(0.014, 0.00007)
    right.set_ylim(9e-11, 0.00013)
    right.set_yticks([1e-10, 1e-8, 1e-6, 1e-4])
    right.set_xlabel("Size of the label perturbation", labelpad=8)
    right.set_ylabel("Euclidean distance  ·  log scale", labelpad=4)
    right.text(
        0.56,
        0.89,
        "Previous mean",
        transform=right.transAxes,
        weight="bold",
        color=WARM,
        fontsize=10,
    )
    right.text(
        0.09,
        0.09,
        "One correction",
        transform=right.transAxes,
        weight="bold",
        color=ACCENT,
        fontsize=10,
    )
    finish(
        fig,
        "observed_cost.png",
        "Cubic event model on one ML2 RTX PRO 6000. Medians of three initializations. Timing uses float32 and seven repeats after warmup. Gradient check uses float64 at length 128.",
    )


def phase_rank():
    rows = read(OUT / "phase_rank/scores.csv")
    selected = [r for r in rows if int(r["width"]) == 32]
    assert len(selected) == 8
    fig = page(
        "How many states does it take to keep phase?",
        "The first two inputs set the amplitude. The third lets the oscillator run for up to T time units.",
        h=6.45,
    )
    left = fig.add_axes([0.075, 0.23, 0.373, 0.407])
    right = fig.add_axes([0.564, 0.23, 0.378, 0.407])
    fig.text(0.071, 0.69, "A    Two neighboring energies", weight="bold", fontsize=14)
    fig.text(0.559, 0.69, "B    Best error at fixed width", weight="bold", fontsize=14)

    def q(e, t):
        return np.sqrt(e) * np.cos((np.pi / 4 + np.pi * e / 2) * t)

    for j, (a, b) in enumerate(((0, 12), (244, 256))):
        t = np.linspace(a, b, 401)
        for color, e, style in [(ACCENT, 0.5, "-"), (WARM, 0.5 + 1 / 128, "--")]:
            left.plot(t - 230 * j, q(e, t), color=color, ls=style, lw=2)
    left.axvspan(12.1, 13.9, color="#EFF3F5")
    left.set_xlim(0, 26)
    left.set_ylim(-0.83, 0.83)
    left.set_xlabel("Elapsed time   ·   middle interval omitted", labelpad=8)
    left.set_ylabel("Position", labelpad=6)
    left.set_xticks([0, 4, 8, 12, 14, 18, 22, 26], [0, 4, 8, 12, 244, 248, 252, 256])
    left.text(0.02, 1.050, "E = 0.5000", weight="bold", color=ACCENT, transform=left.transAxes)
    left.text(0.57, 1.050, "E ≈ 0.5078", weight="bold", color=WARM, transform=left.transAxes)
    T = [int(r["T"]) for r in selected]
    right.set_xscale("log", base=2)
    right.set_xlim(15, 2250)
    right.set_ylim(-0.025, 0.55)
    right.set_xticks(T, [f"{v:,}" for v in T])
    right.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    right.set_xlabel("Maximum duration T   ·   log scale", labelpad=8)
    right.set_ylabel("Terminal RMSE", labelpad=7)
    for ax in [left, right]:
        ax.tick_params(pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
    for field, color, style, symbol, label in [
        ("zero", MUTED, "--", "", "Always zero"),
        ("affine_exact", WARM, "-", "o", "Affine, 32 states"),
        ("continuous", INK, ":", "s", "Continuous, rank 32"),
    ]:
        right.plot(
            T,
            [float(r[field]) for r in selected],
            ls=style,
            marker=symbol,
            ms=5,
            lw=1.8,
            markerfacecolor="white",
            color=color,
            label=label,
        )
    right.axhline(0, color=ACCENT, lw=2, label="Exact rotation, 2 states", zorder=0)
    right.legend(frameon=False, loc="center left", bbox_to_anchor=(0.002, 0.565), fontsize=10)
    finish(
        fig,
        "phase_rank.png",
        "Analytic benchmark. Affine error uses the finite grid with arbitrary prefix encoding. Continuous rank error uses time integration and energy quadrature. No training.",
    )


def vote_tests():
    data = OUT / "vote_replication_scores"
    trials = read(data / "scores.csv")
    scores = {r["model"]: r for r in read(data / "summary.csv") if r["task"] == "all"}
    panels = [
        ("chosen", "8 targeted"),
        ("relocated", "Waits moved"),
        ("rare", "90% waits"),
        ("permuted", "Shuffled"),
        ("wait", "All waits"),
        ("ordinary", "8 ordinary"),
        ("id", "128 ordinary"),
    ]
    old = {"linear", "square", "fourth", "logit"}

    def detections(group):
        a = [r for r in trials if r["id_ok"] == "True" and r["key"].split("/")[-1] in group]
        total = sum(r["split"] == "id" for r in a)
        return total, [
            sum(r["split"] == k and float(r["final"]) < 1 for r in a) / total for k, _ in panels
        ]

    n, a = detections(old)
    m, b = detections(set(scores) - old - {"point_gru"})
    assert (n, m) == (376, 1325) and round(a[0] * n) == 318
    fig = page(
        "Eight short tests expose errors that ordinary examples miss",
        "Each test word has 24 tokens. The long test requires every answer in a 2,048-token sequence to be correct.",
        h=6.8,
    )
    left = fig.add_axes([0.131, 0.22, 0.32, 0.435])
    right = fig.add_axes([0.645, 0.22, 0.306, 0.435])
    left.set_title("At least one wrong final answer", loc="left", fontsize=14, pad=38)
    y = np.arange(len(a))
    left.barh(y - 0.165, a, height=0.28, color=ACCENT, label=f"Original models  ·  {n}")
    left.barh(y + 0.165, b, height=0.28, color=INK, label=f"New models  ·  {m:,}")
    left.set_yticks(y, [name for _, name in panels])
    left.invert_yaxis()
    left.set_xlim(0, 1)
    left.legend(
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1),
        borderaxespad=0,
        fontsize=10,
        columnspacing=1.3,
        handlelength=1,
    )
    left.text(a[0] + 0.02, -0.16, f"{a[0]:.1%}", va="center", color=ACCENT, weight="bold")
    left.text(b[0] + 0.02, 0.16, f"{b[0]:.1%}", va="center", color=INK, weight="bold")
    left.set_xlabel("Share of ID-qualified fits", labelpad=9)
    arms = [
        ("row2", "Row votes"),
        ("vote2", "State votes"),
        ("carry2", "Read first"),
        ("mix_row2", "Row votes, mix"),
        ("mix_vote2", "State votes, mix"),
        ("mix_carry2", "Read first, mix"),
        ("square", "Square control"),
    ]
    right.set_title("Complete long sequences", loc="left", fontsize=14, pad=38)
    for i, (tag, label) in enumerate((("ordinary2048", "Ordinary"), ("rare2048", "98% waits"))):
        values = [float(scores[k][tag]) for k, _ in arms]
        right.barh(y + (2 * i - 1) * 0.165, values, height=0.28, color=[INK, WARM][i], label=label)
    right.legend(
        frameon=False,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1),
        borderaxespad=0,
        fontsize=10,
        handlelength=1,
    )
    right.set_yticks(y, [name for _, name in arms])
    right.invert_yaxis()
    right.set_xlim(0, 1)
    right.set_xlabel("Mean fraction perfect across all fits", labelpad=9)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE)
        ax.set_xticks(np.arange(6) / 5, [f"{x}%" for x in range(0, 101, 20)])
        ax.tick_params(pad=6)
    finish(
        fig,
        "vote_tests.png",
        "Four systems, two training orders and 16 fresh seeds. Right panel uses two votes where applicable. Mix averages color probabilities. Full tests apply an ID gate.",
    )


def phase_precision():
    rows = read(OUT / "phase_precision/horizons.csv") + read(OUT / "phase_gap/horizons.csv")
    fig = page(
        "Learning the rate sets the useful forecast horizon",
        "Time to 0.10 position RMSE after one release. Each observation comes from a fresh reset lasting one time unit.",
        h=6.45,
    )
    panels = [
        (
            "True rate is linear",
            [
                ("line", "endpoint", 0.03, "Train at endpoint", INK),
                ("line", "slope", 0.03, "Fit a line", WARM),
                ("line", "linear_spline", 0.03, "Interpolate", ACCENT),
            ],
        ),
        (
            "True rate is a smooth curve",
            [
                ("smooth", "linear_spline", 0.03, "Interpolate", ACCENT),
                ("smooth", "cubic", 0.03, "Fit a cubic", INK),
                ("smooth", "slope", 0.03, "Fit a line", WARM),
            ],
        ),
        (
            "One interval is missing",
            [
                ("plus_full", "linear_spline", 0.03, "Full coverage", ACCENT),
                ("pair", "floor", 0.03, "Limit for two laws", INK),
                ("plus", "linear_spline", 0.03, "Gap, positive bump", WARM),
            ],
        ),
    ]
    for i, (title, series) in enumerate(panels):
        ax = fig.add_axes([0.069 + 0.318 * i, 0.224, 0.26, 0.454])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([8, 32, 128, 512, 2048], ["8", "32", "128", "512", "2,048"])
        ax.set_ylim(5, 2200 if not i else 260)
        ticks = [10, 20, 50, 100, 200] + ([] if i else [500, 1000, 2000])
        ax.set_yticks(ticks, [f"{x:,}" for x in ticks])
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=14, pad=17)
        ax.set_xlabel("Training observations", labelpad=8)
        ax.grid(axis="y", color=RULE)
        ax.tick_params(pad=6)
        for j, (law, method, sd, label, color) in enumerate(series):
            r = [
                v
                for v in rows
                if v["law"] == law and v["method"] == method and float(v["sigma"]) == sd
            ]
            assert len(r) == 9
            x, y, lw, hi = ([float(v[k]) for v in r] for k in ("n", "median", "low", "high"))
            ax.fill_between(x, lw, hi, color=color, alpha=0.10, linewidth=0)
            ax.plot(
                x,
                y,
                color=color,
                ls=["-", "--", ":"][j],
                marker=["o", "s", "^"][j],
                markerfacecolor="white",
                lw=1.85,
                ms=4.8,
                label=label,
            )
        ax.legend(frameon=False, fontsize=9.5, loc="upper left", borderaxespad=0.24)
    finish(
        fig,
        "phase_precision.png",
        "Median of 32 draws with paired-bootstrap 95% bands. Noise SD 0.03. Both scales logarithmic. The gap limit uses two laws identical on all training inputs.",
    )


def cadence():
    rows = read(OUT / "cadence_replication_scores/contrasts.csv")
    assert len(rows) == 120 and sum(x["passes"] == "True" for x in rows) == 63
    data = {(r["task"][8:], r["model"], r["control"]): r for r in rows}
    names = ("linear", "abs", "cubic", "skew", "slow", "serial")
    labels = ("Linear", "Absolute", "Cubic", "Asymmetric", "Saturating", "Two stages")
    fig = page(
        "How time enters the model matters across all six systems",
        "Error reduction on four times as many commands over the same span. Positive differences favor the named change.",
        h=6.45,
    )
    pairs = (
        (
            "A constant time feature at the input",
            (
                ("fixed_diag", "hybrid_diag", "Diagonal"),
                ("fixed_feedback", "hybrid_feedback", "Cubic feedback"),
            ),
        ),
        (
            "Replace the diagonal update",
            (
                ("fixed_feedback", "fixed_diag", "Cubic feedback"),
                ("fixed_hinge", "fixed_diag", "Two slopes"),
            ),
        ),
    )
    for i, (title, series) in enumerate(pairs):
        ax = fig.add_axes([0.136 + 0.464 * i, 0.234, 0.348, 0.425])
        ax.set_title(title, loc="left", fontsize=13.5, pad=35)
        ax.axhspan(-0.5, 1.5, color=RULE, alpha=0.35)
        ax.grid(axis="x", color=RULE, lw=0.7)
        ax.axvline(0, color=MUTED, lw=1.1)
        ax.set_axisbelow(True)
        for j, (model, ctrl, label) in enumerate(series):
            tone = (ACCENT, INK, WARM)[i + j]
            for k, law in enumerate(names):
                r = data[law, model, ctrl]
                x, lo, hi = [1000 * float(r[key]) for key in ("benefit", "low", "high")]
                assert (-6 if i else -1) < lo < x < hi < (12 if i else 21)
                assert int(r["qualified"]) == 16
                y = 5 - k + 0.155 - 0.31 * j
                ax.plot([lo, hi], [y, y], lw=1.8, color=tone)
                ax.plot(
                    x,
                    y,
                    "o" if not i + j else ("s" if i + j == 1 else "D"),
                    ms=6.5,
                    mec=tone,
                    mew=1.5,
                    mfc=tone if r["passes"] == "True" else "white",
                    label=label if k == 0 else None,
                )
        ax.set_ylim(-0.55, 5.55)
        ax.set_yticks(range(5, -1, -1), labels if not i else [])
        ax.tick_params(axis="y", pad=8, length=0)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.015),
            frameon=False,
            ncol=2,
            borderaxespad=0,
            fontsize=10,
            handlelength=1.25,
            columnspacing=1.5,
        )
        ax.set_xlabel("Reduction in RMSE  ×  1,000", labelpad=7)
        ax.set_xlim((-1, 21) if not i else (-6, 12))
        ax.set_xticks([0, 4, 8, 12, 16, 20] if not i else [-4, 0, 4, 8, 12])
    finish(
        fig,
        "cadence.png",
        "Bars give paired 95% intervals over 16 seeds. Filled marks pass all decision rules across 120 tests. Shading marks the two new systems.",
    )


def read_precision():
    rows = read(OUT / "read_precision/summary.csv")
    assert len(rows) == 18 * 19
    fig = page(
        "A correct top key can still lose the phase",
        "Averaged error over waits from T to 2T, with the true dynamics known. Each point uses 65,536 dictionaries.",
        h=6.6,
    )

    def series(kind, j):
        g = [a for a in rows if a["kind"] == kind and int(a["level"]) == j]
        assert len(g) == 19
        return lambda k: np.array([float(r[k]) for r in g])

    ax = fig.add_axes([0.083, 0.225, 0.385, 0.45])
    bx = fig.add_axes([0.56, 0.225, 0.395, 0.45])
    for a in (ax, bx):
        a.set_xscale("log", base=2)
        a.set_ylim(-0.04, 1.10)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.grid(axis="y", color=RULE)
        a.axhline(1, lw=1.1, color=MUTED, ls=(0, (4, 4)))
        a.set_axisbelow(True)
    ax.set_title(
        "Lowest possible MSE as a share of predicting zero", loc="left", pad=19, fontsize=13
    )
    for j, color in zip((4, 8, 12), (WARM, INK, ACCENT), strict=True):
        r = series("head", j)
        ax.plot(
            r("time"),
            r("bayes") / r("zero"),
            lw=2.3,
            color=color,
            marker="o",
            ms=3.7,
            label=f"1 / {2**j:,}",
        )
    ticks = 2 ** np.arange(0, 19, 3)
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
    ax.set_xlim(0.8, 2**18.2)
    ax.set_xlabel("Wait scale T", labelpad=9)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.995, 0.52),
        title="Other weight / target",
        frameon=False,
        fontsize=10,
        title_fontsize=10.5,
    )
    bx.set_title("One more bit doubles the time scale", loc="left", pad=19, fontsize=13)
    for j, color in zip((4, 8, 12, 16), (WARM, MUTED, INK, ACCENT), strict=True):
        r = series("bits", j)
        bx.plot(
            r("time") / 2**j,
            r("bayes") / r("zero"),
            lw=1.8,
            color=color,
            marker="o",
            ms=4,
            mfc="white" if j == 16 else color,
            label=f"{j} bits",
        )
    bx.set_xlim(2**-6.3, 2**4.4)
    bx.set_xticks(2.0 ** np.arange(-6, 5, 2), ["1/64", "1/16", "1/4", "1", "4", "16"])
    bx.set_xlabel("Wait scale T / number of code values", labelpad=9)
    bx.legend(loc="upper left", bbox_to_anchor=(0.02, 0.896), frameon=False, fontsize=10)
    finish(
        fig,
        "read_precision.png",
        "Left, one softmax head with three equal off-target weights. Right, a uniform code on the two command intervals. The dashed line marks loss of all predictive gain.",
    )


def read_optimization():
    fits = read(OUT / "read_optimization/scores.csv")
    scores = read(OUT / "read_rescore/scores.csv")
    series = {(r["seed"], r["start"], r["lam"], r["steps"]): r for r in scores if r["time"] == "32"}
    assert len(series) == 16 * 2 * 2 * 17
    steps = 2 ** np.arange(5, 16)
    fig = page(
        "The right key can win long before the forecast is accurate",
        "Both reads identify the key after one step from uniform logits. Only the centered read reaches .10 RMSE by the last checkpoint.",
        h=6.6,
    )
    ax = fig.add_axes([0.085, 0.225, 0.387, 0.45])
    bx = fig.add_axes([0.555, 0.225, 0.398, 0.45])
    for a in (ax, bx):
        a.set_xscale("log", base=2)
        a.set_xlim(27, 38000)
        a.set_xticks(steps[::2], [f"{v:,}" for v in steps[::2]])
        a.set_xlabel("Full-batch gradient steps", labelpad=10)
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
    ax.set_title("Squared loss on short training pulses", loc="left", pad=19, fontsize=13)
    ax.set_yscale("log")
    ax.set_ylim(1e-31, 0.6)
    ax.set_yticks(10.0 ** np.arange(0, -32, -5))
    bx.set_title("Position RMSE after a wait of 32 to 64", loc="left", pad=19, fontsize=13)
    bx.axhline(0.1, color=MUTED, ls=(0, (4, 4)), lw=1)
    bx.set_ylim(-0.025, 0.8)
    bx.set_yticks(np.arange(0, 0.81, 0.1))
    for lam, color, label in [
        ("0.0", WARM, "Ordinary softmax"),
        ("0.25", ACCENT, "Centered softmax"),
    ]:
        data = []
        for r in fits:
            if r["lam"] != lam or r["time"] != "32" or r["start"] != "zero" or int(r["steps"]) < 32:
                continue
            score = series[r["seed"], r["start"], lam, r["steps"]]
            assert r["first_top"] == "1" and r["read"] == score["old"]
            data.append([int(r["steps"]), float(r["loss"]), float(score["refined"])])
        data = np.array(sorted(data)).reshape(len(steps), 16, 3)
        assert (data[:, :, 0] == steps[:, None]).all()
        for j, a in enumerate((ax, bx), 1):
            lo, mid, hi = np.quantile(data[:, :, j], [0.25, 0.5, 0.75], axis=1)
            assert min(lo) >= a.get_ylim()[0] and max(hi) <= a.get_ylim()[1]
            a.fill_between(steps, lo, hi, alpha=0.13, color=color, lw=0)
            a.plot(steps, mid, marker="o", lw=2.3, ms=4, color=color, label=label)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    finish(
        fig,
        "read_optimization.png",
        "Median and middle half of 16 training draws with known motion. Each fit uses 32 pulse labels. Hard selection gives zero test error from step one.",
    )


def alignment():
    rows = read(OUT / "alignment/contrasts.csv")
    policies = [r for r in rows if r["family"] == "order" and r["model"] == "hybrid_feedback"]
    layers = [r for r in rows if r["family"] == "layer" and r["model"] == "hybrid_feedback"]
    assert len(policies) == 10 and all(r["passes"] == "True" for r in policies)
    assert len(layers) == 15 and sum(r["passes"] == "True" for r in layers) == 6
    fig = page(
        "Changing the command order helped more consistently",
        "The same 16 training draws per system. Each test holds a strong command for 32 steps, then switches its sign.",
        h=7.0,
    )
    ax = fig.add_axes([0.12, 0.209, 0.344, 0.44])
    bx = fig.add_axes([0.6, 0.209, 0.354, 0.44])
    laws = ("linear", "edge", "abs", "cubic", "skew")
    for a in (ax, bx):
        a.set_yticks(range(5), ["Linear", "Edge", "Absolute", "Cubic", "Asymmetric"])
        a.set_ylim(4.52, -0.52)
        a.set_axisbelow(True)
        a.grid(axis="x", color=RULE)
    ax.set_title("Same feedback hybrid, three training sets", loc="left", fontsize=13, pad=47)
    bx.set_title("Same reversed order, different sublayers", loc="left", fontsize=13, pad=47)
    for i, k in enumerate(laws):
        group = [r for r in policies if r["law"] == k]
        assert group[0]["candidate"] == group[1]["candidate"]
        x = [float(group[0]["baseline"]), float(group[1]["baseline"]), float(group[0]["candidate"])]
        ax.plot([min(x), max(x)], [i, i], lw=2, color=RULE)
        for j, (label, color) in enumerate(
            zip(("Uniform", "Hold", "Reverse"), (WARM, INK, ACCENT), strict=True)
        ):
            ax.scatter(
                x[j],
                i,
                color=color,
                marker=("o", "s", "D")[j],
                s=64,
                edgecolor="white",
                lw=0.7,
                zorder=3,
                label=label if i == 0 else None,
            )
        for j, (model, label, color) in enumerate(
            zip(
                ("hybrid_diag", "token_swiglu", "token_gru"),
                ("Diagonal", "SwiGLU", "GRU"),
                (INK, WARM, ACCENT),
                strict=True,
            )
        ):
            (r,) = [r for r in layers if r["control"] == model and r["law"] == k]
            y = i + (j - 1) * 0.213
            lo, v, hi = (float(r[p]) for p in ("low", "benefit", "high"))
            bx.plot([lo, hi], [y, y], color=color, lw=1.7)
            bx.scatter(
                v,
                y,
                s=43,
                color=color if r["passes"] == "True" else "white",
                edgecolor=color,
                lw=1.5,
                zorder=3,
                label=label if i == 0 else None,
            )
    ax.set_xlim(0, 0.05)
    bx.axvline(0, color=MUTED, ls=(0, (4, 4)), lw=1.2)
    bx.set_xlim(-0.012, 0.022)
    ax.set_xlabel("Final RMSE   ·   lower is better", labelpad=10)
    bx.set_xlabel("RMSE reduction from feedback   ·   higher is better", labelpad=10)
    for a in (ax, bx):
        a.legend(
            loc="lower left",
            bbox_to_anchor=(-0.035, 1.01),
            frameon=False,
            ncol=3,
            handletextpad=0.3,
            columnspacing=1.3,
            fontsize=10,
        )
    finish(
        fig,
        "alignment.png",
        "All 10 order comparisons at left passed. At right, lines give paired 95% intervals. Filled points pass all criteria after Holm adjustment over 55 tests.",
    )


def displacements():
    scores = read(OUT / "displacement_replication_scores/scores.csv")
    assert len(scores) == 912 and sum(r["id_ok"] == "True" for r in scores) == 832
    fig = page(
        "The best motion model changes with the system",
        "Trained on two displacements. Each point averages terminal RMSE across 16 system and training draws, after a 32 to 64 unit wait.",
        h=7.4,
    )
    arms = [
        ("soft_single", "Line · softmax"),
        ("centered_single", "Line · centered"),
        ("projected_single", "Line · projected"),
        ("soft_basis", "Basis · softmax"),
        ("centered_basis", "Basis · centered"),
        ("projected_basis", "Basis · projected"),
        ("sharp_basis", "Basis · sharp"),
        ("soft_damped", "Damped · softmax"),
        ("centered_damped", "Damped · centered"),
        ("centered_hybrid", "Rotation hybrid *"),
        (None, "Predict zero"),
    ]
    for j, (law, title) in enumerate(
        [
            ("line", "Linear angular rate"),
            ("ripple", "Rate with ripples"),
            ("decay", "Damped rotation"),
        ]
    ):
        a = fig.add_axes([0.19 + 0.264 * j, 0.205, 0.236, 0.44])
        a.set_title(title, loc="left", fontsize=13, pad=17)
        a.set_xlim(-0.05, 1.25)
        a.set_xticks([0, 0.3, 0.6, 0.9, 1.2])
        a.set_yticks(range(len(arms)), [n if j == 0 else "" for _, n in arms])
        a.set_ylim(len(arms) - 0.48, -0.5)
        a.grid(axis="x", color=RULE)
        a.set_axisbelow(True)
        for cut in (2.5, 6.5, 8.5, 9.5):
            a.axhline(cut, lw=0.7, color=RULE)
        for i, (m, _) in enumerate(arms):
            data = [
                r
                for r in scores
                if r["task"] == "pulses_" + law and r["model"] == (m or "projected_single")
            ]
            assert len(data) == 16 and sum(r["id_ok"] == "True" for r in data) == (
                13 if m == "centered_hybrid" else 16
            )
            x, y = [
                np.mean([float(r[("" if m else "zero_") + key]) for r in data])
                for key in ("third", "twelve")
            ]
            assert 0 < min(x, y) <= max(x, y) < 1.23
            a.plot([x, y], [i, i], color=RULE, lw=2.5)
            a.scatter(
                x,
                i,
                marker="o",
                s=48,
                color=ACCENT,
                zorder=3,
                label="Three displacements" if i == j == 0 else None,
            )
            a.scatter(
                y,
                i,
                marker="D",
                s=50,
                facecolor="none",
                edgecolor=WARM,
                lw=1.45,
                zorder=4,
                label="Twelve displacements" if i == j == 0 else None,
            )
        if j == 1:
            a.set_xlabel("Mean terminal RMSE   ·   lower is better", labelpad=10)
    fig.legend(
        loc="center left", bbox_to_anchor=(0.029, 0.737), frameon=False, ncol=2, handletextpad=0.3
    )
    finish(
        fig,
        "displacements.png",
        "* The Transformer with 16 rotation planes passed the ID gate on 13 of 16 draws per system. All other models shown passed on 16. Twelve pulses are exploratory.",
    )


def shear_calibration():
    rows = read(OUT / "shear_calibration/summary.csv")
    assert len(rows) == 66
    fig = page(
        "Two ways to spend exactly the same calibration budget",
        "Estimate two unknown phases from noisy scalar measurements. Both designs use the same number of labels at every length.",
        h=6.85,
    )
    ax = fig.add_axes([0.081, 0.21, 0.381, 0.438])
    bx = fig.add_axes([0.548, 0.21, 0.408, 0.438])
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.set_ylim(-0.026, 0.546)
        a.set_yticks(np.arange(0, 0.51, 0.1))
        a.axhline(0.5, lw=1, color=MUTED, ls=(0, (4, 4)))
    ax.set_title("Testing 20% beyond training length", loc="left", pad=20, fontsize=13)
    ax.set_ylabel("Mean squared error", labelpad=9)
    bx.set_title("Training through 480 letters", loc="left", pad=20, fontsize=13)
    for a, group, key in (
        (ax, [r for r in rows if r["ratio"] == "1.2"], "L"),
        (bx, [r for r in rows if r["L"] == "480"], "m"),
    ):
        x = np.array([int(r[key]) for r in group])
        for tag, name, color, marker in [
            ("random", "Random commands", WARM, "s"),
            ("chosen", "Alternating commands", ACCENT, "o"),
        ]:
            y = np.array([float(r[tag]) for r in group])
            se = np.array([float(r[tag + "_se"]) for r in group])
            a.errorbar(
                x,
                y,
                yerr=2 * se,
                marker=marker,
                color=color,
                lw=2,
                ms=5,
                elinewidth=1,
                capsize=3,
                label=name,
            )
            if a is bx:
                a.plot(
                    x,
                    [float(r[tag + "_lower"]) for r in group],
                    color=color,
                    lw=1.55,
                    ls=":",
                    label=name.split()[0] + " lower bound",
                )
        a.set_xticks(x if a is ax else x[::2])
    ax.set_xscale("log", base=2)
    ax.set_xticks([20, 40, 80, 160, 320, 480], ["20", "40", "80", "160", "320", "480"])
    ax.legend(loc="center right", frameon=False, fontsize=10)
    ax.set_xlabel("Maximum training length in letters", labelpad=9)
    bx.set_xlabel("Test length in letters", labelpad=9)
    bx.annotate(
        ".0061 at 576",
        xy=(576, 0.00613),
        xytext=(525, 0.113),
        arrowprops=dict(arrowstyle="->", color=ACCENT),
        color=ACCENT,
        fontsize=10,
    )
    caption = bx.text(
        629, 0.225, "Both designs approach\nthe zero forecast", fontsize=10, color=MUTED
    )
    fig.canvas.draw()
    assert caption.get_window_extent().x1 < bx.bbox.x1
    finish(
        fig,
        "shear_calibration.png",
        "One letter uses two short rotations. Bars show two standard errors across 16 blocks. Dotted lines at right are design-specific lower bounds. Zero gives .5 MSE.",
    )


def linked():
    from collections import Counter

    path = OUT / "linked"
    scores = read(path / "scores.csv")
    words = read(path / "words.csv")
    codes = read(path / "codes.csv")
    assert len(words) == 2046 and len(codes) == 960 and len(scores) == 60
    fig = page(
        "A bounded oscillator can lose a bit to rounding",
        "One duration selects a binary string. Every later command is fixed. The final position must reveal the last bit.",
        h=6.7,
    )
    ax = fig.add_axes([0.079, 0.21, 0.408, 0.44])
    bx = fig.add_axes([0.58, 0.21, 0.366, 0.44])
    ax.set_title(
        "Best possible decoder after rounding the duration", loc="left", fontsize=13, pad=19
    )
    mat = np.array(
        [float(r["minimum_error"]) for r in sorted(codes, key=lambda r: (int(r["n"]), int(r["b"])))]
    ).reshape(10, 96)
    import matplotlib.colors as mc

    cmap = mc.LinearSegmentedColormap.from_list("bit", ["#f2f6f7", "#91acaa", INK])
    im = ax.imshow(
        mat[:, :60],
        extent=(0.5, 60.5, 0.5, 10.5),
        origin="lower",
        aspect="auto",
        interpolation="none",
        cmap=cmap,
        vmin=0,
        vmax=0.5,
    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.145, 0.722, 0.17, 0.013]),
        orientation="horizontal",
        ticks=[0, 0.25, 0.5],
    )
    bar.ax.xaxis.set_ticks_position("top")
    bar.ax.tick_params(labelsize=9)
    bar.outline.set_visible(False)
    ax.set_yticks(range(1, 11))
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_ylabel("Length in bits", labelpad=8)
    ax.set_xlabel("Fractional bits retained in duration", labelpad=9)
    ax.text(4, 9.2, "Chance error", color="white", fontsize=11)
    ax.text(42, 4.2, "Exact", color=INK, fontsize=11)
    bx.set_title("Final-bit error with binary64", loc="left", fontsize=13, pad=19)
    values = [float(r["start"]) for r in sorted(words, key=lambda r: r["word"]) if r["n"] == "10"]
    mistakes = sum((Counter(values[::2]) & Counter(values[1::2])).values())
    assert len(set(values)) == 857 and mistakes == 167
    rates = [mistakes / len(values)] + [
        float(r["bit_error"])
        for r in scores
        if r["n"] == "10" and r["mode"] in ("rounded64", "double_1", "double_10")
    ]
    bx.set_xlim(-0.55, 3.55)
    bx.set_ylim(0, 0.55)
    bx.grid(axis="y", color=RULE)
    bx.set_axisbelow(True)
    bx.set_yticks(np.arange(0, 0.51, 0.1), [f"{k * 10}%" for k in range(6)])
    bx.bar(range(4), rates, width=0.66, color=[INK, ACCENT, WARM, WARM])
    bx.set_xticks(
        range(4), ["Best\ndecoder", "Only start\nrounded", "Single\nstep", "Ten\nsubsteps"]
    )
    for i, v in enumerate(rates):
        bx.text(i, v + 0.015, f"{v:.1%}", fontsize=11, color=INK, ha="center")
    finish(
        fig,
        "linked.png",
        "Left uses uniform grids. Right covers all 1,024 ten-bit strings and separates rounding the first duration from rounding later rotations.",
    )


def shear_scaling():
    from scipy.special import ndtr

    rows = read(OUT / "shear_scaling/summary.csv")
    fig = page(
        "The calibration threshold sharpens on longer words",
        "The test uses 32,768 fair words at each length. The vertical axis is mean squared error. Guessing zero gives .5.",
        h=6.75,
    )
    ax = fig.add_axes([0.076, 0.215, 0.394, 0.443])
    bx = fig.add_axes([0.56, 0.215, 0.397, 0.443])
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.set_ylim(-0.025, 0.53)
        a.set_yticks(np.arange(0, 0.51, 0.1))
    ax.set_title("Rounding each starting angle", loc="left", fontsize=13, pad=18)
    bx.set_title("Limits from noisy training observations", loc="left", fontsize=13, pad=18)
    for m, color in [(64, WARM), (1024, INK), (16384, ACCENT)]:
        b = [r for r in rows if r["kind"] == "bits" and int(r["m"]) == m]
        ax.plot(
            [float(r["scale"]) for r in b],
            [float(r["low"]) for r in b],
            color=color,
            lw=1.8,
            label=f"{m:,} letters",
            marker="o",
            ms=3.7,
        )
        c = [r for r in rows if r["kind"] == "length" and int(r["m"]) == m]
        x = [int(r["x"]) / m * 100 for r in c]
        low, high = ([float(r[k]) for r in c] for k in ("low", "high"))
        if m != 64:
            bx.fill_between(x, low, high, alpha=0.19, color=color)
            bx.plot(x, low, ls="--", lw=1.6, color=color)
            bx.plot(x, high, lw=1.9, color=color, label=f"{m:,} letters", marker="o", ms=3.7)
    x = np.linspace(-3.1, 3.1)
    ax.plot(x, 0.5 * ndtr(-x), color=MUTED, lw=1.5, ls=":", label="Limit")
    ax.set_xlim(-3.16, 3.16)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    ax.set_xlabel("Angle precision relative to threshold (standard deviations)", labelpad=9)
    ax.set_ylabel("Mean squared error", labelpad=10)
    bx.axvline(82.336, color=MUTED, ls=":", lw=1.4)
    bx.set_xlim(71.5, 91)
    bx.set_xticks([72, 75, 78, 81, 84, 87, 90], ["72%", "75%", "78%", "81%", "84%", "87%", "90%"])
    bx.set_xlabel("Longest training word as a share of test length", labelpad=9)
    bx.legend(loc="upper right", frameon=False, fontsize=10)
    bx.text(82.95, 0.30, "82.34% limit", color=MUTED, fontsize=10)
    finish(
        fig,
        "shear_scaling.png",
        "Left uses the optimal forecast given two rounded angles. At right, shading spans sampled lower (dashed) and upper (solid) bounds on optimal error.",
    )


def return_timing():
    rows = read(OUT / "return_timing/summary.csv")
    assert len(rows) == 420
    fig = page(
        "What a single measurement can reveal",
        "The first return stops a little early. Moving the measurement within the second return changes how well we can estimate its rate.",
        h=6.75,
    )
    ax = fig.add_axes([0.084, 0.218, 0.385, 0.44])
    bx = fig.add_axes([0.576, 0.218, 0.384, 0.44])
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.set_yscale("log")
    ax.set_title("Labels to distinguish two rates at 90% accuracy", loc="left", fontsize=13, pad=18)
    bx.set_title("Prediction error at a larger timing change", loc="left", fontsize=13, pad=18)
    for tag, c, label in [("end", WARM, "At the end"), ("mid", ACCENT, "Halfway through")]:
        g = [r for r in rows if r["d"] == "1" and r["read"] == tag]
        k = [r for r in g if r["power"] == "0" and int(r["j"]) <= 8]
        assert len(k) == 8
        ax.plot(
            [int(r["j"]) for r in k],
            [int(r["required"]) for r in k],
            marker="o",
            lw=2.1,
            label=label,
            color=c,
        )
        p = [r for r in g if r["j"] == "4"]
        x = [int(r["labels"]) for r in p]
        y = [float(r["mse"]) for r in p]
        se = [2 * float(r["mse_se"]) for r in p]
        bx.errorbar(x, y, yerr=se, color=c, lw=1.9, marker="o", capsize=3, label=label)
    ax.legend(loc="upper left", frameon=True, edgecolor="none", framealpha=1, fontsize=10)
    ax.set_ylabel("Required observations", labelpad=9)
    ax.set_xticks(np.arange(1, 9), [f"1/{2**j}" for j in range(1, 9)])
    ax.set_xlabel(r"Size of timing change, $\varepsilon$", labelpad=9)
    bx.set_xscale("log")
    bx.set_xlabel(r"Training observations at $\varepsilon=1/16$", labelpad=9)
    bx.set_ylabel("Mean squared error", labelpad=9)
    bx.legend(loc="lower left", frameon=False, fontsize=10)
    bx.annotate(
        "3,099",
        xy=(3099, 0.00544),
        xytext=(250, 0.00265),
        color=ACCENT,
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=ACCENT),
    )
    bx.annotate(
        "93,340",
        xy=(93340, 0.00543),
        xytext=(215000, 0.011),
        color=WARM,
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=WARM),
    )
    finish(
        fig,
        "return_timing.png",
        "Left gives exact Gaussian counts for two hypotheses. Right simulates noisy means for a continuous rate, with two standard errors over 16 blocks. Both use d = 1.",
    )


def exchange():
    scores = read(OUT / "exchange_replication_scores/scores.csv")
    reference = read(OUT / "exchange_reference/scores.csv")
    assert len(scores) == 1200 and len(reference) == 99
    fig = page(
        "The same weights extrapolate three different ways",
        "Two noisy measurements per training history. The test has four larger timing changes. Lower terminal RMSE is better.",
        h=6.95,
    )
    ax = fig.add_axes([0.163, 0.2, 0.333, 0.46])
    bx = fig.add_axes([0.665, 0.22, 0.286, 0.405])
    models = ["shared", "affine", "liquid", "cfc", "gru", "swiglu", "fit"]
    ax.set_title("Timing the second measurement", loc="left", fontsize=13, pad=17)
    ax.set_xlim(0, 0.17)
    ax.set_ylim(-0.7, 6.7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    ax.set_yticks(
        range(len(models)),
        ["Scalar rate", "Affine", "Liquid", "CfC", "GRU", "SwiGLU", "Least squares"],
    )
    ax.set_xlabel("Mean terminal RMSE on the state law", labelpad=10)
    ax.set_xticks([0, 0.04, 0.08, 0.12, 0.16])

    def values(model, design, world="state", clock="state"):
        data = (
            reference
            if model == "fit"
            else [r for r in scores if r["clock"] == clock and r["model"] == model]
        )
        group = [
            float(r["large4_" + world]) for r in data if r["task"] == "exchange_line_" + design
        ]
        assert len(group) == 16
        return np.mean(group)

    for i, m in enumerate(models):
        pair = [values(m, d) for d in ("end", "mid")]
        ax.plot(pair, [i, i], color=RULE, lw=3)
        for x, color, mark, label in zip(
            pair, (WARM, ACCENT), ("s", "o"), ("End", "Middle"), strict=True
        ):
            ax.scatter(
                x, i, color=color, marker=mark, s=54, zorder=4, label=label if not i else None
            )
    ax.legend(loc="upper right", frameon=True, edgecolor="none", framealpha=1, fontsize=10)
    keys = ["state", "power", "local"]
    labels = ["State", "Power", "Local"]
    mat = np.array([[values("swiglu", "mid", w, c) for c in keys] for w in keys])
    assert np.array_equal(mat.argmin(1), np.arange(3))
    bx.set_title("SwiGLU rate at fixed weights", loc="left", fontsize=13, pad=37)
    bx.set_xticks(range(3), labels)
    bx.xaxis.tick_top()
    bx.set_yticks(range(3), labels)
    bx.tick_params(pad=8)
    bx.set_xlabel("Rate input used at test time", labelpad=13)
    bx.set_ylabel("True rate input", labelpad=12)
    from matplotlib.colors import LinearSegmentedColormap

    bx.imshow(
        mat,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("cell", [ACCENT, "#e8f3f3", "#f4e7dc"]),
        vmin=0.022,
        vmax=0.12,
    )
    for (i, j), val in np.ndenumerate(mat):
        bx.text(
            j,
            i,
            f"{val:.3f}",
            ha="center",
            va="center",
            color="white" if i == j else INK,
            weight="bold" if i == j else "normal",
            fontsize=12,
        )
    finish(
        fig,
        "exchange.png",
        "Means over 16 draws for the linear gain law. At right, all three continuations agree on every training history and use the same fitted rate network.",
    )


def timing_horizon():
    rows = read(OUT / "timing_horizon/summary.csv")
    fig = page(
        "A single small timing change can become a large signal",
        r"Alternating commands with $\varepsilon=2^{-32}$ and $d=1$ at left. A check across all 15 perturbation and degree pairs at right.",
        h=6.4,
    )
    ax = fig.add_axes([0.086, 0.21, 0.38, 0.45])
    bx = fig.add_axes([0.605, 0.21, 0.36, 0.45])
    ax.set_title("Separation of the two extreme laws", loc="left", pad=18, fontsize=13)
    bx.set_title("Does the derivative predict the gap?", loc="left", pad=18, fontsize=13)
    for a in (ax, bx):
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
        a.set_yscale("log")
        a.spines["bottom"].set_visible(False)
        a.minorticks_off()
    for mode, color, label in [("mid", WARM, "Inside"), ("end", ACCENT, "End")]:
        example = [r for r in rows if (r["d"], r["j"], r["read"]) == ("1", "32", mode)]
        ax.plot(
            [int(r["n"]) for r in example],
            [float(r["gap"]) for r in example],
            "o-",
            markersize=4,
            lw=2.2,
            color=color,
            label=label,
        )
    ax.set_xticks([2, 32, 64, 96, 139])
    ax.set_yticks([1e-30, 1e-24, 1e-18, 1e-12, 1e-6, 1])
    ax.set_ylim(1e-31, 100)
    ax.set_ylabel("Absolute difference in position", labelpad=10)
    ax.set_xlabel("Number of commands", labelpad=10)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    late = [
        r for r in rows if r["read"] == "end" and int(r["n"]) - int(r["K"]) in (-8, -4, -2, 0, 3, 8)
    ]
    assert len(late) == 90
    bx.axvline(3, color=MUTED, lw=1, ls="--", zorder=1)
    for i, t in enumerate((-8, -4, -2, 0, 3, 8)):
        group = [r for r in late if int(r["n"]) - int(r["K"]) == t]
        for x, r in zip(i + np.linspace(-0.23, 0.23, 15), group, strict=True):
            change = float(r["lo"]) < 0 < float(r["hi"])
            bx.scatter(
                x,
                float(r["gap"]) / float(r["reference"]),
                c=WARM if change else ACCENT,
                s=27 if change else 20,
                marker="x" if change else "o",
                zorder=3,
            )
    bx.set_xticks(range(6), ["−8", "−4", "−2", "0", "+3", "+8"])
    bx.set_yticks([0.001, 0.01, 0.1, 1], [".001", ".01", ".1", "1"])
    bx.set_ylim(0.001, 2.1)
    bx.set_ylabel("Gap / absolute derivative at zero", labelpad=8)
    bx.set_xlabel("Commands relative to predicted length K", labelpad=10)
    bx.text(
        0.025,
        0.124,
        "×   Sign reversal on the\nfive tested coefficients",
        color=WARM,
        transform=bx.transAxes,
        fontsize=11,
    )
    finish(
        fig,
        "timing_horizon.png",
        "Inside and end use different initial angles. At right, each point is an endpoint design. The dashed line marks the first predicted order-one signal.",
    )


def exchange_identification():
    rows = read(OUT / "exchange_identification/summary.csv")
    assert len(rows) == 436
    fig = page(
        "The same physical state can expose three different clocks",
        r"Number of observations per query for a linearized standard error of 0.1. Each run uses three queries and $\varepsilon=2^{-12}$.",
        h=6.25,
    )
    for i, label in enumerate(("Midpoint measurement", "Endpoint measurement")):
        ax = fig.add_axes([0.083 + 0.48 * i, 0.21, 0.387, 0.45])
        ax.set_title(label, loc="left", fontsize=14, pad=20)
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.set_ylim(1e3, 1e23)
        ax.set_yticks([1e4, 1e8, 1e12, 1e16, 1e20])
        ax.set_xticks(
            [2, 6, 10, 14, 18, 22, 26], [r"$2^{%d}$" % p for p in (2, 6, 10, 14, 18, 22, 26)]
        )
        ax.set_xlim(1.6, 26.4)
        ax.grid(axis="y", color=RULE)
        ax.spines["bottom"].set_visible(False)
        ax.set_xlabel("Maximum repeated commands before switching", labelpad=8)
        a = [
            r
            for r in rows
            if r["j"] == "12" and r["read"] == ("end" if i else "mid") and int(r["p"]) >= 2
        ]
        for key, title, col, mark in [
            ("state", "State", ACCENT, "o"),
            ("power", "Power scan", INK, "s"),
            ("local", "Local", WARM, "^"),
        ]:
            vals = [np.ceil((float(r[key + "_se"]) / 0.1) ** 2) for r in a]
            ax.plot(
                [int(r["p"]) for r in a], vals, color=col, marker=mark, lw=2.15, ms=3.5, label=title
            )
        if not i:
            ax.legend(frameon=False, loc="upper right", ncols=3, fontsize=10)
            ax.set_ylabel("Replicates per query", labelpad=8)
    finish(
        fig,
        "exchange_identification.png",
        "All three coefficients are unknown. The curves use the derivative at zero and independent noise of SD 0.05. Long designs include neutral pairs.",
    )


def pulse_symmetry():
    folder = OUT / "pulse_symmetry"
    gaps = read(folder / "binary.csv")
    risks = read(folder / "recovery.csv")
    assert all(t["labels"] == "" for t in gaps if t["mode"] == "equal")
    fig = page(
        "A sign can disappear at the endpoint",
        "Two equal pulses can mask opposite feedback coefficients. Changing either pulse or the time of the reading exposes the sign.",
        h=6.4,
    )
    ax = fig.add_axes([0.086, 0.216, 0.377, 0.44])
    bx = fig.add_axes([0.598, 0.216, 0.365, 0.44])
    ax.set_title("Cost of 90% binary accuracy", loc="left", pad=19, fontsize=13)
    bx.set_title("Predicting a fresh midpoint reading", loc="left", pad=19, fontsize=13)
    for a in (ax, bx):
        a.set_yscale("log")
        a.set_axisbelow(True)
        a.grid(axis="y", color=RULE)
        a.minorticks_off()
        a.spines["bottom"].set_visible(False)
    for mode, label, col, sym in [
        ("mid", "Midpoint", ACCENT, "o"),
        ("unequal", "Unequal pulses", INK, "s"),
        ("local", "Local effect", WARM, "^"),
    ]:
        vals = [q for q in gaps if q["mode"] == mode and int(q["j"]) <= 12]
        ax.plot(
            [int(q["j"]) for q in vals],
            [float(q["labels"]) for q in vals],
            lw=2,
            marker=sym,
            ms=4,
            color=col,
            label=label,
        )
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_xticks([3, 6, 9, 12], ["1/8", "1/64", "1/512", "1/4,096"])
    ax.set_yticks([1e2, 1e8, 1e14, 1e20, 1e26])
    ax.set_ylim(10, 1e30)
    ax.set_xlabel("Maximum pulse cosine", labelpad=9)
    ax.set_ylabel("Independent position labels", labelpad=10)
    subset = [q for q in risks if q["j"] == "4" and q["name"] == "forecast"]
    bound = float(
        next(q["mse"] for q in risks if q["name"] == "paired_floor" and q["mode"] == "blind")
    )
    bx.axhline(bound, color=MUTED, lw=1, ls="--")
    for mode, col, sym, desc in [
        ("mid", ACCENT, "o", "Midpoint"),
        ("local", WARM, "^", "Local effect"),
        ("mismatch", INK, "s", "Unequal"),
        ("blind", "#7d4f99", "D", "Hidden sign"),
    ]:
        points = [t for t in subset if t["mode"] == mode]
        bx.errorbar(
            [float(t["total"]) for t in points],
            [float(t["mse"]) for t in points],
            yerr=[float(t["se"]) for t in points],
            lw=2,
            marker=sym,
            ms=5,
            color=col,
            capsize=3,
        )
        t = points[-1]
        bx.annotate(
            desc,
            (float(t["total"]), float(t["mse"])),
            xytext=(-5, 11 if mode == "blind" else -17),
            textcoords="offset points",
            color=col,
            ha="right",
            fontsize=10,
        )
    bx.set_xscale("log")
    bx.set_ylim(3e-7, 0.12)
    bx.set_xlim(150, 1.4e12)
    bx.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    bx.set_xticks([1e3, 1e6, 1e9, 1e12])
    bx.set_xlabel("Total scalar labels at a maximum cosine of 1/16", labelpad=8)
    bx.set_ylabel("Prediction MSE", labelpad=8)
    finish(
        fig,
        "pulse_symmetry.png",
        "Left uses two specified laws. Right uses 8,192 coefficient draws in pairs. The dashed line is the minimum paired risk when the sign is hidden.",
    )


def scan_cutoff():
    root = OUT / "scan_cutoff"
    s = [r for r in read(root / "summary.csv") if r["lam"] == "0.5"]
    curves = [r for r in read(root / "curve.csv") if r["lam"] == "0.5"]
    assert len(s) == 9 and sum(int(r["n"]) for r in s) == len(curves)
    fig = page(
        "A linear scan needs more passes as the word grows",
        "One short return followed by alternating commands. Repeated scans supply the previous pass’s estimate of the held coordinate.",
        h=6.6,
    )
    ax = fig.add_axes([0.08, 0.224, 0.393, 0.45])
    bx = fig.add_axes([0.592, 0.224, 0.376, 0.45])
    ax.set_title("Fraction of the true phase change recovered", loc="left", fontsize=13, pad=18)
    bx.set_title("Same curves, centered and rescaled", loc="left", fontsize=13, pad=18)
    for a in (ax, bx):
        a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
        a.set_ylim(-0.025, 1.05)
    for n, col in ((49, WARM), (193, "#6a6a98"), (769, "#60a5b4"), (3073, ACCENT)):
        values = [r for r in curves if int(r["n"]) == n]
        x, z, y, g = np.array(
            [[float(r[k]) for k in ("depth", "z", "fraction", "gaussian")] for r in values]
        ).T
        ax.plot(x / n, y, color=col, lw=2.5, label=f"{n:,}")
        bx.plot(z, y, color=col, lw=2)
    ax.axvline(1 / np.sqrt(5), color=INK, ls="--", lw=1.2)
    ax.set_xlim(0.16, 0.74)
    ax.set_xticks(
        [0.2, 0.3, 1 / np.sqrt(5), 0.6, 0.7], [".20", ".30", r"$1/\sqrt{5}$", ".60", ".70"]
    )
    ax.set_xlabel("Passes / commands", labelpad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=10, title="Commands", title_fontsize=10)
    bx.plot(z, g, "--", color=INK, lw=1.9, label="Normal CDF")
    bx.set_xlim(-3.1, 3.1)
    bx.set_xlabel(r"Passes relative to $n/\sqrt{5}$, in standard deviations", labelpad=10)
    bx.legend(frameon=False, loc="upper left", fontsize=10)
    finish(
        fig,
        "scan_cutoff.png",
        "Gain coefficient 0.5. At 3,073 commands the maximum CDF discrepancy is .00795. The input timing change shrinks exponentially with length.",
    )


def phase_variable():
    data = read(OUT / "phase_variable/summary.csv")
    assert len(data) == 132
    fig = page(
        "Correcting the phase helps when every duration changes",
        "Every step uses an independent rate triple. Curves report RMS error against full feedback over 256 examples at each point.",
        h=6.6,
    )
    ax = fig.add_axes([0.089, 0.228, 0.383, 0.45])
    bx = fig.add_axes([0.591, 0.228, 0.381, 0.45])
    for x, pattern, title in (
        (ax, "fixed", "8 random commands"),
        (bx, "alternating", "Alternating commands, decreasing variation"),
    ):
        x.set_title(title, loc="left", fontsize=12.8, pad=18)
        for rule, name, color in (
            ("scan2", "Two direction scans", WARM),
            ("quadratic", "Quadratic", MUTED),
            ("fixed", "Cubic, zero rates", "#8275a5"),
            ("cubic", "Cubic, supplied rates", ACCENT),
            ("gradient", "Cubic gradient", INK),
        ):
            r = [s for s in data if s["pattern"] == pattern and s["rule"] == rule]
            if not r:
                continue
            h = (
                np.array([int(a["n"]) for a in r])
                if x is bx
                else -np.log2([float(a["e"]) for a in r])
            )
            x.semilogy(
                h,
                [float(a["rmse"]) for a in r],
                "--" if rule == "gradient" else "-",
                lw=2,
                marker="o",
                ms=4,
                color=color,
                label=name,
            )
        x.grid(axis="y", color=RULE)
        x.set_axisbelow(True)
        x.set_ylabel("RMS error")
    ax.set_xticks(range(3, 10))
    ax.set_xlabel(r"Variation exponent $j$ with $e=2^{-j}$", labelpad=9)
    bx.set_xticks(range(13, 62, 6))
    bx.set_xlabel(r"Commands $n$ with $e=\varphi^{-n/3}$", labelpad=9)
    bx.set_ylim(0.00018, 1.6)
    bx.legend(loc="lower left", frameon=False, fontsize=9.4)
    ax.legend(handles=ax.get_lines()[-1:], loc="lower left", frameon=False, fontsize=9.4)
    finish(
        fig,
        "phase_variable.png",
        "The dashed line tracks error in derivatives with respect to the supplied rates. The two panels use different scales for the error.",
    )


def interference():
    fig = page(
        "Which pulses coincide determines what the model can learn",
        "Terminal RMSE on eight commands outside the training range. Both panels use the same three fitted coefficients within each run.",
        h=6.7,
    )
    ax = fig.add_axes([0.085, 0.232, 0.339, 0.464])
    bx = fig.add_axes([0.557, 0.232, 0.418, 0.464])
    ax.set_title("Paired training designs", loc="left", fontsize=13, pad=18)
    bx.set_title("Same calibration fit, different predictions", loc="left", fontsize=13, pad=18)
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=RULE)
        axis.set_ylabel("Terminal RMSE")
        axis.set_ylim(-0.01, 0.56)
        axis.set_yticks(np.arange(0, 0.56, 0.1))
    names = ["Mix", "Scan", "Soft"]
    for i, (k, c) in enumerate(
        zip(("replication", "scan", "soft"), (ACCENT, "#7761a5", WARM), strict=True)
    ):
        folder = OUT / ("interference_" + k)
        pts = [
            r
            for r in read(folder / "contrast_seeds.csv")
            if r["kind"] == "design" and r["model"] == "shared"
        ]
        assert len(pts) == 16
        p = np.array([[float(r[t]) for t in ("baseline", "candidate")] for r in pts])
        coords = i + np.array([-0.219, 0.219])
        ax.plot(coords, p.T, color=c, lw=0.9, alpha=0.32)
        ax.plot(coords, p.mean(0), color=c, lw=2.5, marker="o", ms=6)
        ctrl = {
            r["control_rule"]: r
            for r in read(folder / "contrasts.csv")
            if r["model"] == "shared" and r["kind"] == "continuation"
        }
        vs = [
            float(ctrl[t]["baseline"]) for t in ("scan2", "scan4", "signed", "cache2", "cache4")
        ] + [float(ctrl["signed"]["candidate"])]
        bx.bar(np.arange(6) + (i - 1) * 0.243, vs, width=0.215, color=c, label=names[i])
    ax.set_xticks(
        [i + d for i in range(3) for d in (-0.219, 0.219)], ["Blind", "Cross"] * 3, fontsize=10
    )
    for i, n in enumerate(names):
        ax.text(
            i,
            -0.092,
            n,
            weight="bold",
            color=INK,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    bx.set_xticks(
        np.arange(6), ["Scan\n2", "Scan\n4", "Signed", "Cache\n2", "Cache\n4", "Full"], fontsize=10
    )
    bx.legend(frameon=False, loc="upper right", fontsize=10)
    finish(
        fig,
        "interference.png",
        "Thin lines connect the 16 training draws per law. The right panel uses Cross. Cache still computes the nonlinear motion sequentially.",
    )


def routing():
    rows = read(OUT / "recall_scores/scores.csv")
    assert len(rows) == 2240
    laws = ["iso", "spin", "soft", "duff", "wave", "log", "turn"]
    fig = page(
        "The motion rule still matters after learning the right key",
        "Mean terminal error after a second pulse and a wait of 32–64 time units. Each point uses 16 fresh training draws and the same 128 test histories.",
        h=6.7,
    )
    for i, (title, series) in enumerate(
        (
            (
                "Three updates with the same basis",
                (
                    ("projected_basis_input", "change", "Input only", MUTED),
                    ("projected_basis_scan", "change", "Two passes", WARM),
                    ("projected_basis", "change", "Feedback", ACCENT),
                ),
            ),
            (
                "Changing only the read on a fitted cell",
                (
                    ("soft_basis", "change", "Soft", MUTED),
                    ("soft_basis", "hard_change", "Soft → hard", WARM),
                    ("sharp_basis", "change", "Sharp", ACCENT),
                    ("sharp_basis", "hard_change", "Sharp → hard", "#795396"),
                ),
            ),
        )
    ):
        ax = fig.add_axes([0.079 + 0.499 * i, 0.256, 0.394, 0.401])
        ax.set_title(title, loc="left", fontsize=13, pad=45)
        for j, (m, k, label, c) in enumerate(series):
            groups = [
                [float(r[k]) for r in rows if r["task"] == "recall_" + law and r["model"] == m]
                for law in laws
            ]
            assert np.shape(groups) == (7, 16)
            means = np.mean(groups, axis=1)
            d = np.arange(7) + 0.163 * (j - 0.5 * (len(series) - 1))
            ax.errorbar(
                d,
                means,
                yerr=np.std(groups, axis=1, ddof=1) / 4,
                fmt="o",
                ms=5.6,
                capsize=2,
                color=c,
                label=label,
            )
        ax.set_axisbelow(True)
        ax.set_ylim(-0.025, 0.91)
        ax.set_yticks(np.arange(0, 0.9, 0.2))
        ax.set_ylabel("Terminal RMSE")
        ax.set_xticks(
            np.arange(7), ["Iso", "Spin", "Soft", "Duff", "Wave", "Log", "Turn"], fontsize=9.8
        )
        ax.grid(axis="y", color=RULE)
        ax.axvspan(4.5, 6.5, facecolor="#e7f3ef", zorder=-1)
        ax.set_xlim(-0.48, 6.48)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.03, 1.01),
            ncol=len(series),
            fontsize=9.3,
            frameon=False,
            handlelength=0.85,
            columnspacing=1.15,
        )
    finish(
        fig,
        "routing.png",
        "Shading marks the two new motion laws. Bars give one standard error across training draws. All soft and sharp basis fits selected the correct keys.",
    )


def phase_fitted():
    data = [
        r
        for r in read(OUT / "phase_fitted/scores.csv")
        if r["law"] == "mix"
        and r["design"] == "cross"
        and r["fit"] == "shared"
        and r["scale"].startswith("0.")
    ]
    assert len(data) == 16 * 7 * 7 * 4
    fig = page(
        "Two corrected scans have a limited range",
        "Forecast error using three coefficients fitted on short, noisy observations. The Mix system uses all three terms. Curves average 16 training draws.",
        h=6.6,
    )
    for i, (title, scale, length) in enumerate(
        (
            ("Changing the durations at length 16", None, 16),
            ("Changing the length at fixed variation", 0.04, None),
        )
    ):
        ax = fig.add_axes([0.085 + 0.494 * i, 0.235, 0.385, 0.454])
        ax.set_title(title, loc="left", fontsize=12.8, pad=16)
        rows = [
            r
            for r in data
            if (not length or int(r["n"]) == length) and (not scale or float(r["scale"]) == scale)
        ]
        key = "n" if scale else "scale"
        xs = sorted({float(r[key]) for r in rows})
        for rule, label, c in (
            ("scan2", "Two direction passes", WARM),
            ("cache2", "Two power passes", "#8c69ac"),
            ("cubic", "Cubic phase", ACCENT),
            ("full", "Full feedback", INK),
            ("zero", "Predict zero", MUTED),
        ):
            k = "full" if rule == "zero" else rule
            ys = [
                [
                    float(r["zero" if rule == "zero" else "terminal"])
                    for r in rows
                    if r["rule"] == k and float(r[key]) == v
                ]
                for v in xs
            ]
            assert np.shape(ys) == (len(xs), 16)
            ax.semilogy(
                range(len(xs)),
                np.mean(ys, axis=1),
                "--" if rule == "zero" else "-o",
                ms=4.5,
                lw=2,
                label=label,
                color=c,
            )
        ax.set_xticks(range(len(xs)), [f"{x:g}".lstrip("0") for x in xs])
        ax.set_ylabel("Terminal RMSE")
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.set_xlabel(
            "Commands at e = .04" if scale else "Upper bound e on return cosine", labelpad=9
        )
        ax.set_ylim(1.5e-6 if not scale else 0.00005, 1.65)
        if not scale:
            ax.legend(frameon=False, fontsize=9.4, loc="lower right")
    finish(
        fig,
        "phase_fitted.png",
        "The timing change on every step has cosine uniform from e/2 to e. Two power passes cache only the multiplier and still use sequential motion.",
    )


def repair_boundary():
    rows = read(OUT / "repair_boundary/summary.csv")
    assert len(rows) == 36
    fig = page(
        "One more round moves the forecast past a sharp boundary",
        "Each point has its own pair of shortened returns chosen for failure at round r. The system and its coefficients stay fixed.",
        h=6.7,
    )
    ax = fig.add_axes([0.081, 0.23, 0.375, 0.45])
    bx = fig.add_axes([0.586, 0.23, 0.38, 0.45])
    ax.set_title("578 commands, maximum possible error 2", loc="left", fontsize=12.3, pad=16)
    bx.set_title("Largest phase discrepancy from the formula", loc="left", fontsize=12.3, pad=16)
    selected = [r for r in rows if r["m"] == "576"][:8]
    x = np.arange(1, 9)
    for name, label, c, marker in (
        ("error", "Repaired at r", WARM, "o"),
        ("next", "Repaired at r + 1", ACCENT, "s"),
        ("ordinary", "Ordinary at 2r passes", MUTED, "D"),
    ):
        y = [float(r[name]) for r in selected]
        ax.plot(
            x,
            y,
            linestyle="-" if name != "ordinary" else "none",
            color=c,
            lw=2,
            marker=marker,
            ms=6,
            label=label,
        )
    ax.set_xticks(x)
    ax.set_ylim(-0.14, 2.15)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Target round r", labelpad=8)
    ax.set_ylabel("Absolute error in the final prediction")
    ax.legend(
        frameon=True,
        edgecolor="none",
        framealpha=0.94,
        fontsize=9,
        loc="center right",
        bbox_to_anchor=(1, 0.405),
    )
    lengths = [146, 242, 386, 578]
    y = [
        max(abs(float(r["predicted"]) - float(r["phase"])) for r in rows if int(r["n"]) == n)
        for n in lengths
    ]
    bx.semilogy(lengths, y, "-o", color=INK, lw=2, ms=6)
    bx.set_xticks(lengths)
    bx.set_xlabel("Commands", labelpad=8)
    bx.set_ylabel("Absolute difference in radians")
    for a in (ax, bx):
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
    finish(
        fig,
        "repair_boundary.png",
        "Arbitrary-precision stress test with tuned starting angle. Each round takes one unitary scan and one affine scan. Both methods use a common initialization.",
    )


def repair_fitted():
    rows = [
        r
        for r in read(OUT / "repair_fitted/scores.csv")
        if r["law"] == "mix" and r["design"] == "cross"
    ]
    retry = [
        r
        for r in read(OUT / "retry_newton/scores.csv")
        if r["law"] == "mix" and r["design"] == "cross" and r["rule"] == "finite"
    ]
    fig = page(
        "The best update changes with the forecast",
        "Mean terminal RMSE on Mix across 16 fitted controllers trained on Cross. All solvers use the same inputs and coefficients.",
        h=6.9,
    )
    modes = (
        ("direction", "Direction", MUTED, "o"),
        ("repair", "Phase repair", ACCENT, "s"),
        ("normalized", "Normalized Newton", INK, "^"),
        ("warm", "Repair then normalized", "#8460a7", "D"),
        ("newton", "Newton with cutoff", WARM, "v"),
        ("retry", "Newton while finite", "#c79a27", "P"),
    )
    for col, (scale, n, name) in enumerate(
        (
            ("0.04", 16, "16 steps, small changes"),
            ("0.04", 32, "32 steps, small changes"),
            ("large", 16, "16 steps, large changes"),
        )
    ):
        ax = fig.add_axes([0.078 + 0.314 * col, 0.278, 0.252, 0.414])
        ax.set_title(name, loc="left", fontsize=12.2, pad=14)
        for mode, label, color, marker in modes:
            g = [
                r
                for r in (retry if mode == "retry" else rows)
                if r["scale"] == scale and int(r["n"]) == n and r.get("mode", "retry") == mode
            ]
            x = [4, 6, 8] if mode == "warm" else [2, 4, 6, 8]
            y = [[float(r["terminal"]) for r in g if int(r["scans"]) == v] for v in x]
            assert np.shape(y) == (len(x), 16)
            ax.plot(
                x,
                np.mean(y, 1),
                ls="--" if mode == "retry" else "-",
                lw=2,
                color=color,
                marker=marker,
                ms=5,
                label=label,
            )
        ax.set_xticks(x)
        ax.set_xlabel("Scans after initialization", labelpad=8)
        if not col:
            ax.set_yscale("log")
            ax.set_ylabel("Terminal RMSE, log scale")
            fig.legend(
                *ax.get_legend_handles_labels(),
                frameon=False,
                loc="center",
                bbox_to_anchor=(0.505, 0.132),
                ncol=6,
                fontsize=9.4,
                columnspacing=1.35,
            )
        else:
            ax.set_ylim(bottom=0.43 if col == 1 else 0.21)
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
    finish(
        fig,
        "repair_fitted.png",
        "Small changes have return cosine .02 to .04. Large changes use the original large16 split. The two Newton controls give failed paths a zero forecast.",
    )


def cartesian():
    rows = read(OUT / "cartesian/reduced.csv")
    raw = read(OUT / "cartesian/full.csv")
    assert len(rows) == 720 and len(raw) == 336
    fig = page(
        "Normalizing a Newton step changes its error",
        "Left, both updates start on a known pair of circles. Right, all six coordinates are carried through a difficult three-command loop and 192 more steps.",
        h=6.6,
    )
    ax = fig.add_axes([0.081, 0.235, 0.373, 0.456])
    bx = fig.add_axes([0.585, 0.235, 0.38, 0.456])
    ax.set_title("Order in the initial phase shift", loc="left", fontsize=12.5, pad=17)
    bx.set_title("A large intermediate error can disappear", loc="left", fontsize=12.5, pad=17)
    x = np.arange(1, 11)
    for q, label, c in ((2, "Cartesian", INK), (3, "Project each circle", ACCENT)):

        def errors(j):
            return np.array(
                [
                    float(r["log_error"])
                    for r in rows
                    if r["m"] == "768" and int(r["q"]) == q and int(r["j"]) == j
                ]
            )

        power = (errors(12) - errors(16)) / (4 * np.log10(2))
        np.testing.assert_allclose(power, q**x, rtol=3e-9, atol=0)
        ax.semilogy(x, power, "-o", color=c, lw=2, ms=5, label=label)
        ax.text(10.22, power[-1], f"{q**10:,}", fontsize=10, color=c, va="center", weight="bold")
    ax.set_xlim(0.6, 11.85)
    ax.set_xticks(x)
    ax.set_xlabel("Newton round", labelpad=8)
    ax.set_ylabel("Measured exponent")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    for kind, label, c in (
        ("newton", "Newton", WARM),
        ("normalized", "Normalize total energy", ACCENT),
        ("ordinary", "Direction", MUTED),
    ):
        g = [r for r in raw if r["m"] == "192" and r["t"] == "8.0" and r["method"] == kind]
        assert len(g) == 6
        bx.semilogy(
            np.arange(1, 7), [float(r["gap"]) for r in g], "-o", color=c, lw=2, ms=5, label=label
        )
    bx.set_yticks(10.0 ** np.arange(-36, 13, 8))
    bx.set_ylim(1e-40, 1e13)
    bx.set_ylabel("Complex product error")
    bx.set_xlabel("Scans after initialization", labelpad=8)
    bx.legend(loc="lower left", frameon=False, fontsize=10)
    for a in (ax, bx):
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
    finish(
        fig,
        "cartesian.png",
        "The reduced test estimates slopes between two small perturbations at 768 steps. The full test uses a different Jacobian, a single sphere and t = 8.",
    )


def phase_tradeoff():
    measured = [
        r for r in read(OUT / "phase_tradeoff/scores.csv") if r["seed"] == "all" and r["n"] == "36"
    ]
    bank = read(OUT / "phase_constants/oracle.csv")
    fig = page(
        "More data helps until the approximation dominates",
        "Gaussian calibration on four fixed probes per length, each at six pulse sizes. The pulse sizes shrink as the test grows longer.",
        h=6.8,
    )
    ax = fig.add_axes([0.083, 0.228, 0.395, 0.46])
    bx = fig.add_axes([0.601, 0.228, 0.355, 0.46])
    ax.set_title("Noisy training, 36 commands", loc="left", pad=17, fontsize=12.8)
    bx.set_title("Error with the true coefficients", loc="left", pad=17, fontsize=12.8)
    colors = (INK, WARM, "#8760a5", ACCENT, "#2078ab")
    for r, label in enumerate(
        ("Sequential", "1 round", "2 rounds", "3 rounds", "4 rounds", "Blind, sequential")
    ):
        g = [
            row
            for row in measured
            if row["design"] == ("blind" if r == 5 else "cross") and int(row["rounds"]) == r % 5
        ]
        assert len(g) == 15
        c = colors[r] if r < 5 else MUTED
        ax.semilogy(
            [int(row["j"]) for row in g],
            [float(row["rmse"]) for row in g],
            "-o" if r in (1, 2, 3, 4) else ("--" if r == 5 else "-"),
            color=c,
            lw=2,
            label=label,
            ms=3.5,
            zorder=5 - r,
        )
        if r in (1, 2, 3, 4):
            t = [row for row in bank if int(row["rounds"]) == r and int(row["n"]) <= 78]
            x = [int(row["n"]) for row in t]
            y = [float(row["ratio"]) for row in t]
            bx.plot(x, y, "-o", ms=5, color=c, lw=2, label=label)
    ax.set_xticks([4, 12, 20, 28, 36, 44, 52, 60])
    ax.set_ylim(6e-11, 0.31)
    ax.set_yticks(10.0 ** np.arange(-10, 0, 2))
    ax.set_ylabel("Terminal RMSE")
    ax.set_xlabel("Log₂ of the equivalent number of labels", labelpad=8)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    bx.set_xlabel("Commands", labelpad=8)
    bx.set_ylabel("Measured RMSE / predicted limit")
    bx.set_xticks(x)
    bx.set_ylim(0.65, 6.05)
    bx.set_yticks([1, 2, 3, 4, 5, 6])
    bx.legend(loc="upper right", frameon=False, fontsize=10)
    for a in (ax, bx):
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
    finish(
        fig,
        "phase_tradeoff.png",
        "Left, 256 draws of the group means. All curves use Cross unless marked Blind. Right, ratios approach one for all four depths. No curve parameters were fitted.",
    )


def calibration_design():
    root = OUT / "calibration_design"
    a = read(root / "quadratic.csv")
    b = read(root / "search.csv")
    assert len(a) == 15 and len(b) == 135
    fig = page(
        "A noisy calibration changes which settings teach the most",
        "Information about the leading coefficient near a constant clock. The allowed range of settings stays fixed.",
        h=6.8,
    )
    ax = fig.add_axes([0.084, 0.225, 0.388, 0.457])
    bx = fig.add_axes([0.591, 0.225, 0.372, 0.457])
    ax.set_title("Optimal symmetric quadratic design", loc="left", fontsize=12.6, pad=17)
    bx.set_title("Search without imposing symmetry", loc="left", fontsize=12.6, pad=17)
    ax.axhline(50, color=MUTED, lw=1.2, ls="--")
    ax.plot(
        [float(r["s"]) for r in a],
        [100 * float(r["p"]) for r in a],
        color=ACCENT,
        lw=2.3,
        marker="o",
        ms=4.2,
    )
    ax.set_ylabel("Share at the two endpoints (%)")
    ax.set_ylim(45, 51.2)
    ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8, 16])
    ax.text(1.36, 50.38, "Noiseless optimum", fontsize=9.4, color=MUTED)
    for degree, c in zip((4, 3, 2), (WARM, "#8760a5", ACCENT), strict=True):
        g = [r for r in b if int(r["r"]) == degree and r["success"] == "True"]
        x = sorted({float(r["s"]) for r in g})
        y = [max(float(r["ratio"]) for r in g if float(r["s"]) == s) for s in x]
        bx.plot(x, 100 * (np.array(y) - 1), "-o", label=f"Degree {degree}", lw=2.3, ms=5, color=c)
    bx.set_ylabel("Information gain over noiseless design (%)")
    bx.set_ylim(-1, 17.5)
    bx.set_xticks([0.125, 0.25, 0.5, 1, 1.5])
    bx.legend(loc="upper right", frameon=False, fontsize=10)
    for axis in (ax, bx):
        ticks = axis.get_xticks()
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, [f"{x:g}" for x in ticks])
        axis.set_xlabel("Sensor SD / half-width of settings", labelpad=8)
        axis.grid(axis="y", color=RULE)
        axis.set_axisbelow(True)
    finish(
        fig,
        "calibration_design.png",
        "Left, the remaining mass is at zero. Right, best of nine local searches per point. One line search stopped early. Gains measure local information.",
    )


def bridges():
    folder = OUT / "bridges"
    data = read(folder / "comparisons.csv")
    intervals = read(folder / "intervals.csv")
    assert len(data) == 640 and len(intervals) == 16
    fig = page(
        "Two weighted sums preserve more of a switching signal",
        "2,048 noisy observations per record. Error is measured against the posterior from all observations. Lower is better on the left.",
        h=6.8,
    )
    ax = fig.add_axes([0.092, 0.225, 0.38, 0.454])
    bx = fig.add_axes([0.592, 0.225, 0.372, 0.454])
    ax.set_title("Same measurement count, κ = 4 and q = 4", loc="left", pad=16, fontsize=12.5)
    bx.set_title("How fast does the error fall?", loc="left", pad=16, fontsize=12.5)
    labels = {
        "end": ("One sum per block", MUTED),
        "omit": ("Two sums, uncorrected", WARM),
        "bridge": ("Two sums, corrected", ACCENT),
    }
    for i, (key, (name, c)) in enumerate(labels.items()):
        v = [
            r
            for r in data
            if r["rule"] == key
            and int(r["n"]) == 2048
            and int(r["k"]) == 4
            and 4 <= int(r["blocks"]) * (1 if key == "end" else 2) <= 512
        ]
        x = [int(r["blocks"]) * (1 if key == "end" else 2) for r in v]
        ax.plot(x, [float(r["excess"]) for r in v], "-o", lw=2, ms=4.5, color=c, label=name)
        v = [r for r in intervals if r["rule"] == key]
        y = np.array([float(r["mean"]) for r in v])
        err = np.array([[float(r[k]) for r in v] for k in ("low", "high")])
        bx.errorbar(
            np.arange(4) + 0.17 * (i - 1),
            y,
            yerr=np.abs(err - y),
            fmt="o",
            ms=6,
            color=c,
            lw=1.7,
            capsize=2.8,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_yscale("log")
    ax.set_ylim(1.0e-8, 0.8)
    ax.set_xlabel("Linear measurements per record", labelpad=8)
    ax.set_ylabel("Excess mean squared error")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    bx.set_xlim(-0.44, 3.44)
    bx.set_xticks(np.arange(4), [f"({r['k']}, {r['q']})" for r in v])
    bx.set_ylim(1.82, 3.16)
    bx.set_yticks([2, 2.25, 2.5, 2.75, 3])
    bx.set_xlabel("Switching and signal parameters (κ, q)", labelpad=8)
    bx.set_ylabel("Exponent from 32 to 128 blocks")
    for z in (2, 3):
        bx.axhline(z, ls="--", color=INK, lw=0.9, zorder=0)
    for a in ax, bx:
        a.grid(axis="y", color=RULE)
        a.set_axisbelow(True)
    finish(
        fig,
        "bridges.png",
        "Each point uses 16 independent banks of 256 records. Bars give marginal 95% intervals for mean exponents. Dashed lines mark the limiting powers.",
    )


def conditional():
    data = read(OUT / "conditional_scores/scores.csv")
    assert len(data) == 2304 and all(t["id_ok"] == "True" for t in data)
    systems = ["level", "slope", "tilt", "blind", "open", "notch"]

    def sample(task, model, field):
        v = {
            int(t["seed"]): float(t[field])
            for t in data
            if t["task"] == "conditional_" + task and t["model"] == model
        }
        assert len(v) == 16
        return np.array([v[k] for k in sorted(v)])

    fig = page(
        "Training has to reveal how the setting changes the dynamics",
        "Terminal RMSE after two displacements and a long wait. Lower is better. Blind and Open share every evaluation history.",
        h=6.9,
    )
    ax = fig.add_axes([0.079, 0.237, 0.363, 0.446])
    ax.set_title("Two vs. three training settings", loc="left", pad=15, fontsize=12.5)
    for model, label, color, shift in (
        ("quadratic", "Quadratic", ACCENT, -0.064),
        ("hybrid", "Rotation Transformer", WARM, 0.064),
    ):
        pairs = np.stack([sample(s, model, "joint") for s in ("blind", "open")])
        x = np.arange(2) + shift
        ax.plot(x, pairs, color=color, alpha=0.33, lw=0.9)
        ax.plot(x, pairs.mean(1), color=color, lw=2.9, marker="o", label=label)
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Terminal RMSE")
    ax.set_xticks([0, 1], ["Blind", "Open"])
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    bx = fig.add_axes([0.58, 0.237, 0.388, 0.446])
    bx.set_title("Remove the fitted quadratic term", loc="left", pad=15, fontsize=12.5)
    y = np.arange(len(systems))
    for name, field, color in (
        ("As fitted", "energy_joint", ACCENT),
        ("Term removed", "projected_joint", WARM),
    ):
        values = np.stack([sample(s, "quadratic", field) for s in systems])
        avg = values.mean(1)
        if field == "energy_joint":
            start = avg
        else:
            bx.hlines(y, start, avg, lw=2, color=RULE, zorder=0)
        bx.errorbar(
            avg,
            y,
            xerr=2.13145 * values.std(1, ddof=1) / 4,
            fmt="o",
            ms=6.2,
            color=color,
            label=name,
            capsize=3,
            lw=1.6,
        )
    bx.set_xlim(0, 1.08)
    bx.set_ylim(5.6, -0.6)
    bx.set_yticks(y, [s.capitalize() for s in systems])
    bx.set_xlabel("Terminal RMSE")
    bx.legend(frameon=False, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.203))
    for a, axis in ((ax, "y"), (bx, "x")):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis=axis, color=RULE, alpha=0.5)
        a.set_axisbelow(True)
    finish(
        fig,
        "conditional.png",
        "Thin lines connect paired seeds. Right panel uses fixed weights with c² set to 0.16. Bars show marginal 95% intervals across 16 seeds.",
    )


def irregular_filter():
    rows = read(OUT / "irregular_filter/scores.csv")
    assert len(rows) == 5760
    fig = page(
        "Older observations matter less when recent signals are strong",
        "4,096 readings and a budget of 64 linear measurements. Each point uses 1,024 histories. Error is measured against the full filter.",
        h=6.8,
    )
    a = fig.add_axes([0.093, 0.222, 0.371, 0.46])
    b = fig.add_axes([0.593, 0.222, 0.371, 0.46])
    signal = [1, 8, 64, 512]
    x = np.arange(4)
    a.set_title("Even schedule, lower is better", loc="left", fontsize=12.5, pad=16)
    b.set_title("Value of favoring recent evidence", loc="left", fontsize=12.5, pad=16)

    def values(design, method):
        v = [r for r in rows if r["design"] == design and r["d"] == "64" and r["rule"] == method]
        assert len(v) == 64
        return np.array(
            [np.mean([float(r["excess"]) for r in v if int(r["q"]) == q]) for q in signal]
        )

    for k, name, c in (
        ("end", "Ordinary block sums", MUTED),
        ("equal", "Equal blocks, two sums", WARM),
        ("recent", "More detail near the end", ACCENT),
    ):
        a.plot(x, values("even", k), "-o", lw=2, ms=5, color=c, label=name)
    a.set_ylim(1.8e-7, 0.23)
    a.set_ylabel("Excess mean squared error")
    a.legend(loc="upper left", frameon=False, fontsize=9)
    b.axhline(1, color=INK, ls="--", lw=1.1)
    for design, name, c, m in (
        ("even", "Even", ACCENT, "o"),
        ("irregular", "Irregular", WARM, "s"),
        ("weak_tail", "Weak at the end", MUTED, "^"),
    ):
        r = values(design, "equal") / values(design, "recent")
        b.plot(x, r, lw=2, marker=m, ms=6, color=c, label=name)
    b.set_ylabel("Equal-block error / recent allocation error")
    b.set_ylim(0.23, 300)
    b.legend(loc="upper left", frameon=False, fontsize=9)
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_xticks(x, [str(i) for i in signal])
        ax.set_xlabel("Total squared signal", labelpad=8)
        ax.grid(axis="y", color=RULE, alpha=0.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
    b.set_yticks(
        [0.5, 1, 2, 5, 10, 20, 50, 100, 200],
        ["0.5×", "1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"],
    )
    finish(
        fig,
        "irregular_filter.png",
        "Above 1× on the right, spending more of the budget near the end helped. The ratio compares excess MSE alone. Noise still limits sign accuracy.",
    )


def bridge_constant():
    rows = read(OUT / "bridge_constant/scores.csv")
    bands = read(OUT / "bridge_constant/intervals.csv")
    assert len(rows) == 704 and len(bands) == 104
    fig = page(
        "Reusing two measurements removes most of the compression error",
        "16,384 readings per record, 16 seeds. The reference is the exact posterior mean using every reading.",
        6.1,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.081, right=0.965, top=0.66, bottom=0.21, wspace=0.28)
    counts = [32, 64, 128, 256, 512, 1024]
    x = np.arange(len(counts))
    a.set_title("Error by block count   ·   κ = 2, q = 8", loc="left", pad=13)
    b.set_title("Error removed with the same two sums   ·   1,024 blocks", loc="left", pad=13)
    group = [r for r in rows if r["grid"] == "long" and r["k"] == "2"]
    for key, name, color, marker in [
        ("original", "Original decoder", MUTED, "o"),
        ("adjusted", "Quadratic decoder", WARM, "s"),
        ("extra", "One extra nonlinear statistic", ACCENT, "^"),
    ]:
        avg = [np.mean([float(r[key]) for r in group if int(r["m"]) == m]) for m in counts]
        a.plot(x, avg, label=name, color=color, lw=2, ms=6, marker=marker)
    a.set_yscale("log")
    a.set_ylabel("Excess mean squared error")
    a.set_xticks(x, counts)
    a.set_xlabel("Blocks", labelpad=5)
    a.set_ylim(4e-13, 2e-4)
    a.legend(loc="lower left", frameon=False, fontsize=9)
    a.grid(axis="y", color=RULE, alpha=0.65)
    selected = [r for r in bands if r["grid"] == "long" and r["measure"] == "reduction"]
    assert len(selected) == 4
    b.axvline(65, color=INK, lw=1.4, ls="--")
    b.text(65.35, 3.45, "65% limit", color=INK, fontsize=10)
    for i, r in enumerate(selected):
        m, lo, hi = [100 * float(r[k]) for k in ["mean", "low", "high"]]
        b.errorbar(
            m, 3 - i, xerr=[[m - lo], [hi - m]], fmt="o", color=ACCENT, capsize=4, ms=8, lw=2
        )
        b.text(71.25, 3 - i, f"{m:.1f}%", va="center", ha="left", weight="bold")
    b.set_yticks(range(4), [f"κ = {r['k']}, q = {r['q']}" for r in selected[::-1]])
    b.set_xlim(58, 74)
    b.set_ylim(-0.52, 3.85)
    b.set_xticks([58, 60, 62, 64, 66, 68, 70])
    b.set_xlabel("Reduction in excess MSE (%)", labelpad=5)
    b.grid(axis="x", color=RULE, alpha=0.65)
    for ax in (a, b):
        ax.set_axisbelow(True)
    finish(
        fig,
        "bridge_constant.png",
        "Intervals show marginal 95% uncertainty over paired seed ratios. With 16 readings per block the finite prediction is 65.55%. Sign noise dominates total loss.",
    )


def polygon():
    rows = [r for r in read(OUT / "polygon/scores.csv") if r["k"] == "1"]
    assert len(rows) == 39 * 8
    fig = page(
        "The shape of an affine state changes what it can remember",
        "Exact population calculation for a switching sign with κ = q = 1. The output scale uses the population moments.",
        6,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.08, right=0.956, top=0.66, bottom=0.205, wspace=0.26)
    a.set_title("A fixed polygon loses the weak signal", loc="left", pad=13)
    b.set_title("A higher-degree readout needs fewer vertices", loc="left", pad=13)
    for i, (name, color, marker) in enumerate(
        [("8", MUTED, "o"), ("32", WARM, "^"), ("128", ACCENT, "s"), ("", INK, None)]
    ):
        block = [
            r
            for r in rows
            if r["vertices"] == name and r["rule"] in ("disk", "chord") and int(r["n"]) <= 2**24
        ]
        assert len(block) == 11
        a.plot(
            np.arange(4, 25, 2),
            [float(r["benefit"]) for r in block],
            lw=2,
            ms=5,
            marker=marker,
            color=color,
            ls="-" if marker else "--",
            label=name + " vertices" if name else "Disk",
        )
        design = [r for r in rows if r["degree"] == str(i + 1)]
        b.plot(
            np.arange(4, 81, 2),
            [int(r["vertices"]) for r in design],
            lw=2,
            color=color,
            label="Degree " + str(i + 1),
        )
    a.set_ylabel("Reduction in sign MSE from a zero forecast")
    a.set_ylim(-0.01, 0.202)
    a.set_xticks(range(4, 25, 4), [rf"$2^{{{j}}}$" for j in range(4, 25, 4)])
    b.set_yscale("log")
    b.set_ylabel("Total vertices in the construction")
    b.set_xticks([4, 20, 40, 60, 80], [rf"$2^{{{j}}}$" for j in (4, 20, 40, 60, 80)])
    for ax in a, b:
        ax.set_xlabel("Readings", labelpad=3)
        ax.grid(axis="y", color=RULE, alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc="center right" if ax is a else "upper left")
    finish(
        fig,
        "polygon.png",
        "The right panel combines rotations in separate planes. Very long sequences are evaluated with matrix powers and integer residues, using high precision.",
    )


def power():
    data = [
        r
        for r in read(OUT / "power/scores.csv")
        if r["n"] == "16384" and r["p"] == "0.5" and r["kind"] == "fit"
    ]
    assert len(data) == 32 * 2 * 8 * 7
    fig = page(
        "Training coverage and test measurements impose different limits",
        "16,384 test readings. The observation scale is learned at two durations using exact Gaussian sample means.",
        6.0,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.078, right=0.966, top=0.66, bottom=0.205, wspace=0.19)
    x = np.arange(8, 37, 4)
    a.set_title("Full test record, different training durations", loc="left", pad=13)
    b.set_title("Wider training range, different measurement budgets", loc="left", pad=13)

    def draw(ax, span, d, rule, label, color, mark, style="-"):
        selected = [
            r for r in data if r["span"] == str(span) and int(r["d"]) == d and r["rule"] == rule
        ]
        assert len(selected) == 32 * 8
        means = [
            np.mean([float(r["excess"]) for r in selected if int(r["exponent"]) == j]) for j in x
        ]
        ax.plot(x, means, label=label, lw=2, marker=mark, ms=5.5, color=color, ls=style)

    draw(a, 0.035, 16384, "full", "Narrow, D = .035", WARM, "s")
    draw(a, 0.35, 16384, "full", "Wide, D = .35", ACCENT, "o")
    draw(b, 0.35, 8, "equal", "8 sums", MUTED, "D")
    draw(b, 0.35, 32, "equal", "32 sums", WARM, "s")
    draw(b, 0.35, 128, "equal", "128 sums", INK, "^")
    draw(b, 0.35, 16384, "full", "Full test record", ACCENT, "o", "--")
    for ax in (a, b):
        ax.set_xticks(x, [rf"$2^{{{j}}}$" for j in x])
        ax.set_yscale("log")
        ax.set_ylim(8e-10, 1.8)
        ax.set_yticks(10.0 ** np.arange(0, -9, -2))
        ax.set_xlabel("Nominal calibration sample size", labelpad=4)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
        ax.grid(axis="y", color=RULE, alpha=0.8)
        ax.set_axisbelow(True)
    a.set_ylabel("Excess MSE to the true posterior")
    finish(
        fig,
        "power.png",
        "D is the half-width on the log duration scale. The compressed filters use equal blocks and two sums per block. Each point uses 256 calibrations.",
    )


def adaptive():
    raw = read(OUT / "adaptive/scores.csv")
    ci = read(OUT / "adaptive/intervals.csv")
    assert len(raw) == 256 and len(ci) == 224
    fig = page(
        "A better measurement can still give a worse forecast",
        "Signed pairing wins on the quadratic approximation. On the true posterior, the number of preliminary blocks matters.",
        6.6,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.693, bottom=0.26, wspace=0.27)
    cases = ((1, 1), (2, 8), (4, 4), (8, 2))
    choices = ((64, 512), (64, 1024), (256, 1024), (256, 2048))
    panels = (
        (
            a,
            "magnitude_quad",
            "signed_quad",
            "quad_minus_magnitude",
            "Error relative to the quadratic answer",
            "Magnitude selection / signed selection",
        ),
        (
            b,
            "bridge",
            "signed",
            "signed_minus_bridge",
            "Error relative to the full posterior",
            "Fixed two-sum decoder / signed selection",
        ),
    )
    for ax, num, den, measure, ttl, explain in panels:
        ax.set_title(ttl, loc="left", pad=29)
        ax.text(0, 1.035, explain, transform=ax.transAxes, color=MUTED, fontsize=10)
        for i, (k, q) in enumerate(cases):
            for j, (m, d) in enumerate(choices):

                def pick(r):
                    return (int(r["k"]), int(r["q"]), int(r["m"]), int(r["d"])) == (k, q, m, d)

                block = [r for r in raw if pick(r)]
                interval = [r for r in ci if pick(r) and r["measure"] == measure]
                assert len(block) == 16 and len(interval) == 1
                ratio = sum(float(r[num]) for r in block) / sum(float(r[den]) for r in block)
                lo, hi = [float(interval[0][f]) for f in ("low", "high")]
                color, fg = (
                    (ACCENT, "white") if hi < 0 else ((WARM, "white") if lo > 0 else (RULE, INK))
                )
                ax.add_patch(plt.Rectangle((j - 0.495, i - 0.487), 0.99, 0.974, color=color, lw=0))
                ax.text(
                    j,
                    i,
                    f"{ratio:.3g}×",
                    va="center",
                    ha="center",
                    color=fg,
                    weight="bold",
                    fontsize=12,
                )
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(3.5, -0.5)
        ax.set_xticks(range(4), [f"{m} blocks\n{d:,} sums" for m, d in choices], fontsize=10)
        ax.set_yticks(range(4), [f"κ = {k}, q = {q}" for k, q in cases], fontsize=10)
        ax.spines["bottom"].set_visible(False)
    for x, c, label in (
        (0.105, ACCENT, "Lower error with pairing"),
        (0.32, WARM, "Higher error with pairing"),
        (0.544, RULE, "Paired interval includes zero"),
    ):
        fig.text(x, 0.126, "■", color=c, fontsize=14)
        fig.text(x + 0.019, 0.127, label, color=MUTED, fontsize=10)
    finish(
        fig,
        "adaptive.png",
        "Ratios compare pooled mean squared errors. Colors use marginal 95% intervals on paired differences over 16 seeds, with 16,384 readings per history.",
    )


def filter_cost():
    raw = read(OUT / "filter_cost/scores.csv")
    assert len(raw) == 2424
    fig = page(
        "Parallel filtering pays off on long records",
        "Four ML2 RTX PRO 6000s, batch of 32. Terminal predictions only. Independent seeds on each card and six signal laws.",
        6.0,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.08, right=0.963, top=0.66, bottom=0.215, wspace=0.27)
    lengths = [16, 256, 4096, 65536]
    a.set_title("Forward pass and gradients   ·   binary32", loc="left", pad=13)
    b.set_title("Normalized tree   ·   largest prediction error", loc="left", pad=13)

    def values(method, bits, n, key):
        t = [r for r in raw if int(r["n"]) == n and r["bits"] == bits and r["mode"] == method]
        assert len(t) == 24
        return np.array([float(r[key]) for r in t])

    for method, label, c, s, offset in (
        ("serial", "Sequential feedback", WARM, 3, -0.025),
        ("tree", "Normalized tree", ACCENT, 4, 0.025),
    ):
        x = np.arange(s) + offset
        ms = np.array([values(method, "f32", n, "backward_ms") for n in lengths[:s]])
        a.plot(x, np.median(ms, 1), "-o", ms=6, lw=2.25, color=c, label=label)
        a.fill_between(x, np.min(ms, 1), np.max(ms, 1), color=c, alpha=0.14)
    a.set_ylim(0.6, 560)
    a.set_ylabel("Milliseconds, median and range")
    for key, label, c, m in (
        ("bf16", "bfloat16", WARM, "s"),
        ("f32", "binary32", ACCENT, "o"),
        ("f64", "binary64", INK, "^"),
    ):
        y = [np.max(values("tree", key, n, "error_maximum")) for n in lengths]
        b.plot(np.arange(4), y, marker=m, ms=6, lw=2.25, color=c, label=label)
    b.set_ylim(8e-17, 3)
    b.set_ylabel("Maximum absolute error to binary64 reference")
    for ax in (a, b):
        ax.set_xticks(range(4), [f"{n:,}" for n in lengths])
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.set_xlabel("Readings per history", labelpad=6)
        ax.grid(axis="y", color=RULE, alpha=0.7)
        ax.legend(
            frameon=False,
            fontsize=9,
            loc="upper left" if ax is a else "center left",
            ncol=1 if ax is a else 3,
        )
    finish(
        fig,
        "filter_cost.png",
        "Times include forward, loss and backward in PyTorch. Sequential unrolling stops at 4,096. All 32 nonfinite cases occurred in the unnormalized control.",
    )


def one_change():
    rows = read(OUT / "one_change/scores.csv")
    rates = read(OUT / "one_change/intervals.csv")
    assert len(rows) == 576 and len(rates) == 436
    fig = page(
        "A better decoder changes which measurements help",
        "Left compares three decoders as blocks get shorter. Right compares two ways to spend the same measurement budget.",
        h=6.4,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.094, right=0.966, top=0.66, bottom=0.26, wspace=0.30)
    a.set_title("Squared error decreases with block count", loc="left", pad=16)
    b.set_title("Signed pairing versus largest magnitude", loc="left", pad=16)
    systems = [(1, 1), (2, 8), (4, 4), (8, 2)]
    labels = [f"κ = {k}, q = {q}" for k, q in systems]
    for name, color, label, offset in (
        ("conditional", MUTED, "Two sums", -0.21),
        ("complete", WARM, "Full quadratic", 0),
        ("product", ACCENT, "One change", 0.21),
    ):
        vals = [
            next(r for r in rates if int(r["k"]) == k and r["measure"] == "long_exponent_" + name)
            for k, q in systems
        ]
        lo, y, hi = [np.array([float(r[k]) for r in vals]) for k in ("low", "mean", "high")]
        a.errorbar(
            y,
            np.arange(4) + offset,
            xerr=[y - lo, hi - y],
            fmt="o",
            ms=5,
            lw=1.5,
            capsize=3,
            color=color,
            label=label,
        )
    a.set_yticks(range(4), labels)
    a.set_ylim(3.45, -0.45)
    a.set_xlim(2.55, 6.45)
    a.set_xticks([3, 4, 5, 6])
    a.set_xlabel("Estimated exponent, 128 to 512 blocks")
    a.legend(
        loc="upper left",
        ncol=3,
        bbox_to_anchor=(-0.02, -0.22),
        frameon=False,
        fontsize=9.5,
        columnspacing=1.2,
        handletextpad=0.25,
    )
    x = np.arange(3)
    b.axhline(1, lw=1.1, c=INK, linestyle="--")
    for (k, q), label, c, marker in zip(
        systems, labels, [MUTED, WARM, INK, ACCENT], ["o", "s", "^", "D"], strict=True
    ):
        for d in (512, 1024, 2048):
            ratios = []
            for m in (d // 8, d // 4, 3 * d // 8):
                group = [r for r in rows if (int(r["k"]), int(r["d"]), int(r["m"])) == (k, d, m)]
                assert len(group) == 16
                ratios.append(
                    sum(float(r["signed"]) for r in group)
                    / sum(float(r["magnitude"]) for r in group)
                )
            b.plot(
                x,
                ratios,
                color=c,
                alpha=0.85 if d == 2048 else 0.30,
                lw=2.5 if d == 2048 else 1.1,
                marker=marker,
                ms=5 if d == 2048 else 2.5,
                label=label if d == 2048 else None,
            )
    b.set_yscale("log")
    b.set_ylabel("Squared error ratio")
    b.set_ylim(0.43, 7)
    b.set_yticks([0.5, 1, 2, 4], ["0.5×", "1×", "2×", "4×"])
    b.set_xticks(x, ["25%", "50%", "75%"])
    b.set_xlabel("Share of measurements spent on the first pass")
    b.legend(
        loc="upper left",
        ncol=4,
        bbox_to_anchor=(-0.11, -0.22),
        frameon=False,
        fontsize=9,
        columnspacing=1,
        handlelength=1.4,
    )
    a.grid(axis="x", color=RULE)
    b.grid(axis="y", color=RULE)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.minorticks_off()
    finish(
        fig,
        "one_change.png",
        "16 seeds, 128 histories per seed, 12,288 readings each. Bars show marginal 95% intervals. Bold lines use 2,048 measurements, faint lines 512 and 1,024.",
    )


def evidence_replication():
    scores = read(OUT / "evidence_replication_scores/scores.csv")
    refs = read(OUT / "evidence_replication_moments/scores.csv")
    assert len(scores) == 1600 and len(refs) == 448
    fig = page(
        "When the observations weaken, the update matters",
        "Terminal error to the exact posterior. Each fitted model trained on 16 steps. Weak uses 256 readings in one time unit.",
        h=6.8,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.19, right=0.963, bottom=0.23, top=0.685, wspace=0.43)
    models = [
        ("swiglu", "Direct SwiGLU", MUTED),
        ("gru", "Direct GRU", MUTED),
        ("affine", "Exponential affine", INK),
        ("liquid", "Exponential feedback", INK),
        ("feedback", "Direct sign feedback", WARM),
        ("swiglu_feedback", "SwiGLU + scalar filter", ACCENT),
        ("table_feedback", "Original table + filter", WARM),
        ("fast_feedback", "Fast table + filter", ACCENT),
        ("shared_feedback", "Training estimates", INK),
    ]

    def series(system, model, key="weak"):
        rows = [
            r
            for r in (refs if model.startswith("shared") else scores)
            if r["task"] == "evidence_" + system and r["model"] == model
        ]
        assert len(rows) == 16 and all(r.get("id_ok", "True") == "True" for r in rows)
        return np.array([float(r[key]) for r in rows])

    a.set_title("Drift   ·   all 16 seeds", loc="left", pad=15)
    for i, (arm, _, color) in enumerate(models):
        y = series("drift", arm)
        a.scatter(y, i + np.linspace(-0.16, 0.16, len(y)), s=13, alpha=0.35, color=color, lw=0)
        a.scatter(y.mean(), i, s=53, color=color, edgecolor="white", lw=0.8, zorder=3)
    a.set_yticks(np.arange(len(models)), [t for _, t, _ in models], fontsize=10.5)
    a.set_ylim(len(models) - 0.35, -0.65)
    a.set_xscale("log")
    a.set_xticks(
        [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], [".001", ".003", ".01", ".03", ".1", ".3", "1"]
    )
    a.set_xlabel("Weak RMSE, log scale")
    a.grid(axis="x", color=RULE)
    b.set_title("Eight parameters   ·   same table", loc="left", pad=15)
    for i, system in enumerate(("turn", "still", "drift", "array")):
        for j, (arm, c) in enumerate((("fast_feedback", ACCENT), ("fast_linear", WARM))):
            y = series(system, arm)
            b.bar(i + (0.18 if j else -0.18), y.mean(), width=0.32, color=c, zorder=2)
            b.errorbar(
                i + (0.18 if j else -0.18),
                y.mean(),
                yerr=2.13145 * y.std(ddof=1) / 4,
                fmt="none",
                lw=1.1,
                color=INK,
                capsize=3,
                zorder=3,
            )
    b.set_ylabel("Mean Weak RMSE")
    b.set_xticks(range(4), ["Turn", "Still", "Drift", "Array"])
    b.grid(axis="y", color=RULE)
    for x, c, text in ((0.653, ACCENT, "Sign feedback"), (0.802, WARM, "Linear + tanh")):
        fig.text(x, 0.131, "■", fontsize=14, color=c)
        fig.text(x + 0.018, 0.132, text, fontsize=11, color=MUTED)
    finish(
        fig,
        "evidence_replication.png",
        "Large dots show means. Bars include marginal 95% intervals over training seeds. The training estimates assume the observation and switching laws.",
    )


if __name__ == "__main__":
    hidden()
    switching()
    grids()
    gates()
    alias_floor()
    ordering()
    queries()
    silver()
    evidence_replication()
    one_change()
    filter_cost()
    adaptive()
    power()
    polygon()
    bridge_constant()
    irregular_filter()
    conditional()
    bridges()
    calibration_design()
    phase_tradeoff()
    cartesian()
    repair_fitted()
    repair_boundary()
    phase_fitted()
    routing()
    interference()
    phase_variable()
    scan_cutoff()
    pulse_symmetry()
    exchange_identification()
    timing_horizon()
    exchange()
    return_timing()
    shear_scaling()
    linked()
    shear_calibration()
    displacements()
    alignment()
    read_optimization()
    read_precision()
    cadence()
    phase_precision()
    vote_tests()
    phase_rank()
    observed_cost()
    clock_panels()
    rearrangement()
    duration_input()
    projected_flow()
    action_transfer()
    first_error()
    transport()
    calibration()
    delay()
    placement()
    lifting()
    multirate()
    stability()
    signs()
    symmetry()
    rounding()
    pulse()
    drive()
    orders()
    fractional()
    balancing()
