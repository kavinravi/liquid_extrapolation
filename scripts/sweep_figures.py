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


def feature_length():
    rows = read(OUT / "feature_length/scores.csv")
    assert len(rows) == 4032
    ns = np.array(sorted({int(r["n"]) for r in rows}))
    fig = page(
        "A small sensor bias grows with the number of readings",
        "Each panel uses the same scalar feedback rule for a full unit of time. Lower terminal posterior RMSE is better.",
        h=6.5,
    )
    curves = [
        ("estimated_256", "Estimated mean  ·  256 draws", "#967052", "s", "--"),
        ("raw", "Raw", WARM, "o", "-"),
        ("estimated_65536", "Estimated mean  ·  65,536 draws", MUTED, "v", ":"),
        ("population", "Population mean", INK, "D", "-"),
        ("stein", "Stein", ACCENT, "o", "-"),
    ]
    for i, law in enumerate(("correlation", "axes", "radial", "wave")):
        ax = fig.add_axes([0.066 + 0.235 * i, 0.23, 0.207, 0.405])
        ax.set_title(law.title(), loc="left", fontsize=14, pad=15)
        ax.set_xscale("log", base=4)
        ax.set_xticks([16, 256, 4096, 65536], ["16", "256", "4,096", "65,536"])
        ax.set_xlim(11, 112000)
        ax.set_ylim(0, 0.76)
        ax.set_yticks(np.arange(0, 0.8, 0.2))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.tick_params(labelleft=i == 0, labelsize=9)
        for name, label, color, marker, style in curves:
            z = [r for r in rows if r["law"] == law and r["model"] == name]
            mean = []
            for n in ns:
                vals = [float(r["rmse"]) for r in z if int(r["n"]) == n]
                assert len(vals) == 16
                mean.append(np.mean(vals))
            ax.plot(ns, mean, color=color, ls=style, marker=marker, ms=4.4, lw=2.2, label=label)
        ax.set_xlabel("Readings", labelpad=7, fontsize=10)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.741),
        frameon=False,
        ncol=5,
        fontsize=10.5,
        columnspacing=1.8,
    )
    finish(
        fig,
        "feature_length.png",
        "Means over 16 fitted seeds with 32 new paths each. Three curves subtract a noise mean from Raw. Stein enforces zero mean during training.",
    )


def innovation_length():
    data = read(OUT / "innovation_length/scores.csv")
    assert len(data) == 6272
    fig = page(
        "Small errors in the time exponent matter more on a finer grid",
        "Choose a single sensor for a whole record. Reset the fitted exponent to ½, preserving every other trained weight.",
        h=6.6,
    )
    ns = sorted({int(r["n"]) for r in data})
    for i, name in enumerate(("turn", "still", "drift", "array")):
        ax = fig.add_axes([0.063 + 0.235 * i, 0.23, 0.208, 0.41])
        task = [r for r in data if r["task"] == "evidence_" + name]

        def values(arm):
            a = [
                [float(r["rmse"]) for r in task if r["model"] == arm and int(r["n"]) == n]
                for n in ns
            ]
            assert np.shape(a) == (7, 16)
            return np.mean(a, axis=1)

        for j, start in enumerate(("0", "1")):
            arm = "learn_" + start
            y = values(arm)
            reset = values(arm + "_half")
            assert y[0] == reset[0]
            ax.plot(
                ns,
                y,
                marker=("o", "s")[j],
                markersize=4,
                lw=1.9,
                color=(WARM, "#8F461E")[j],
                ls=("-", "--")[j],
                label="Learn from " + start,
            )
            ax.plot(
                ns,
                reset,
                marker=("o", "s")[j],
                markersize=4,
                lw=1.9,
                color=(ACCENT, INK)[j],
                ls=("-", "--")[j],
                label="Reset from fit " + start,
            )
        ax.set_title(name.title(), loc="left", pad=14, fontsize=14)
        ax.set_xscale("log", base=4)
        ax.set_xticks([16, 256, 4096, 65536], ["16", "256", "4,096", "65,536"])
        ax.set_xlim(11, 112000)
        assert max(max(line.get_ydata()) for line in ax.lines) < 0.12
        ax.set_ylim(0, 0.125)
        ax.set_yticks(np.arange(0, 0.121, 0.02))
        ax.tick_params(labelleft=i == 0, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.set_xlabel("Readings in one time unit", labelpad=7, fontsize=10)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.741),
        ncol=4,
        frameon=False,
        fontsize=11,
        columnspacing=2,
    )
    finish(
        fig,
        "innovation_length.png",
        "Mean terminal posterior RMSE across 16 training seeds and 32 fresh histories per seed. The curves coincide within each pair at 16 readings.",
    )


def polarity():
    data = read(OUT / "offset/scores.csv")
    rates = read(OUT / "offset/intervals.csv")
    assert len(data) == 5760 and len(rates) == 528
    fig = page(
        "Flipping the sensor can protect a weak signal from an unknown offset",
        "The sign must change before the offset enters the measurement. All five decoders subtract the grand mean.",
        h=6.6,
    )
    left = fig.add_axes([0.084, 0.235, 0.419, 0.427])
    right = fig.add_axes([0.669, 0.235, 0.27, 0.427])
    left.set_title("One system without calibration", loc="left", fontsize=14, pad=16)
    right.set_title("Rate across all systems", loc="left", fontsize=14, pad=16)
    ns = sorted({int(r["n"]) for r in data})
    for j, (name, label, color, mark) in enumerate(
        (
            ("constant", "Constant", MUTED, "s"),
            ("random", "Random", "#927441", "o"),
            ("alternating", "Alternating", WARM, "D"),
            ("abba", "Four steps", ACCENT, "o"),
            ("eight", "Eight steps", INK, "^"),
        )
    ):
        selected = [r for r in data if r["k"] == "2" and r["ratio"] == "0" and r["method"] == name]
        v = np.array([[float(r["error"]) for r in selected if int(r["n"]) == n] for n in ns])
        assert v.shape == (6, 16)
        left.plot(
            ns,
            v.mean(1),
            color=color,
            marker=mark,
            ms=5,
            lw=2,
            ls="--" if name == "eight" else "-",
            label=label,
        )
        vals = [
            float(r["mean"]) for r in rates if r["method"] == name and r["metric"] == "exponent"
        ]
        assert len(vals) == 12
        right.scatter(
            vals, 4 - j + np.linspace(-0.19, 0.19, 12), s=15, color=color, alpha=0.9, linewidths=0
        )
        right.text(
            4.58, 4 - j, f"{np.mean(vals):.2f}", va="center", ha="left", color=color, weight="bold"
        )
    left.set_xscale("log", base=4)
    left.set_yscale("log")
    left.set_xticks(ns, [f"{n:,}" for n in ns])
    left.set_yticks(10.0 ** np.arange(-15, 1, 3))
    left.set_xlabel("Readings in one time unit", labelpad=7)
    left.set_ylabel("Excess squared error", labelpad=8)
    left.grid(axis="y", color=RULE)
    left.set_axisbelow(True)
    right.set_yticks(range(5), ["Eight steps", "Four steps", "Alternating", "Random", "Constant"])
    right.set_ylim(-0.45, 4.45)
    right.set_xlim(-0.2, 5.1)
    right.set_xticks(range(5))
    right.set_xlabel(r"Estimated exponent  $p$  in  $n^{-p}$", labelpad=7)
    right.grid(axis="x", color=RULE)
    right.set_axisbelow(True)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.74),
        ncol=5,
        frameon=False,
        fontsize=11,
    )
    finish(
        fig,
        "polarity.png",
        "Left uses κ = 2 and squared gain 8. Right shows 4 systems × 3 calibration budgets, with their means. The four-step pattern is + − − +.",
    )


def harmonic_selection():
    scores = read(OUT / "harmonic_length/scores.csv")
    assert len(scores) == 5120
    names = ("local", "poly", "wave", "radial")
    arms = (
        ("all", "All tables", WARM),
        ("constrained", "Centered only", INK),
        ("correct_selected", "Subtract after selection", ACCENT),
    )
    fig = page(
        "The best short-record fit can hide a calibration error",
        "Choose on validation sequences of 16 steps. Evaluate on fresh records with 65,536 measurements in the same unit of time.",
        h=6.7,
    )
    left = fig.add_axes([0.076, 0.23, 0.457, 0.44])
    right = fig.add_axes([0.648, 0.23, 0.302, 0.44])
    left.set_title("Mean terminal RMSE", loc="left", pad=14, fontsize=14)
    right.set_title("Radial across 16 seeds", loc="left", pad=14, fontsize=14)
    a = np.arange(len(names))
    final = [r for r in scores if int(r["n"]) == 65536]

    def values(law, m):
        rows = sorted(
            (r for r in final if r["model"] == m and r["law"] == law), key=lambda r: int(r["seed"])
        )
        assert len(rows) == len({r["seed"] for r in rows}) == 16
        return np.array([float(r["rmse"]) for r in rows])

    for j, (m, label, color) in enumerate(arms):
        avg = [np.mean(values(law, m)) for law in names]
        left.bar(a + 0.24 * (j - 1), avg, width=0.212, label=label, color=color)
    left.set_xticks(a, [law.title() for law in names])
    left.set_ylim(0, 0.36)
    left.set_yticks([0, 0.1, 0.2, 0.3])
    left.grid(axis="y", color=RULE)
    left.set_axisbelow(True)
    left.set_xlabel("Observation law", labelpad=8)
    first, last = values("radial", "all"), values("radial", "correct_selected")
    for s in range(16):
        right.plot([0, 1], [first[s], last[s]], color="#ABBDC6", alpha=0.9, zorder=1, lw=1.3)
    for i, value, color in ((0, first, WARM), (1, last, ACCENT)):
        right.scatter(np.full(16, i), value, color=color, zorder=3, s=32)
    right.set_xlim(-0.22, 1.22)
    right.set_xticks([0, 1], ["Selected", "Same weights\noffset removed"])
    right.set_ylim(0, max(first.max(), last.max()) * 1.09)
    right.set_ylabel("Terminal RMSE", labelpad=8)
    right.set_axisbelow(True)
    right.grid(axis="y", color=RULE)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.747),
        ncol=3,
        frameon=False,
        fontsize=11,
        columnspacing=2.5,
    )
    finish(
        fig,
        "harmonic_selection.png",
        "All choices use the exact short-record posterior for validation. The paired difference intervals for Local, Poly and Wave include zero.",
    )


def rank_cost():
    rows = read(OUT / "rank_test/scores.csv")
    assert len(rows) == 5184
    fig = page(
        "Relearn the sensor scales every time they change",
        "Terminal excess squared error on two-channel measurements. The ideal filter knows the interaction and both calibration curves.",
        h=6.7,
    )
    ns = sorted({int(r["n"]) for r in rows})

    def series(law, method, count=None, width=None):
        return np.array(
            [
                [
                    float(r["error"])
                    for r in rows
                    if r["law"] == law
                    and r["method"] == method
                    and int(r["n"]) == n
                    and (int(r["segments"]) == count or int(r["width"]) == width)
                ]
                for n in ns
            ]
        )

    for i, law in enumerate(("wave", "poly")):
        ax = fig.add_axes([0.086 + 0.47 * i, 0.23, 0.391, 0.423])
        ax.set_title(law.title(), loc="left", pad=14, fontsize=14)
        for m, b, w, color, mark, style, label in (
            ("pooled", 4, None, WARM, "s", "-", "Pooled · 4 segments"),
            ("segment", None, 4, MUTED, "x", "--", "4 readings per segment"),
            ("segment", 16, None, "#8F6D3D", "^", "-", "16 segments"),
            ("segment", 4, None, INK, "s", "-", "4 segments"),
            ("segment", 1, None, ACCENT, "o", "-", "1 segment"),
        ):
            v = series(law, m, b, w)
            assert v.shape == (6, 16)
            ax.plot(ns, v.mean(1), lw=1.9, marker=mark, color=color, ms=5, ls=style, label=label)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 1.2)
        ax.set_yticks(10.0 ** np.arange(-4, 1))
        ax.set_xscale("log", base=4)
        ax.set_xticks(ns, [f"{x:,}" for x in ns])
        ax.set_xlabel("Readings in one time unit", labelpad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.50, 0.747),
        ncol=5,
        frameon=False,
        fontsize=10,
        columnspacing=1.35,
    )
    finish(
        fig,
        "rank_cost.png",
        "Rank separately in each known segment unless labeled pooled. The error falls roughly as 1/n at a fixed segment count. Means over 16 seeds.",
    )


def hidden_changes():
    from collections import defaultdict
    from scipy.stats import t

    rows = read(OUT / "hidden_test/scores.csv")
    assert len(rows) == 24640
    data = defaultdict(list)
    for r in rows:
        if r["segments"] == "4":
            data[r["law"], int(r["n"]), r["method"]].append(float(r["error"]))
    ns = sorted({n for _, n, _ in data})
    fig = page(
        "Filtering without a recalibration signal",
        "Four unknown periods per record. Curves show excess mean squared error over the fully calibrated predictor. Lower is better.",
        h=6.85,
    )
    for col, law in enumerate(("single", "twist")):
        ax = fig.add_axes([0.081 + 0.473 * col, 0.218, 0.394, 0.445])
        ax.set_title(
            "One informative channel" if not col else "Evidence in the interaction",
            loc="left",
            pad=14,
            fontsize=14,
        )
        for method, label, color, mark, style in (
            ("pooled", "Pooled ranks", WARM, "o", "-"),
            ("window64", "Past 64", MUTED, "^", "--"),
            ("window1024", "Past 1,024", "#8F6D3D", "s", ":"),
            ("likelihood", "Streaming tree", ACCENT, "o", "-"),
            ("known", "Given change times", INK, "D", "-"),
        ):
            a = np.array([data[law, n, method] for n in ns])
            assert a.shape == (6, 16)
            y = a.mean(1)
            lw = 2.7 if method == "likelihood" else 1.7
            ax.plot(ns, y, label=label, color=color, lw=lw, marker=mark, ms=5.2, ls=style)
            if method in ("likelihood", "known"):
                h = t.ppf(0.975, 15) * a.std(1, ddof=1) / 4
                assert np.all(y > h)
                ax.fill_between(ns, y - h, y + h, color=color, alpha=0.14, lw=0)
        ax.set_xscale("log", base=4)
        ax.set_xticks(ns, [f"{n:,}" for n in ns])
        ax.set_yscale("log")
        ax.set_ylim(6e-5, 1.0)
        ax.set_yticks(10.0 ** np.arange(-4, 1))
        ax.set_xlabel("Readings in one time unit", labelpad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.75),
        ncol=5,
        frameon=False,
        fontsize=10,
    )
    finish(
        fig,
        "hidden_changes.png",
        "The tree uses likelihood weights. Pooled and known-time ranks can revisit earlier readings. Shading gives marginal 95% intervals over 16 seeds.",
    )


def learned_ranks():
    from collections import defaultdict
    from scipy.stats import t

    data = defaultdict(list)
    rows = read(OUT / "interaction_length/scores.csv")
    for r in rows:
        if r["segments"] in ("0", "4"):
            data[r["law"], r["model"], r["mix"], int(r["segments"]), int(r["n"])].append(
                float(r["rmse"])
            )
    assert len(rows) == 8960
    ns = sorted({n for *_, n in data})
    fig = page(
        "What survives a change of sensor scale?",
        "Each record covers one time unit. Both channels are ranked separately within four known periods. The fitted weights stay fixed.",
        h=6.9,
    )
    for i, (law, model, title) in enumerate(
        (
            ("twist", "series8", "Twist   /   signal in a pair"),
            ("single", "full8", "Single   /   signal in one channel"),
            ("single", "full8", "Single   /   balanced sensor gains"),
        )
    ):
        mix = "balanced" if i == 2 else "equal"
        ax = fig.add_axes([0.067 + 0.316 * i, 0.225, 0.267, 0.433])
        ax.set_title(title, loc="left", fontsize=12.2, pad=13)
        for arm, j, label, color, ls, marker in (
            (model, 0, "Fitted, original scales", INK, "--", "s"),
            ("oracle", 4, "True law, ranks", WARM, "-", "^"),
            (model, 4, "Fitted, ranks", ACCENT, "-", "o"),
        ):
            a = np.array([data[law, arm, mix, j, n] for n in ns])
            assert a.shape == (4, 16)
            y = a.mean(1)
            h = t.ppf(0.975, 15) * a.std(1, ddof=1) / 4
            ax.plot(
                ns,
                y,
                label=label,
                color=color,
                marker=marker,
                ls=ls,
                lw=2,
                ms=6,
                markerfacecolor="white",
                mew=1.7,
            )
            ax.fill_between(ns, y - h, y + h, color=color, alpha=0.14, lw=0)
        ax.set_xscale("log", base=16)
        ax.set_xticks(ns, [f"{n:,}" for n in ns])
        ax.set_yscale("log")
        ax.set_ylim(0.003, 1)
        ax.set_yticks([0.005, 0.01, 0.03, 0.1, 0.3, 1], [".005", ".01", ".03", ".1", ".3", "1"])
        ax.set_xlabel("Number of readings", labelpad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.746),
        ncol=3,
        frameon=False,
    )
    finish(
        fig,
        "learned_ranks.png",
        "Terminal posterior RMSE with marginal 95% intervals over 16 seeds. Series 8 on Twist and Full 8 on Single. The two Single designs match mean squared gain.",
    )


def order_filter():
    def panel(name):
        rows = read(OUT / name / "scores.csv")
        return [r for r in rows if r["kind"] == "logit" and r["n"] == "16" and r["rate"] == "2"]

    limits = panel("order_precision")
    algos = panel("order_correction")
    a = np.array([float(r["a"]) for r in algos])
    np.testing.assert_array_equal(a, [1 / 16, 1 / 8, 0.25, 0.5, 1, 1.5])
    fig = page(
        "Three-key products help most when the signal is weak",
        "All 65,536 key sequences of length 16 at switching rate 2. Every predictor uses a final tanh. Lower squared error is better.",
        h=7.1,
    )
    left = fig.add_axes([0.081, 0.220, 0.386, 0.417])
    right = fig.add_axes([0.575, 0.220, 0.386, 0.417])
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks(a, ["1/16", "1/8", "1/4", "1/2", "1", "1.5"])
        ax.set_xlabel("Signal amplitude", labelpad=8)
        ax.set_yscale("log")
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.set_xlim(0.057, 1.64)
        ax.tick_params(pad=6)
    left.set_title("Bounds on best possible squared error", loc="left", pad=48, fontsize=14)
    right.set_title("Error relative to the logit projection", loc="left", pad=48, fontsize=14)
    for degree, color, marker in zip((1, 3, 5), (INK, WARM, ACCENT), ("o", "s", "D"), strict=True):
        rows = [r for r in limits if int(r["degree"]) == degree]
        np.testing.assert_array_equal(a, [float(r["a"]) for r in rows])
        lo = np.array([max(float(r["global_lower"]), float(r["block_lower"])) for r in rows])
        hi = np.array([float(r["projected"]) for r in rows])
        assert (lo <= hi).all()
        left.fill_between(a, lo, hi, color=color, alpha=0.19, lw=0)
        left.plot(a, lo, color=color, lw=1, ls=(0, (2, 2)))
        left.plot(a, hi, color=color, lw=2.2, marker=marker, label=f"Degree {degree}", ms=5)
    left.set_ylim(1e-22, 0.03)
    left.set_yticks([1e-21, 1e-17, 1e-13, 1e-9, 1e-5, 1e-2])
    right.set_ylim(0.000009, 160)
    right.set_yticks(
        [0.00001, 0.001, 0.1, 1, 10, 100], ["0.00001×", "0.001×", "0.1×", "1×", "10×", "100×"]
    )
    right.axhline(1, color=MUTED, lw=1.3, ls=(0, (4, 3)))
    for name, label, color, marker in (
        ("linear", "Discount", INK, "o"),
        ("corrected", "Corrected", ACCENT, "D"),
        ("cubic", "Cubic", WARM, "s"),
    ):
        y = np.array([float(r[name]) / float(r["projected"]) for r in algos])
        right.plot(a, y, color=color, lw=2.2, marker=marker, label=label, ms=5)
    for ax in (left, right):
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.027, 1.02),
            frameon=False,
            ncol=3,
            fontsize=10.5,
            columnspacing=1.3,
        )
    finish(
        fig,
        "order_filter.png",
        "Shading spans the lower and upper bounds at left. At right, 1× uses the true logit projected onto single keys. Corrected keeps the linear part of the cubic term.",
    )


def signed_clock():
    rows = read(OUT / "signed_replication_scores/scores.csv") + read(
        OUT / "signed_reference/scores.csv"
    )
    tasks = sorted({r["task"] for r in rows})
    assert len(tasks) == 6
    fig = page(
        "The reference duration steers the learned exponent",
        "Three equivalent filters share a starting function. All fits use 393,216 labels. Points average 16 seeds with marginal 95% intervals.",
        h=7.2,
    )
    centers = np.arange(6)
    for j, (key, title) in enumerate(
        [("power", "Fitted exponent"), ("weak", "Posterior RMSE at 256 readings")]
    ):
        ax = fig.add_axes([0.07 + 0.49 * j, 0.22, 0.40, 0.43])
        ax.set_title(title, loc="left", fontsize=14, pad=46)
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.axvline(2.5, color=RULE)
        ax.set_xticks(centers, [".425", ".500", ".575"] * 2)
        for i, name in enumerate(["Curve", "Mix"]):
            ax.text(
                1 + 3 * i,
                -0.19,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                color=MUTED,
                fontsize=11,
            )
        ax.set_xlim(-0.5, 5.5)
        ax.set_ylim((0.2, 0.8) if not j else (0, 0.31))
        if not j:
            for i, true in enumerate([0.425, 0.5, 0.575] * 2):
                ax.plot(
                    [i - 0.42, i + 0.42],
                    [true] * 2,
                    color=INK,
                    lw=1.6,
                    ls="--",
                    label="Truth" if i == 0 else None,
                )
        for offset, model, name, color, marker in (
            (-0.23, "scalar", "Lower", WARM, "^"),
            (-0.078, "pivot", "Middle", ACCENT, "o"),
            (0.078, "high", "Upper", INK, "v"),
            (0.23, "joint", "Likelihood", "#8456A2", "D"),
        ):
            data = np.array(
                [
                    [float(r[key]) for r in rows if r["task"] == t and r["model"] == model]
                    for t in tasks
                ]
            )
            assert data.shape == (6, 16)
            ax.errorbar(
                centers + offset,
                data.mean(1),
                2.13145 * data.std(1, ddof=1) / 4,
                fmt=marker,
                color=color,
                ms=6,
                lw=1.4,
                capsize=3,
                label=name,
            )
        ax.legend(
            ncol=5,
            frameon=False,
            columnspacing=1,
            loc="lower left",
            bbox_to_anchor=(-0.025, 1.01),
            fontsize=10,
            handletextpad=0.35,
        )
    finish(
        fig,
        "signed_clock.png",
        "Horizontal labels give the true exponent by sensor. Lower, Middle and Upper use sign loss. Likelihood fits the observation law and sign transitions directly.",
    )


def signed_choice():
    table = read(OUT / "signed_validation/intervals.csv")
    fig = page(
        "More validation data helps, but the library changes the winner",
        "Models trained on 16 readings. Evaluate on 16,384. Each curve averages six systems, 16 fits per system and eight short validation sets.",
        h=7.2,
    )
    labels = 4096 * 4 ** np.arange(4)
    for i, (pool, title) in enumerate(
        [("neural", "16 neural filters"), ("all", "Plus six statistical filters")]
    ):
        ax = fig.add_axes([0.084 + 0.49 * i, 0.22, 0.389, 0.44])
        ax.set_title(title, loc="left", fontsize=14, pad=45)
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.set_ylim(0.00038, 0.23)
        ax.minorticks_off()
        ax.set_yticks(
            [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
            [".0005", ".001", ".002", ".005", ".01", ".02", ".05", ".1"],
        )
        ax.set_xlabel("Labels available for validation", labelpad=9)
        ax.set_ylabel("Terminal posterior MSE", labelpad=9)
        ax.tick_params(pad=6)
        ax.set_xticks(range(4), [f"{n:,}" for n in labels])
        for rule, label, color, marker, ls in (
            ("short", "Short", INK, "o", "-"),
            ("transfer", "Transferred", WARM, "^", "-"),
            ("assume_half", "Half", ACCENT, "s", "-"),
            ("given", "Given", "#80589A", "D", "--"),
            ("minimum", "Min.", MUTED, "", "--"),
        ):
            m = []
            for count in labels:
                z = [
                    r
                    for r in table
                    if r["library"] == pool
                    and r["n"] == "16384"
                    and int(r["labels"]) == count
                    and r["control"] == ("short" if rule == "transfer" else rule)
                ]
                assert len(z) == 6
                m.append(
                    np.mean([float(r["transfer" if rule == "transfer" else "other"]) for r in z])
                )
            ax.plot(range(4), m, label=label, color=color, marker=marker, lw=2.2, ls=ls, ms=6)
        ax.legend(
            ncol=5,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.02),
            frameon=False,
            fontsize=10,
            columnspacing=0.95,
            handlelength=1.7,
            handletextpad=0.4,
        )
    finish(
        fig,
        "signed_choice.png",
        "Given supplies the true exponent and rate. Min. takes the best candidate on each test bank. Both use information unavailable to the three solid curves.",
    )


def clock_holdout():
    from scripts.clock_experiment import D, gains, WORLDS

    rows = read(OUT / "clock_holdout/intervals.csv")
    fig = page(
        "Two short training intervals can beat the old information limit",
        "256 new systems. Same 262,144 sign labels in records of length 16. Each terminal test uses 16,384 readings without labels or prior test records.",
        h=7.4,
    )
    left = fig.add_axes([0.075, 0.215, 0.37, 0.445])
    right = fig.add_axes([0.548, 0.215, 0.423, 0.445])
    left.set_title("Departures from the power law", loc="left", pad=52, fontsize=14)
    right.set_title("Original error bound minus achieved MSE", loc="left", pad=52, fontsize=14)
    t = np.linspace(-1, 10, 441)
    z = np.array([gains(0.5, x * D) for x in t])
    for j, color, ls, label in ((1, INK, "-", "Quadratic"), (3, WARM, "--", "Late bend")):
        for k in (j, j + 1):
            left.plot(t, z[:, k], label=label if j == k else None, color=color, lw=2.2, ls=ls)
    left.plot(t, z[:, 0], color=MUTED, lw=1.2, ls=":", label="Power")
    left.scatter([-1, 0], [0, 0], s=48, color=INK, zorder=5, ec="white")
    left.axvline(8, color=ACCENT, alpha=0.7, lw=1.4)
    left.scatter([8] * 5, z[np.where(t == 8)[0][0]], color=ACCENT, s=40, zorder=6, ec="white")
    for x, y, label, color in [
        (-0.55, 0.09, "Original", INK),
        (7.65, 0.404, "New", ACCENT),
        (10, -0.51, "Test", MUTED),
    ]:
        left.text(x, y, label, color=color, ha="center", fontsize=10)
    left.set_ylim(-0.55, 0.53)
    left.set_ylabel("Log gain relative to base power", labelpad=9)
    left.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
    left.set_xticks([-1, 0, 2, 4, 6, 8, 10], ["2", "1", "1/4", "1/16", "1/64", "1/256", "1/1024"])
    left.set_xlabel("Interval relative to the base (log scale)", labelpad=11)
    left.set_xlim(-1.85, 10.9)
    right.axhline(0, lw=1.5, color=INK)
    right.axhspan(-0.001, 0, color=RULE, alpha=0.35)
    for i, (name, label, color, marker) in enumerate(
        [
            ("wide", "Wide", MUTED, "s"),
            ("design", "Design", WARM, "^"),
            ("two", "Two spacings", ACCENT, "o"),
        ]
    ):
        d = {r["world"]: r for r in rows if r["model"] == name and r["control"] == "floor"}
        assert set(d) == set(WORLDS)
        x = np.arange(5) + (i - 1) * 0.215
        y, upper = np.array([[float(d[w][k]) for w in WORLDS] for k in ("mean", "sim_high")])
        right.errorbar(
            x, y, yerr=upper - y, fmt=marker, color=color, label=label, ms=6, capsize=3, lw=1.65
        )
    right.set_xticks(range(5), ["Power", "Quad −", "Quad +", "Bend −", "Bend +"])
    right.set_xlabel("Sensor law", labelpad=11)
    right.set_xlim(-0.56, 4.56)
    right.set_yticks(np.arange(5) * 0.002)
    right.set_ylim(-0.00055, 0.0086)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.tick_params(pad=6)
        ax.legend(
            frameon=False,
            ncol=3,
            fontsize=10.5,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.05),
            columnspacing=1.4,
            handletextpad=0.55,
        )
    finish(
        fig,
        "clock_holdout.png",
        "Positive gaps favor collecting shorter intervals. Bars give simultaneous 95% Monte Carlo intervals. Two spacings uses only the base and the new interval.",
    )


def target_gain():
    rows = read(OUT / "target_gain/intervals.csv")
    summary = {(r["world"], r["model"], int(r["m"])): r for r in rows if not r["control"]}
    t = [1, 4, 8, 16, 64, 256]
    fig = page(
        "How much can earlier unlabelled records teach the filter?",
        "96 sensors. Each extra record has 16,384 readings at the new spacing. Every forecast uses a fresh record, independent of the extra observations.",
        h=7.35,
    )
    left = fig.add_axes([0.08, 0.22, 0.39, 0.439])
    right = fig.add_axes([0.569, 0.22, 0.398, 0.439])
    left.set_title("Three ways to estimate the gain", loc="left", pad=50, fontsize=14)
    right.set_title("Likelihood fit by actual change", loc="left", pad=50, fontsize=14)
    for i, ax in enumerate((left, right)):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(t, list(map(str, t)))
        ax.minorticks_off()
        ax.set_yticks(
            [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
            [".0005", ".001", ".002", ".005", ".01", ".02", ".05"],
        )
        ax.set_ylim(0.00033, 0.054)
        ax.set_xlim(0.8, 314)
        ax.set_ylabel("Terminal posterior MSE", labelpad=8)
        ax.set_xlabel("Earlier unlabelled records", labelpad=10)
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.tick_params(pad=6)
        ax.axvline(8, color=MUTED, lw=1.1, ls=(0, (1, 3)))
        if i == 0:
            ax.axhline(
                float(summary["all", "two", 0]["mean"]),
                color=MUTED,
                ls="--",
                lw=1.4,
                label="Labelled",
            )
            lines = [
                ("all", "blocks", "Blocks"),
                ("all", "pairs", "Pairs"),
                ("all", "likelihood", "Likelihood"),
            ]
        else:
            lines = [
                ("minus", "likelihood", "Weaker"),
                ("base", "likelihood", "Unchanged"),
                ("plus", "likelihood", "Stronger"),
            ]
        for (w, m, label), color, mark in zip(
            lines, [WARM, INK, ACCENT], ["^", "s", "o"], strict=True
        ):
            y, lo, hi = np.array(
                [[float(summary[w, m, n][k]) for n in t] for k in ("mean", "low", "high")]
            )
            ax.plot(t, y, lw=2.2, color=color, marker=mark, label=label)
            if i == 1:
                ax.fill_between(t, lo, hi, color=color, alpha=0.12, lw=0)
        ax.legend(
            frameon=False,
            ncol=4,
            loc="lower left",
            bbox_to_anchor=(-0.027, 1.05),
            fontsize=10,
            columnspacing=1.25,
            handlelength=1.7,
            handletextpad=0.45,
        )
    finish(
        fig,
        "target_gain.png",
        "Eight histories match the reading count of the labelled two-spacing calibration. Left averages the three gains equally. Shading shows marginal 95% intervals.",
    )


def detector_gap():
    data = read(OUT / "link_replication/intervals.csv")
    fig = page(
        "A factor of two can change what the labels identify",
        "96 draws. Original training uses intervals 1/16 and 1/4. Split moves a third of the same 1,048,576 labels to 1/8.",
        h=7,
    )
    length = np.array([64, 128, 256, 512, 1024, 2048, 4096])
    x = np.arange(len(length))
    left = fig.add_axes([0.085, 0.22, 0.375, 0.455])
    right = fig.add_axes([0.558, 0.22, 0.403, 0.455])
    left.set_title("Two known detectors, no labels", loc="left", fontsize=14, pad=46)
    right.set_title("Fitted detectors on Warp", loc="left", fontsize=14, pad=46)
    rows = [r for r in data if r["metric"] == "bayes" and r["design"] == "none"]
    assert [int(r["n"]) for r in rows] == length.tolist()
    y = np.array([float(r["mean"]) for r in rows])
    left.set_yscale("log")
    left.plot(x, y, color=RULE, linewidth=2, zorder=0)
    for i, c, label, marker in [(0, INK, "Whole step", "o"), (1, WARM, "Half step", "s")]:
        left.scatter(x[i::2], y[i::2], s=52, color=c, label=label, marker=marker, zorder=4)
    left.set_ylabel("Minimum average posterior MSE", labelpad=6)
    left.set_ylim(4e-12, 1.2e-3)
    left.set_yticks([1e-11, 1e-9, 1e-7, 1e-5, 1e-3])
    for d, model, c, marker, label in (
        ("original", "half", MUTED, "^", "Half power"),
        ("original", "harmonic", WARM, "s", "Original"),
        ("split", "harmonic", ACCENT, "o", "Split"),
    ):
        rows = [
            r
            for r in data
            if r["metric"] == "mse"
            and r["design"] == d
            and r["law"] == "warp"
            and r["model"] == model
            and not r["control"]
        ]
        assert [int(r["n"]) for r in rows] == length.tolist()
        y, lo, hi = np.array([[float(r[k]) * 1000 for r in rows] for k in ("mean", "low", "high")])
        right.errorbar(
            x,
            y,
            yerr=[y - lo, hi - y],
            color=c,
            label=label,
            marker=marker,
            lw=1.7,
            capsize=2.5,
            ms=5.8,
        )
    right.set_ylabel("Posterior MSE  ×  1,000", labelpad=8)
    right.set_ylim(-0.04, 1.91)
    right.set_yticks(np.arange(0, 1.9, 0.3))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.set_xticks(x, length)
        ax.set_xlim(-0.38, 6.38)
        ax.set_xlabel("Readings per unit of time", labelpad=10)
        ax.legend(
            loc="lower left",
            frameon=False,
            bbox_to_anchor=(-0.026, 1.03),
            ncol=3,
            handlelength=1.5,
            handletextpad=0.45,
            columnspacing=1.15,
            fontsize=10.5,
        )
    finish(
        fig,
        "detector_gap.png",
        "Right, harmonic regression knows the oscillation frequency. Half power fits a line at the base duration. Bars show marginal 95% intervals over draws.",
    )


def surface_parameters():
    src = OUT / "surface_replication_scores"
    rows = read(src / "scores.csv") + read(src / "reference.csv")
    rows.extend(
        r for r in read(OUT / "surface_midpoint_scores/scores.csv") if r["model"] != "pivot"
    )
    fig = page(
        "Moving the reference duration changes what training learns",
        "96 freshly drawn sensors. The anchor choices start with identical predictions and span the same functions.",
        h=7.55,
    )
    left = fig.add_axes([0.085, 0.218, 0.362, 0.445])
    right = fig.add_axes([0.613, 0.218, 0.355, 0.445])
    left.set_title("Fitted power of the time interval", loc="left", fontsize=14, pad=49)
    right.set_title("Mean terminal posterior RMSE", loc="left", fontsize=14, pad=49)

    def column(name, key):
        a = sorted((r for r in rows if r["model"] == name), key=lambda r: int(r["seed"]))
        assert len(a) == 96
        return np.array([float(r[key]) for r in a])

    x = column("pivot", "truth_power")
    left.plot([0.43, 0.57], [0.43, 0.57], lw=1.45, ls=":", color=MUTED)
    for m, label, marker, col in [
        ("scalar", "Lower", "^", WARM),
        ("pivot", "Midpoint", "o", ACCENT),
        ("high", "Upper", "v", INK),
    ]:
        left.scatter(
            x,
            column(m, "power"),
            alpha=0.8,
            color=col,
            marker=marker,
            s=27,
            label=label,
            ec="white",
            lw=0.4,
        )
    left.set_xlabel("True power", labelpad=10)
    left.set_ylabel("Fitted power", labelpad=7)
    left.set_yticks([0.25, 0.375, 0.5, 0.625, 0.75], [".25", ".375", ".50", ".625", ".75"])
    left.set_xticks([0.44, 0.47, 0.50, 0.53, 0.56])
    left.set_ylim(0.23, 0.77)
    left.set_xlim(0.432, 0.568)
    arms = (
        ("joint", "Joint likelihood"),
        ("fixed", "Power fixed"),
        ("pivot", "Midpoint"),
        ("mid_learn", "Learn strength"),
        ("mlp_pivot", "MLP midpoint"),
        ("mid_linear", "Linear memory"),
        ("mlp", "MLP lower"),
        ("scalar", "Lower"),
        ("high", "Upper"),
        ("late_feedback", "Late feedback"),
    )
    y = np.arange(len(arms))[::-1]
    a, b = [[column(m, k).mean() for m, _ in arms] for k in ("id", "weak")]
    right.hlines(y, a, b, color=RULE, linewidth=3)
    right.scatter(a, y, s=40, marker="s", color=INK, label="In distribution")
    right.scatter(b, y, s=52, color=ACCENT, ec="white", label="256 readings", zorder=3)
    right.set_yticks(y, [label for _, label in arms])
    right.set_ylim(-0.7, len(y) - 0.3)
    right.set_xticks([0, 0.05, 0.1, 0.15, 0.20])
    right.set_xlim(0, 0.224)
    right.set_xlabel("Lower is better", labelpad=10)
    for ax, axis in ((left, "y"), (right, "x")):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color=RULE)
        ax.tick_params(pad=6)
        ax.legend(
            frameon=False,
            bbox_to_anchor=(-0.025, 1.035),
            loc="lower left",
            ncol=3,
            columnspacing=1.15,
            fontsize=10.5,
            handlelength=1.0,
            handletextpad=0.45,
        )
    finish(
        fig,
        "surface_parameters.png",
        "The dotted line denotes exact recovery. Learn strength and Linear memory use the corrected midpoint. Joint fits the sensor likelihood and counts flips.",
    )


def sensor_calibration():
    from collections import defaultdict

    scores = defaultdict(list)
    for r in read(OUT / "surface_calibration/scores.csv"):
        scores[r["model"], r["rule"], int(r["n"])].append(float(r["mse"]))

    def mean(m, r, n):
        assert len(scores[m, r, n]) == 96
        return np.mean(scores[m, r, n])

    fig = page(
        "One fitted exponent accounts for most of the long-record error",
        "Reuse the same short labels. Freeze the sensor features and feedback strength. Test on fresh histories from the same 96 systems.",
        h=7.35,
    )
    left = fig.add_axes([0.085, 0.216, 0.356, 0.444])
    right = fig.add_axes([0.6, 0.216, 0.37, 0.444])
    left.set_title("Lower reference across test lengths", loc="left", pad=55, fontsize=14)
    right.set_title("At 16,384 readings", loc="left", pad=55, fontsize=14)
    n = [16, 256, 4096, 16384]
    for rule, label, color, marker in (
        ("original", "Original", WARM, "s"),
        ("power", "Exponent", ACCENT, "o"),
        ("all", "All three", INK, "^"),
    ):
        left.plot(
            n,
            [mean("scalar", rule, k) for k in n],
            label=label,
            lw=2.1,
            ms=6,
            marker=marker,
            color=color,
        )
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_ylabel("Mean posterior MSE", labelpad=7)
    left.set_ylim(0.00039, 0.28)
    left.set_xticks(n, ["16", "256", "4,096", "16,384"])
    left.set_xlabel("Readings per unit of time", labelpad=12)
    models = (
        ("high", "Upper"),
        ("scalar", "Lower"),
        ("mlp", "MLP lower"),
        ("mid_linear", "Linear memory"),
        ("mlp_pivot", "MLP midpoint"),
        ("mid_learn", "Learn strength"),
        ("pivot", "Midpoint"),
    )
    y = np.arange(len(models))[::-1]
    right.set_xscale("log")
    for row, (m, label) in zip(y, models, strict=True):
        x = [mean(m, r, 16384) for r in ("original", "all")]
        right.plot(x, [row, row], color=RULE, linewidth=3)
        right.scatter(x, [row, row], c=[WARM, INK], s=55, ec="white", zorder=4)
    right.axvline(mean("joint", "reference", 16384), ls="--", lw=1.6, color=ACCENT, label="Joint")
    right.set_yticks(y, [label for _, label in models])
    right.set_ylim(-0.6, len(models) - 0.4)
    right.set_xlim(0.0006, 0.37)
    right.set_xlabel("Mean posterior MSE", labelpad=12)
    for name, c in (("Original", WARM), ("All three", INK)):
        right.scatter([], [], label=name, color=c, s=44)
    for ax, axis in ((left, "y"), (right, "x")):
        ax.grid(color=RULE, axis=axis)
        ax.set_axisbelow(True)
        ax.tick_params(pad=6)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.025, 1.045),
            ncol=3,
            columnspacing=1.25,
            handlelength=1.65,
            handletextpad=0.5,
            frameon=False,
            fontsize=10.5,
        )
    finish(
        fig,
        "sensor_calibration.png",
        "All three refits the exponent, amplitude and transition rate. Joint estimates the whole sensor by likelihood. Both error axes are logarithmic.",
    )


def frequency():
    rows = read(OUT / "frequency_replication/intervals.csv")
    scores = {
        (r["design"], r["model"], int(r["law"])): float(r["mean"]) * 1e6
        for r in rows
        if r["metric"] == "mse" and r["n"] == "period"
    }
    assert len(scores) == 168
    fig = page(
        "One extra interval reveals two frequencies and conceals a third",
        "Keep 786,432 labels per design. Move the last third to new durations and fit the frequency using short records.",
        h=7.05,
    )
    left = fig.add_axes([0.082, 0.224, 0.362, 0.441])
    right = fig.add_axes([0.596, 0.224, 0.369, 0.441])
    left.set_title("Information in one additional label", loc="left", fontsize=14, pad=52)
    right.set_title("Error at 12 unseen lengths", loc="left", fontsize=14, pad=52)
    z = np.linspace(0, 1, 1201)
    s = 0.4 * 2**z
    w = np.arctanh(s) / s - 1
    for j, c, style in ((1, ACCENT, "-"), (2, INK, "--"), (3, WARM, "-.")):
        v = w * np.sin(np.pi * j * z) ** 2
        left.plot(z, v, lw=2.25, ls=style, color=c, label=f"Mode {j}")
        left.scatter(2 / 3, v[800], s=62, edgecolors="white", color=c, zorder=4)
    left.axvline(2 / 3, color=MUTED, ls=":", lw=1.4)
    left.set_xticks([0, 1 / 3, 1 / 2, 2 / 3, 1], ["0", "1/3", "1/2", "2/3", "1"])
    left.set_ylim(-0.011, 0.29)
    left.set_xlim(0, 1)
    left.set_xlabel("Log duration within the training range", labelpad=11)
    left.set_ylabel("Phase average, common factor omitted", labelpad=7)
    designs = (
        ("ends", "Ends"),
        ("midpoint", "Midpoint"),
        ("third", "One third"),
        ("spread", "Spread"),
        ("upper_spread", "Upper spread"),
        ("golden", "Golden"),
        ("two_thirds", "Two thirds"),
    )
    y = np.arange(7)[::-1]
    right.axhspan(-0.48, 0.48, color="#E7F5F2")
    for k, (d, _) in zip(y, designs, strict=True):
        a = (scores[d, "either", 1] + scores[d, "either", 2]) / 2
        b = scores[d, "all", 3]
        right.plot([a, b], [k, k], lw=2.4, color=RULE)
        right.scatter(a, k, color=ACCENT, marker="o", s=72, edgecolors="white", zorder=4)
        right.scatter(b, k, color=WARM, marker="D", s=39, zorder=4)
    right.scatter([], [], color=ACCENT, label="Modes 1 and 2", s=51)
    right.scatter([], [], color=WARM, label="Mode 3", marker="D", s=36)
    right.set_yticks(y, [k for _, k in designs])
    right.get_yticklabels()[-1].set_weight("bold")
    right.set_ylim(-0.57, 6.57)
    right.set_xlim(0, 51)
    right.set_xlabel("Terminal posterior MSE × 1,000,000", labelpad=11)
    for ax, axis in ((left, "y"), (right, "x")):
        ax.set_axisbelow(True)
        ax.tick_params(pad=5)
        ax.grid(axis=axis, color=RULE)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.028, 1.044),
            frameon=False,
            ncol=3,
            columnspacing=1.45,
            handlelength=1.8,
            handletextpad=0.5,
            fontsize=10.5,
        )
    finish(
        fig,
        "frequency.png",
        "128 independent systems. Teal averages two equally likely modes with a two-mode selector. Orange gives the selector access to all three modes.",
    )


def flow_rates():
    opt = read(OUT / "flow_rates/optimal.csv")
    table = {
        (r["objective"], r["design"], int(r["n"])): float(r[r["objective"]])
        for r in opt
        if int(r["s"]) == 2
    }
    sizes = sorted({int(r["n"]) for r in opt})
    assert len(sizes) == 24 and len(table) == 480
    fig = page(
        "A schedule for velocity can cost accuracy on unseen positions",
        "Calculated worst-case risk for a fitted Fourier series with two bounded derivatives in mean square. Each curve uses its best cutoff.",
        h=7.15,
    )
    for j, (metric, title) in enumerate(
        (("state", "Transition at a shorter duration"), ("velocity", "Instantaneous velocity"))
    ):
        ax = fig.add_axes([0.078 + 0.48 * j, 0.216, 0.393, 0.446])
        ax.set_title(title, loc="left", fontsize=14, pad=56)
        for d, label, c, ls, marker in (
            ("velocity_1", "1 for velocity", WARM, "-", "o"),
            ("state_1", "1 for states", INK, "--", "s"),
            ("state_2", "2 for states", "#76609A", ":", "^"),
            ("state_3", "3 for both", ACCENT, "-", "D"),
        ):
            v = np.array([table[metric, d, n] / table[metric, "uniform", n] for n in sizes])
            ax.plot(sizes, v, label=label, lw=2, color=c, ls=ls, marker=marker, ms=4.5, markevery=3)
        ax.axhline(1, ls="--", color=MUTED, lw=1.2, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes[::5], ["768", "24.6k", "786k", "25.2m", "805m"])
        ax.set_yscale("log")
        ticks = [0.75, 1, 2, 4, 8, 12] if j == 0 else [0.8, 0.9, 1, 1.1, 1.2, 1.3]
        ax.set_yticks(ticks, [str(k) + "×" for k in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Label budget", labelpad=12)
        ax.grid(color=RULE, axis="y")
        ax.tick_params(pad=6)
        if j == 0:
            ax.set_ylabel("Error relative to uniform spacing", labelpad=8)
        ax.legend(
            ncol=2,
            columnspacing=1.45,
            frameon=False,
            handletextpad=0.65,
            loc="lower left",
            bbox_to_anchor=(-0.022, 1.015),
            fontsize=10,
        )
    finish(
        fig,
        "flow_rates.png",
        "Intervals are longer in training than at test time. A ratio below one favors the listed design. All curves use exact risk formulas for one estimator.",
    )


def solver_rates():
    from scripts.solver_rates import BUDGETS, wave

    records = {
        (int(r["steps"]), float(r["spread"]), r["method"]): r
        for r in read(OUT / "solver_rates/scores.csv")
        if 3 * int(r["wave"]) == 4 * int(r["steps"])
    }
    assert len(records) == 20 * len(BUDGETS)
    fig = page(
        "A numerical solver can invent motion when a wave cancels",
        "One periodic wave travels with a known drift. The model fits exact long-duration data using a fixed number of midpoint steps.",
        h=7.1,
    )
    left = fig.add_axes([0.08, 0.235, 0.365, 0.441])
    right = fig.add_axes([0.59, 0.235, 0.375, 0.441])
    left.set_title("Displacement over a single interval", loc="left", fontsize=14, pad=42)
    right.set_title("Squared error at duration 0.75", loc="left", fontsize=14, pad=42)
    t = np.linspace(0, 1.25, 5001)
    y, p = wave(24, 32, t)
    m = records[24, 0.25, "midpoint"]
    pred = 1e3 * np.abs(p * float(m["coef"])) / 32**2
    assert np.isclose(pred[3000] ** 2, 1e6 * float(m["quarters_mse"])) and y[3000] == 0
    left.axvspan(1, 1.25, facecolor=RULE, alpha=0.7)
    left.plot(t, pred, color=WARM, lw=2.0, label="Fitted, 24 steps")
    left.plot(t, 1e3 * abs(y) / 32**2, color=INK, lw=1.35, label="True motion")
    left.scatter([0.75], [pred[3000]], s=50, color=WARM, edgecolor="white", zorder=5)
    left.annotate(
        "False peak at 0.75",
        (0.75, pred[3000]),
        (0.085, 24.7),
        arrowprops=dict(arrowstyle="->", color=INK),
        fontsize=11,
    )
    left.text(1.125, 17, "Training\nrange", color=MUTED, ha="center", va="center", fontsize=10.2)
    left.set_xlim(0, 1.25)
    left.set_ylim(-0.55, 32)
    left.set_xticks(np.arange(6) * 0.25, ["0", "0.25", "0.5", "0.75", "1", "1.25"])
    left.set_xlabel("Duration of one prediction", labelpad=10)
    left.set_ylabel("RMS vertical displacement × 1,000", labelpad=8)
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    for a, model, label, c, style, marker in (
        (0.25, "midpoint", "Train to 1.25", WARM, "-", "o"),
        (1.0, "midpoint", "Train to 2", INK, "--", "s"),
        (0.25, "defect", "1.25 + checks", ACCENT, "-", "D"),
    ):
        v = [float(records[k, a, model]["quarters_mse"]) for k in BUDGETS]
        right.plot(BUDGETS, v, color=c, lw=2.25, ls=style, marker=marker, ms=5.4, label=label)
    right.set_xticks(BUDGETS[::2] + (6144,), [str(k) for k in BUDGETS[::2] + (6144,)])
    right.set_yticks([1, 1e-6, 1e-12, 1e-18, 1e-24])
    right.set_ylim(1e-26, 2)
    right.set_xlabel("Midpoint steps per prediction", labelpad=10)
    right.set_ylabel("Mean squared displacement error", labelpad=7)
    for ax in (left, right):
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.015, 1.034),
            borderaxespad=0,
            frameon=False,
            ncol=3,
            fontsize=10,
            handlelength=1.6,
            columnspacing=1.3,
        )
    finish(
        fig,
        "solver_rates.png",
        "The right panel uses log scales and a wave number of 4/3 times the step count. The two checks use model outputs alone.",
    )


def orbit_comparisons():
    data = read(OUT / "orbit_replication" / "contrasts.csv")
    rows = [
        (p, d) for p in ("twins", "moving", "two") for d in ("half", "quarter", "pair", "spread")
    ]
    fig = page(
        "The solver changes how much a model gains at unseen times",
        "Each row pairs 24 newly drawn systems. Positive values favor the first method. Error bars give marginal 95% paired intervals.",
        h=7.45,
    )
    for j, (a, b, title) in enumerate(
        (
            ("learned_4", "physical_4", "Learned vs physical coordinates   ·   42 parameters"),
            ("average_4", "fourier_4", "Averaged vs ordinary midpoint   ·   162 parameters"),
        )
    ):
        ax = fig.add_axes([0.152 + 0.427 * j, 0.191, 0.393, 0.513])
        v = {(r["panel"], r["design"]): r for r in data if r["model"] == a and r["control"] == b}
        assert len(v) == len(rows)
        for x in (3.5, 7.5):
            ax.axhline(x, color=RULE, lw=0.8)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=0.6)
        for offset, key, gate, color, marker in (
            (-0.16, "", "passes", ACCENT, "o"),
            (0.16, "margin_", "larger", WARM, "s"),
        ):
            for i, pair in enumerate(rows):
                r = v[pair]
                x, lo, hi = [1000 * float(r[key + k]) for k in ("benefit", "low", "high")]
                y = i + offset
                col = color if r["qualified"] == "24" else "#94A5B3"
                ax.plot([lo, hi], [y, y], color=col, lw=1.25)
                ax.plot(
                    x, y, marker=marker, ms=5.8, mec=col, mfc=col if r[gate] == "True" else "white"
                )
        ax.set(xlim=(-9, 25), ylim=(11.65, -0.65), xticks=range(-5, 26, 5))
        ax.set_yticks(range(12), [f"{p.title()}   ·   {d.title()}" for p, d in rows], fontsize=10)
        ax.tick_params(axis="y", labelleft=j == 0)
        ax.set_title(title, loc="left", pad=11, fontsize=12)
        ax.set_xlabel("Reduction in RMSE  ×  1,000")
    fig.text(0.151, 0.095, "●   Short time", color=ACCENT, weight="bold")
    fig.text(0.325, 0.095, "■   Short time minus in-distribution gain", color=WARM, weight="bold")
    fig.text(0.656, 0.095, "Gray marks pairs with incomplete ID qualification.", color=MUTED)
    finish(
        fig,
        "orbit_comparisons.png",
        "Filled marks pass the complete decision rule, including a family adjustment over 926 tests. Both methods take four steps per interval.",
    )


def orbit_swap():
    rows = read(OUT / "orbit_replication_intervention" / "comparisons.csv")
    fig = page(
        "Training in different coordinates changes the fitted equation",
        "Transfer to a shorter interval, with 24 draws per law. Each dot compares the same test positions using a different deployment rule.",
        h=6.35,
    )
    for j, (family, title) in enumerate(
        (("moving", "One attracting circle"), ("two", "Two attracting circles"))
    ):
        values = {
            (r["model"], r["metric"]): r
            for r in rows
            if r["panel"] == family and r["design"] == "spread"
        }
        ax = fig.add_axes([0.185 + 0.40 * j, 0.225, 0.335, 0.45])
        ax.set_title(title, loc="left", pad=17)
        train = values["learned_4", "train"]
        adapt = values["learned_4", "accurate"]
        deploy = values["learned_4", "deploy_candidate"]
        swap = values["physical_4", "deploy_control"]
        assert train["candidate"] == deploy["candidate"] and train["baseline"] == swap["candidate"]
        for i, (col, name, xs) in enumerate(
            (
                (
                    WARM,
                    "Fit in physical coordinates",
                    [swap["baseline"], train["baseline"], adapt["baseline"]],
                ),
                (
                    ACCENT,
                    "Fit in learned coordinates",
                    [deploy["baseline"], train["candidate"], adapt["candidate"]],
                ),
            )
        ):
            xs = 1000 * np.array(xs, float)
            yy = np.arange(3) + (0.105 if i else -0.105)
            ax.scatter(xs, yy, s=60, c=col, marker=("D", "o")[i], label=name, zorder=2)
            for y, x in zip(yy, xs):
                ax.annotate(
                    f"{x:.2f}",
                    (x, y),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    weight="bold",
                    color=col,
                    fontsize=10,
                )
        for y in (0.5, 1.5):
            ax.axhline(y, color=RULE, lw=0.7)
        ax.set(ylim=(2.42, -0.43), xlim=(-0.35, 52), xticks=range(0, 51, 10))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=0.65)
        ax.set_yticks(
            range(3),
            ["Use physical coordinates", "Use learned coordinates", "Solve to high accuracy"],
        )
        ax.tick_params(axis="y", labelleft=j == 0, pad=10)
        ax.set_xlabel("Short-interval RMSE  ×  1,000")
        if j == 0:
            ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(1.06, -0.205), frameon=False)
    finish(
        fig,
        "orbit_swap.png",
        "Both methods learn the same 42-parameter field class from durations 1 to 2. Deployment uses four midpoint steps or adaptive DOP853.",
    )


def torus_comparisons():
    tests = read(OUT / "torus_replication/contrasts.csv")
    laws = [(f, d) for f in ("shear", "cells", "coupled", "vortices") for d in ("unit", "oblique")]
    fig = page(
        "Averaging along the drift improves short forecasts",
        "Each point averages 24 paired draws. All three solvers fit 162 coefficients independently and take four steps per interval.",
        h=6.55,
    )
    for j, (baseline, title) in enumerate(
        (
            ("fourier_4", "Learned drift vs ordinary midpoint"),
            ("average_4", "Learned drift vs fixed horizontal drift"),
        )
    ):
        ax = fig.add_axes([0.169 + 0.419 * j, 0.222, 0.393, 0.472])
        data = {
            (r["panel"], r["design"]): r
            for r in tests
            if r["model"] == "mean_4" and r["control"] == baseline
        }
        assert len(data) == 8 and all(r["qualified"] == "24" for r in data.values())
        ax.grid(axis="x", color=RULE, lw=0.65)
        ax.set_axisbelow(True)
        for pos in (1.5, 3.5, 5.5):
            ax.axhline(pos, color=RULE, lw=0.8)
        ax.axvline(0, color=MUTED, lw=1)
        for i, k in enumerate(laws):
            r = data[k]
            for off, key, c, sym, passed in (
                (-0.16, "", ACCENT, "o", r["direction"] != "0"),
                (0.16, "margin_", WARM, "s", r["both"] == "True"),
            ):
                v, lo, hi = [float(r[key + col]) * 1e3 for col in ("benefit", "low", "high")]
                ax.plot([lo, hi], [i + off] * 2, color=c, lw=1.5)
                ax.plot(v, i + off, ms=6, marker=sym, mec=c, mfc=c if passed else "white", mew=1.2)
        ax.set_yticks(range(8), [f"{a.title()}   ·   {b.title()}" for a, b in laws], fontsize=10)
        ax.tick_params(axis="y", labelleft=j == 0)
        ax.set(ylim=(7.64, -0.64), xlim=((-0.4, 8.6), (-1.8, 4.35))[j])
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.set_xlabel("Reduction in RMSE  ×  1,000")
    fig.text(0.169, 0.11, "●   Gain on short intervals", color=ACCENT, weight="bold")
    fig.text(
        0.448,
        0.11,
        "■   Gain on short intervals minus gain on familiar intervals",
        color=WARM,
        weight="bold",
    )
    finish(
        fig,
        "torus_comparisons.png",
        "Positive values favor the learned drift. Bars show marginal 95% paired intervals. Filled marks pass the joint rule across 1,440 tests.",
    )


def broad_comparisons():
    summary = read(OUT / "broad_evaluation/summaries.csv")
    values = {
        (r["model"], r["scheme"], int(r["record"])): float(r["rmse"])
        for r in summary
        if r["group"] == "fast"
    }
    assert len(values) == 33 * 6 * 5
    fig = page(
        "Order matters on fast, measured rotations",
        "Each forecast predicts one optical projection. Training used 390 slow movements of 0.896 s and one scalar per movement.",
        h=6.55,
    )
    ax = fig.add_axes([0.17, 0.211, 0.329, 0.465])
    ax.set_title("Short windows  ·  0.224 s", loc="left", pad=15, fontsize=14)
    methods = [
        ("liquid", "Liquid"),
        ("gru", "GRU"),
        ("stay", "No motion"),
        ("unit_reverse", "Reversed order"),
        ("unit_mean", "One mean"),
        ("ls_zero", "Fit from zero"),
        ("unit", "Ordered"),
        ("unit_fixed", "Order + correction"),
    ]
    for i, (m, _) in enumerate(methods):
        c = INK if i < 2 else (WARM if i <= 4 else ACCENT)
        y = np.full(4, i)
        x = [values[m, "short", j] for j in range(6, 10)]
        ax.plot([min(x), max(x)], [i, i], c=RULE, lw=2)
        ax.scatter(x, y, s=26, fc="white", ec=c, zorder=3)
        ax.scatter(values[m, "short", 0], i, s=49, c=c, marker="D", zorder=4)
    ax.set_yticks(range(len(methods)), [k for _, k in methods])
    ax.set(xscale="log", xlim=(0.007, 0.73), ylim=(7.7, -0.7))
    ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.tick_params(which="minor", bottom=False)
    ax.set_xlabel("Endpoint RMSE   ·   log scale", labelpad=7)
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    ax.text(
        0,
        1.145,
        "○   Individual recording      ◆   Pooled windows",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
    )
    ax = fig.add_axes([0.59, 0.211, 0.37, 0.465])
    ax.set_title("Same 485 windows  ·  0.896 s", loc="left", pad=15, fontsize=14)
    series = ["coarse", "id", "repeat", "fine"]
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE)
    for m, label, c, marker, offset in (
        ("unit", "Ordered", INK, "o", -0.055),
        ("unit_fixed", "Order + correction", ACCENT, "s", 0.055),
    ):
        y = np.array([values[m, k, 0] for k in series])
        ax.plot(np.arange(4) + offset, y, lw=1.8, c=c, marker=marker, ms=6, label=label)
    ax.axhline(
        values["unit_full", "id", 0], ls=(0, (3, 2)), color=WARM, lw=1.5, label="Raw samples"
    )
    ax.set_xticks(range(4), ["4 means", "16 means", "16 repeated\n4 times", "64 means"])
    ax.set(ylabel="Pooled endpoint RMSE", ylim=(0.012, 0.125), xlim=(-0.34, 3.25))
    ax.set_yticks([0.02, 0.04, 0.06, 0.08, 0.1, 0.12])
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.annotate(
        "Repeating keeps the original order\nbut adds no new measurements.",
        xy=(1.92, 0.0245),
        xytext=(0.78, 0.052),
        arrowprops=dict(arrowstyle="->", color=MUTED),
        color=MUTED,
        fontsize=10,
    )
    finish(
        fig,
        "broad_comparisons.png",
        "BROAD trials 06–09, one device. Means over 24 fits for Liquid and GRU. Raw integration uses additional samples. Lower is better.",
    )


def motion_storage():
    table = read(OUT / "broad_smooth/summary.csv")
    fast = {
        (r["method"], int(r["width"])): float(r["vector"])
        for r in table
        if r["group"] == "fast" and r["query"] == "affine"
    }
    fig = page(
        "What to keep when calibration comes later",
        "The same fast movements, four recordings and 64 new changes of scale, alignment and offset. Each block stores nine numbers.",
        h=6.55,
    )
    left = fig.add_axes([0.089, 0.212, 0.386, 0.459])
    sizes = np.array([8, 16, 32, 64, 128, 256])
    left.set(yscale="log", xlim=(-0.21, 5.21), ylim=(1.1e-6, 1.3))
    left.set_xticks(range(6), [str(int(n * 3.5)) for n in sizes])
    left.set_yticks([1e-6, 1e-4, 1e-2, 1], ["0.000001", "0.0001", "0.01", "1"])
    left.set_xlabel("Block duration in milliseconds", labelpad=8)
    left.set_ylabel("Mean vector RMSE", labelpad=6)
    left.set_title("Changing the block length", loc="left", pad=14, fontsize=14)
    left.axvline(3, lw=1.3, color=MUTED, ls=(0, (2, 3)))
    left.grid(axis="y", color=RULE)
    left.set_axisbelow(True)
    curves = [
        ("thirds", INK, "s", "Three means"),
        ("moment", WARM, "^", "Second-order log"),
        ("quad", "#8264a5", "D", "Quadratic"),
        ("line_anchor", ACCENT, "o", "Line with correction"),
    ]
    for m, c, marker, label in curves:
        left.plot(
            range(6), [fast[m, n] for n in sizes], color=c, lw=2, ms=6, marker=marker, label=label
        )
    left.legend(frameon=False, fontsize=9.3, loc="upper left")
    right = fig.add_axes([0.638, 0.212, 0.321, 0.459])
    right.set_title("224 ms with finer integration", loc="left", pad=14, fontsize=14)
    pooled = read(OUT / "broad_smooth/pooled.csv")
    refined = read(OUT / "storage_accuracy/scores.csv")
    for i, (m, c, _, label) in enumerate(curves):
        if i < 2:
            sample = [
                float(r["vector"])
                for r in pooled
                if r["group"] == "fast"
                and r["query"] == "affine"
                and r["method"] == m
                and r["width"] == "64"
            ]
        else:
            sample = [
                float(r["vector"])
                for r in refined
                if r["record"] == "0"
                and r["query"] == "affine"
                and r["method"] == m
                and r["refinement"] == "8"
            ]
        assert len(sample) == 64
        right.scatter(sample, i + 0.17 * np.sin(np.arange(64) * 2.4), s=15, fc=c, lw=0, alpha=0.35)
        right.scatter(np.mean(sample), i, marker="D", s=68, fc=c, ec="white", lw=1, zorder=4)
    right.set(ylim=(3.52, -0.52), xlim=(0, 0.128))
    right.set_yticks(range(len(curves)), [v[-1] for v in curves], fontsize=10)
    right.set_xlabel("Vector RMSE on the 485 windows", labelpad=8)
    right.set_xticks([0, 0.03, 0.06, 0.09, 0.12])
    right.grid(axis="x", color=RULE)
    right.set_axisbelow(True)
    right.text(
        0.49,
        0.2,
        "Each dot is one calibration.\nDiamonds show means.",
        color=MUTED,
        fontsize=10,
        transform=right.transAxes,
    )
    finish(
        fig,
        "motion_storage.png",
        "Error against a full-rate gyro product under the requested calibration. Both panels reuse BROAD trials 06–09. Lower is better.",
    )


def torus_deployment():
    p = OUT / "torus_replication_intervention"
    d = {(r["model"], r["deploy"]): r for r in read(p / "deployment.csv") if r["task"] == "all"}
    fitted = {r["model"]: r for r in read(p / "means.csv") if r["task"] == "all"}
    keys = ("fourier_4", "average_4", "mean_4", "mean_8")
    labels = ["Midpoint 4", "Fixed 4", "Mean 4", "Mean 8"]
    fig = page(
        "Changing the solver after fitting can increase error",
        "Same 162 coefficients per model, optimized separately. Each cell averages short-interval RMSE over 192 fits, multiplied by 1,000.",
        h=6.75,
    )
    left = fig.add_axes([0.133, 0.226, 0.399, 0.432])
    arr = (
        np.array(
            [
                [float(d[k, c]["short"]) for c in keys] + [float(fitted[k]["adaptive_short"])]
                for k in keys
            ]
        )
        * 1000
    )
    left.set_title("Solver used for prediction", loc="left", fontsize=13, pad=14)
    left.set_xticks(range(5), labels + ["Adaptive"], fontsize=10)
    left.set_yticks(range(4), labels, fontsize=10)
    left.set_ylabel("Solver used for fitting", labelpad=10)
    left.imshow(arr, aspect="auto", cmap="YlGnBu", vmin=0, vmax=8)
    for i in range(4):
        assert fitted[keys[i]]["qualified"] == "192"
        for j in range(5):
            v = arr[i, j]
            left.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > 4.5 else INK,
                weight="bold" if i == j else "normal",
                fontsize=12,
            )
        left.add_patch(
            plt.Rectangle((i - 0.477, i - 0.477), 0.954, 0.954, fill=False, edgecolor=WARM, lw=2)
        )
    right = fig.add_axes([0.63, 0.226, 0.328, 0.432])
    right.set_title("Same fit, longer journeys", loc="left", pad=14, fontsize=13)
    for m, name, c, s in (
        ("fourier_4", "Midpoint 4", WARM, "s"),
        ("mean_4", "Mean 4", INK, "^"),
        ("mean_8", "Mean 8", ACCENT, "o"),
    ):
        values = [float(fitted[m][f"path_far_{n}"]) for n in (1, 4, 16, 64)]
        right.plot(range(4), values, marker=s, lw=2, c=c, label=name)
    right.set(yscale="log", xlim=(-0.12, 3.12), ylim=(0.003, 0.6))
    right.set_yticks(
        [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], [".005", ".01", ".02", ".05", ".1", ".2", ".5"]
    )
    right.tick_params(which="minor", left=False)
    right.set_xticks(range(4), [1, 4, 16, 64])
    right.grid(axis="y", color=RULE)
    right.set_axisbelow(True)
    right.set_ylabel("Final RMSE at time 7 to 9")
    right.legend(frameon=False, fontsize=10)
    right.set_xlabel("Number of intervals per journey", labelpad=9)
    fig.text(
        0.133, 0.132, "Outlined cells keep the solver used during fitting.", color=WARM, fontsize=11
    )
    finish(
        fig,
        "torus_deployment.png",
        "Fixed and Mean integrate waves along the fixed horizontal or fitted drift. The right panel retains each model’s original solver.",
    )


def endpoint_cancellation():
    root = OUT / "endpoint_noise_replication"
    horizons = np.array([1 / 1024, 1 / 128, 1 / 32, 1 / 8, 1 / 4, 1 / 2])
    systems = [
        ("smooth", ACCENT, "o", "Smooth"),
        ("small", INK, "s", "Small"),
        ("large", WARM, "^", "Large"),
    ]
    tests = {
        (r["field"], r["method"], r["control"], int(r["q"])): r
        for r in read(root / "contrasts.csv")
    }
    fig = page(
        "Reusing measurements cancels noise at very short times",
        "All training durations lie between 1 and 2. The panels show geometric mean ratios of squared errors across 32 independent draws.",
        h=6.55,
    )
    for col, (a, b, title, label) in enumerate(
        (
            (
                "half",
                "split",
                "The same half-sample for both estimates",
                "Separate halves / same half",
            ),
            (
                "shared",
                "drift",
                "Using all records to model a varying velocity",
                "Constant drift / shared estimate",
            ),
        )
    ):
        ax = fig.add_axes([0.093 + col * 0.482, 0.232, 0.382, 0.438])
        ax.set_title(title, loc="left", pad=15, fontsize=13)
        ax.set(xscale="log", yscale="log", xlim=(1 / 1400, 0.67))
        ax.set_xticks(horizons, ["1/1024", "1/128", "1/32", "1/8", "1/4", "1/2"])
        ax.set_xlabel("Duration requested", labelpad=6)
        ax.set_ylabel(label)
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.7)
        ax.axhline(1, lw=1.2, ls=(0, (3, 2)), color=MUTED)
        if col:
            ax.set_ylim(0.02, 88)
            ax.set_yticks(
                [0.03, 0.1, 0.3, 1, 3, 10, 30], ["0.03", "0.1", "0.3", "1", "3", "10", "30"]
            )
        else:
            ax.set_ylim(0.22, 110000)
            ax.set_yticks(
                [1, 10, 100, 1000, 10000, 100000], ["1", "10", "100", "1,000", "10,000", "100,000"]
            )
        for i, (field, c, s, tag) in enumerate(systems):
            values = []
            for seed in range(47501, 47533):
                d = {
                    (r["n"], r["noise"], int(r["q"]), r["method"]): float(r["mse"])
                    for r in read(root / str(seed) / "scores.csv")
                    if r["field"] == field and r["method"] in (a, b)
                }
                assert len(d) == 112
                values.append(
                    [
                        np.mean(
                            [
                                np.log(d[n, x, k, b] / d[n, x, k, a])
                                for n, x, k, m in d
                                if m == a and k == j
                            ]
                        )
                        for j in range(6)
                    ]
                )
            v = np.exp(np.mean(values, axis=0))
            for q in (0, 5):
                r = tests[field, a, b, q]
                assert np.isclose(float(r["ratio"]), v[q], rtol=1e-12)
                ax.plot(
                    [horizons[q]] * 2,
                    [float(r["ratio_low"]), float(r["ratio_high"])],
                    color=c,
                    lw=1.5,
                )
            ax.plot(
                horizons, v, marker=s, mfc="white", mec=c, ms=6, mew=1.6, color=c, lw=2, label=tag
            )
        if not col:
            ax.legend(
                frameon=False,
                ncol=3,
                fontsize=10,
                loc="upper right",
                columnspacing=1.3,
                handlelength=1.7,
            )
    finish(
        fig,
        "endpoint_cancellation.png",
        "Above one favors the shared estimate. Marginal 95% intervals at the two endpoints are often smaller than the symbols. Other times are descriptive.",
    )


def endpoint_physics():
    means = read(OUT / "endpoint_replication/means.csv")
    y = {(r["panel"], r["method"]): float(r["short"]) for r in means}
    fig = page(
        "A more precise fit can make a worse short forecast",
        "All labels are at least one time unit away. Each point is a mean over 24 draws. The right panel uses dynamics outside the fitted basis.",
        h=6.55,
    )
    lines = [
        ("sample", INK, "s", "Empirical correction"),
        ("project", ACCENT, "o", "Projected correction"),
        ("line", "#8264a5", "^", "Linearized at drift"),
        ("gn_weak", WARM, "D", "Gauss–Newton"),
    ]
    for i, (group, title) in enumerate(
        [
            ("realizable", "Six systems inside the frequency limit"),
            ("misspecified", "Two vortex systems outside it"),
        ]
    ):
        ax = fig.add_axes([0.104 + i * 0.469, 0.244, 0.377, 0.443])
        ax.set_title(title, loc="left", fontsize=13, pad=14)
        ax.set(xlim=(-0.12, 4.12), ylim=((7e-10, 4.5e-5), (1.25, 1.705))[i], xticks=range(5))
        ax.set_xlabel("Number of updates", labelpad=6)
        if not i:
            ax.set_yscale("log")
            ax.set_yticks([1e-9, 1e-8, 1e-7, 1e-6, 1e-5])
            ax.set_ylabel("Short RMSE")
        else:
            ax.set_ylabel("Short RMSE   ×   1,000")
            ax.set_yticks([1.3, 1.4, 1.5, 1.6, 1.7])
        ax.grid(axis="y", lw=0.75, color=RULE)
        ax.set_axisbelow(True)
        for key, c, s, text in lines:
            vals = [y[group, "weak"]] + [y[group, key + "-" + str(k)] for k in range(1, 5)]
            ax.plot(
                range(5),
                np.array(vals) * [1, 1000][i],
                color=c,
                lw=2,
                marker=s,
                ms=6,
                mec="white",
                mew=0.6,
                label=text,
            )
        if i:
            ax.legend(
                frameon=False,
                ncol=4,
                loc="lower center",
                bbox_to_anchor=(-0.19, -0.36),
                fontsize=10.2,
                columnspacing=2.2,
            )
    finish(
        fig,
        "endpoint_physics.png",
        "Lower is better. The left scale is logarithmic. Each method starts from the same 162 coefficients. Gauss–Newton uses a smaller sample.",
    )


def endpoint_validation():
    source = read(OUT / "endpoint_select_replication/means.csv") + read(
        OUT / "endpoint_tournament/means.csv"
    )
    values = {
        (r["field"], r["rule"], int(r["factor"]), int(r["m"])): float(r["regret"])
        for r in source
        if r["q"] == "fixed"
    }
    fig = page(
        "Can long observations pick a short forecast?",
        "Ten candidates, six fixed query times and 32 fresh draws. A ratio of one matches the best candidate chosen with access to the answer.",
        h=6.6,
    )
    sizes = [128, 512, 2048, 8192, 32768]
    left = fig.add_axes([0.078, 0.23, 0.401, 0.453])
    left.set_title("Cost of a small validation sample", loc="left", fontsize=13, pad=12)
    series = [
        ("plug", 4, INK, "s", "Fourier score"),
        ("mean", 0, ACCENT, "o", "Pairwise comparison"),
        ("prior", 0, WARM, "^", "Prior choice"),
    ]
    left.set(yscale="log", xlim=(-0.15, 4.15), ylim=(0.96, 45))
    left.set_xticks(range(5), [f"{n:,}" for n in sizes])
    left.set_yticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    left.minorticks_off()
    left.set_ylabel("MSE / best available MSE")
    left.set_xlabel("Additional long transitions", labelpad=6)
    left.grid(axis="y", color=RULE, lw=0.8)
    left.set_axisbelow(True)
    for a, g, c, s, title in series:
        left.plot(
            range(5),
            [values["all", a, g, n if a != "prior" else 0] for n in sizes],
            color=c,
            marker=s,
            label=title,
            ms=6,
            lw=2,
        )
    left.legend(frameon=False, loc="upper right", fontsize=10)
    right = fig.add_axes([0.642, 0.23, 0.322, 0.453])
    right.set_title("With 32,768 validation records", loc="left", fontsize=13, pad=12)
    right.set(xlim=(0.98, 2.72), ylim=(-0.53, 2.53))
    right.grid(axis="x", color=RULE, lw=0.8)
    right.set_axisbelow(True)
    for i, f in enumerate(("large", "small", "smooth")):
        for j, (a, g, c, s, _) in enumerate(series):
            right.scatter(
                values[f, a, g, 32768 if a != "prior" else 0],
                i + 0.184 * (1 - j),
                marker=s,
                s=54,
                color=c,
            )
    right.set_xticks([1, 1.4, 1.8, 2.2, 2.6])
    right.set_yticks(range(3), ["Large", "Small", "Smooth"])
    right.set_xlabel("MSE / best available MSE", labelpad=6)
    finish(
        fig,
        "endpoint_validation.png",
        "Ratios are geometric means. The prior uses earlier results at each size, noise level and time. Training budgets range from 1,024 to 524,288.",
    )


def hidden_turns():
    rows = read(OUT / "turn_replication_scores/means.csv")
    lookup = {(r["family"], r["order"], r["timing"], r["model"], r["split"]): r for r in rows}
    assert len(lookup) == 2484
    families = ("rigid", "twist", "decay")
    fig = page(
        "Two changes to training reveal different parts of the motion",
        "A sensor reads one coordinate. Each comparison covers 24 independent draws with four possible motions per draw.",
        h=6.75,
    )
    left = fig.add_axes([0.14, 0.25, 0.365, 0.414])
    left.set_title("Uncertainty that remains at short times", loc="left", pad=17, fontsize=13)
    designs = (("hidden", "grid"), ("shown", "grid"), ("hidden", "stagger"), ("shown", "stagger"))
    labels = ["Hidden · Grid", "Shown · Grid", "Hidden · Stagger", "Shown · Stagger"]
    left.set_yticks(range(4), labels, fontsize=10)
    left.set(xlim=(0, 0.224), ylim=(3.58, -0.6))
    left.set_xlabel("Mean squared error floor", labelpad=7)
    left.set_axisbelow(True)
    left.grid(axis="x", color=RULE)
    starts = np.zeros(4)
    for k, mask, c, tag in (
        ("winding", [1, 1, 0, 0], INK, "Extra turn"),
        ("sign", [1, 0, 1, 0], ACCENT, "Direction"),
        ("interaction", [1, 1, 1, 0], WARM, "Both"),
    ):
        values = (
            np.array(
                [
                    np.mean([float(lookup[f, o, t, "oracle", "short"][k]) for f in families])
                    for o, t in designs
                ]
            )
            * mask
        )
        left.barh(range(4), values, left=starts, height=0.48, label=tag, color=c)
        starts += values
    for i, (o, t) in enumerate(designs):
        floor = np.mean([float(lookup[f, o, t, "oracle", "short"]["floor"]) for f in families])
        assert np.isclose(starts[i], floor, atol=1e-14)
        left.text(starts[i] + 0.004, i, f"{floor:.3f}", va="center", fontsize=10)
    left.legend(
        ncol=3,
        frameon=False,
        fontsize=9.2,
        loc="upper left",
        bbox_to_anchor=(-0.027, -0.215),
        columnspacing=1.3,
        handlelength=1.3,
    )
    right = fig.add_axes([0.662, 0.25, 0.291, 0.414])
    right.set_title("Shown order and staggered times", loc="left", pad=17, fontsize=13)
    methods = (
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("liquid", "Liquid"),
        ("linear", "Linear"),
        ("both", "Feedback"),
        ("regression", "Regression"),
    )
    right.set(xlim=(-0.026, 0.567), ylim=(5.62, -0.64))
    right.set_yticks(range(6), [label for _, label in methods], fontsize=10)
    right.set_xlabel("Mean RMSE", labelpad=7)
    right.set_axisbelow(True)
    right.grid(axis="x", color=RULE)
    right.axhline(2.5, color=RULE)
    for i, (m, _) in enumerate(methods):
        x = []
        for split in ("id", "short"):
            r = [lookup[f, "shown", "stagger", m, split] for f in families]
            assert all(z["qualified"] == "24" and z["diagnostic_worlds"] == "0" for z in r)
            x.append(np.mean([float(z["rmse"]) for z in r]))
        right.plot(x, [i] * 2, color=RULE, lw=3)
        for j, (c, label) in enumerate(((MUTED, "Training conditions"), (WARM, "Short intervals"))):
            right.plot(
                x[j],
                i,
                marker=("s", "o")[j],
                mfc=("white", c)[j],
                ms=(7, 6)[j],
                mec=c,
                mew=1.3,
                label=label if i == 0 else None,
            )
    right.legend(
        frameon=False,
        ncol=2,
        fontsize=9.2,
        loc="upper left",
        bbox_to_anchor=(-0.07, -0.215),
        columnspacing=1.1,
        handlelength=1.4,
    )
    finish(
        fig,
        "hidden_turns.png",
        "Averages across three laws. The floor only covers two unknown signs. The lower three models on the right receive the equations and axes.",
    )


def endpoint_budget():
    rows = read(OUT / "endpoint_budget_replication/means.csv")
    means = {(r["panel"], r["method"]): r for r in rows if not r["total"]}
    methods = (
        ("guard", ACCENT, "o", "Guarded comparison"),
        ("direct", "#8264a5", "D", "Direct comparison"),
        ("roll", INK, "s", "Roll forward"),
        ("narrow", WARM, "^", "Fixed narrow fit"),
    )
    laws = ["equilibrium", "mixture", "ripple", "large", "small", "smooth"]
    fig = page(
        "The metric changes which forecast looks best",
        "All methods receive the same number of late observations. Three selectors refit on the full sample. Lower values are better in both panels.",
        h=6.7,
    )
    for i, (key, title, label, lim) in enumerate(
        (
            (
                "regret",
                "Relative to the best fitted candidate",
                "Geometric mean MSE ratio",
                (0.89, 9.8),
            ),
            ("mse", "Absolute prediction error", "Mean squared error   ×   1,000,000", (0.14, 560)),
        )
    ):
        ax = fig.add_axes([0.136 + 0.443 * i, 0.24, 0.38, 0.457])
        ax.set(xscale="log", ylim=(-0.56, 5.56), xlim=lim)
        ax.set_yticks(range(6), [f.title() for f in laws])
        ax.tick_params(axis="y", labelleft=i == 0)
        ax.set_title(title, loc="left", pad=13, fontsize=13)
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.minorticks_off()
        ax.set_xlabel(label, labelpad=5)
        ticks = [1, 1.5, 2, 3, 4, 6, 8] if not i else [0.2, 1, 5, 20, 100, 500]
        ax.set_xticks(ticks, [str(n) for n in ticks])
        for ix, law in enumerate(laws):
            if ix == 3:
                ax.axhline(2.5, color=RULE, lw=1.2)
            for j, (m, c, s, tag) in enumerate(methods):
                r = means[law, m]
                x = float(r[key]) * (1e6 if i else 1)
                assert r["n"] == "864" and lim[0] < x < lim[1]
                ax.plot(
                    x,
                    ix + 0.163 * (1.5 - j),
                    color=c,
                    marker=s,
                    ms=6.2,
                    label=tag if ix == 0 else None,
                )
        if i:
            ax.legend(
                frameon=False,
                fontsize=10.5,
                bbox_to_anchor=(-0.133, -0.235),
                ncol=4,
                loc="upper center",
                columnspacing=1.7,
                handlelength=1,
            )
    finish(
        fig,
        "endpoint_budget.png",
        "Each law contributes 864 decisions from 48 independent draws. The three laws below the horizontal line were added for the budget study.",
    )


def readout_noisy():
    rows = read(OUT / "readout_noisy_replication/means.csv")
    styles = ((0.5, WARM, "o", "1/2"), (0.125, INK, "s", "1/8"), (1 / 32, ACCENT, "^", "1/32"))
    counts = (4, 16, 64, 256, 1024, 2048)
    fig = page(
        "A few changes can reveal the direction. Speed takes longer.",
        "One sensor reading per motion, 8,192 total. A second command near the end of a record makes the hidden speed visible.",
        h=6.8,
    )
    for i, (flag, title) in enumerate(
        (("True", "Two possible velocities"), ("False", "A continuous range of velocities"))
    ):
        ax = fig.add_axes([0.091 + 0.46 * i, 0.233, 0.399, 0.43])
        data = {
            (int(r["count"]), float(r["duration"])): float(r["mse"])
            for r in rows
            if r["model"] == "profile"
            and r["binary"] == flag
            and float(r["rho"]) == 0
            and int(r["n"]) == 96
        }
        assert len(data) == 19
        ax.set(xscale="log", yscale="log", xlim=(3.2, 2610), ylim=(0.000081, 0.44))
        ax.minorticks_off()
        ax.grid(axis="y", color=RULE)
        ax.set_title(title, loc="left", pad=13, fontsize=13)
        ax.set_xticks(counts, ("4", "16", "64", "256", "1,024", "2,048"))
        ax.set_yticks([0.0001, 0.001, 0.01, 0.1], (".0001", ".001", ".01", ".1"))
        ax.set_axisbelow(True)
        ax.set_xlabel("Records with a switch", labelpad=6)
        if not i:
            ax.set_ylabel("Mean squared error on new switches", labelpad=7)
        ax.axhline(data[0, 0.0], lw=1.25, ls="--", color=MUTED, label="Unchanged")
        for b, color, marker, tag in styles:
            v = [data[j, b] for j in counts]
            assert all(0.000081 < z < 0.44 for z in v)
            ax.plot(counts, v, color=color, marker=marker, lw=1.9, ms=5.5, label=tag)
            x = int(1 / b**2)
            ax.scatter(
                [x], [data[x, b]], s=144, facecolors="none", edgecolors=color, lw=1.3, zorder=4
            )
        if not i:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.49, 1.08),
                ncol=4,
                frameon=False,
                fontsize=10.5,
                columnspacing=1.25,
                handlelength=2,
            )
    fig.text(0.091, 0.724, "Duration of the second command", fontsize=11, color=MUTED)
    finish(
        fig,
        "readout_noisy.png",
        "96 paired draws. Rings mark equal count × duration². The two continuous-speed comparisons against four long changes passed the adjusted tests.",
    )


def readout_switch():
    scores = read(OUT / "readout_replication_checks/scores.csv")
    panels = ("slow", "linear", "cross", "ripple", "full", "weak", "blind")
    models = (
        "swiglu",
        "gru",
        "liquid",
        "cfc",
        "affine",
        "delta",
        "spiral",
        "shear",
        "translation",
        "left",
        "parallel",
        "tangent",
    )
    fig = page(
        "All twelve Transformers lose to zero on six of seven switch tests",
        "Each dot shows one architecture and draw. Switch reuses the starts and durations from the in-distribution test.",
        h=6.7,
    )
    ax = fig.add_axes([0.087, 0.211, 0.577, 0.477])
    ax.set(ylim=(-0.07, 2.2), xlim=(-0.53, 6.53), ylabel="RMSE divided by zero predictor RMSE")
    ax.set_xticks(range(7), [p.title() for p in panels])
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.grid(axis="y", color=RULE, lw=0.85)
    ax.axhline(1, lw=1.3, ls="--", color=INK)
    for j, p in enumerate(panels):
        group = [r for r in scores if r["model"] in models and r["panel"] == p]
        assert len(group) == 288 and all(r["id_ok"] == "True" for r in group)
        for k, offset, c in (("id", -0.17, ACCENT), ("switch", 0.17, WARM)):
            v = np.array([float(r[k]) / float(r["zero_" + k]) for r in group])
            assert v.max() < 2.2 and ((v > 1) == (k == "switch" and j > 0)).all()
            dx = (np.arange(len(v)) * 139 % len(v)) / len(v) - 0.5
            ax.scatter(j + offset + 0.235 * dx, v, color=c, s=5, alpha=0.24, lw=0, zorder=3)
            ax.hlines(v.mean(), j + offset - 0.13, j + offset + 0.13, lw=2, color=INK, zorder=4)
    ax.set_title("Same command", color=ACCENT, loc="left", pad=12, fontsize=12)
    ax.text(
        0.22,
        1.055,
        "Switch halfway",
        transform=ax.transAxes,
        color=WARM,
        fontsize=12,
        weight="bold",
    )
    ax.text(0.455, 1.055, "Dark bars show means", transform=ax.transAxes, color=MUTED)
    bx = fig.add_axes([0.736, 0.211, 0.222, 0.477])
    bx.set_title("Blind sensor", pad=12, fontsize=12, loc="left")
    bx.set(xlim=(0, 1.22), ylim=(-0.5, 3.5))
    bx.set_yticks([])
    bx.set_xticks([0, 0.3, 0.6, 0.9, 1.2])
    bx.set_xlabel("Switch RMSE", labelpad=6)
    blind = [r for r in scores if r["panel"] == "blind"]
    for i, (tag, names, color, key) in enumerate(
        (
            ("Sign ambiguity floor", ("discover",), MUTED, "floor_switch"),
            ("18-parameter fit", ("shear2",), ACCENT, "switch"),
            ("Recovered motion", ("discover",), INK, "switch"),
            ("Transformers", models, WARM, "switch"),
        )
    ):
        v = np.mean([float(r[key]) for r in blind if r["model"] in names])
        bx.barh(i - 0.14, v, height=0.26, color=color)
        bx.text(0, i + 0.12, tag, fontsize=11.5, va="bottom")
        bx.text(
            v + 0.026, i - 0.14, f"{v:.3f}", va="center", color=color, fontsize=11, weight="bold"
        )
    finish(
        fig,
        "readout_switch.png",
        "24 paired draws per panel. A ratio above one means predicting zero did better. The blind sensor hides the sign of a velocity during training.",
    )


def readout_uncertainty():
    rows = read(OUT / "readout_paths/means.csv")
    measures = {(r["split"], r["method"]): r for r in rows}
    rates = [r for r in read(OUT / "readout_decoder/means.csv") if r["split"] == "chain"]
    splits = ("switch", "mixed", "fine", "compose", "chain")
    fig = page(
        "A hidden speed stays fixed through every command",
        "A blind sensor never reveals one speed during training. Averaging possible trajectories respects the uncertainty left at test time.",
        h=6.7,
    )
    ax = fig.add_axes([0.083, 0.21, 0.416, 0.46])
    ax.set_title("Forecasts against both hidden directions", loc="left", pad=12, fontsize=12)
    ax.set(ylabel="Mean squared prediction error", ylim=(0, 1.04))
    ax.set_xticks(np.arange(len(splits)), [k.title() for k in splits])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE)
    for i, (name, tag, c) in enumerate(
        (
            ("zero", "Zero speed", MUTED),
            ("redraw", "New sign each token", WARM),
            ("pair", "Keep sign", INK),
            ("prior_24", "Keep speed", ACCENT),
        )
    ):
        vals = [float(measures[k, name]["mse"]) for k in splits]
        ax.bar(np.arange(len(splits)) + (i - 1.5) * 0.195, vals, 0.185, color=c, label=tag)
    for j, k in enumerate(splits):
        ax.hlines(
            float(measures[k, "pair"]["floor"]),
            j - 0.42,
            j + 0.42,
            color=INK,
            linestyle=":",
            lw=1.7,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.51, 1.105),
        frameon=False,
        ncol=4,
        handlelength=1,
        columnspacing=1.15,
        fontsize=10,
    )
    bx = fig.add_axes([0.595, 0.21, 0.37, 0.46])
    bx.set_title("Numerical accuracy on the 24-token chain", loc="left", pad=12, fontsize=12)
    bx.set(xscale="log", yscale="log", ylim=(4e-16, 2), ylabel="RMS difference from reference")
    bx.set_xlabel("Trajectories stored", labelpad=7)
    bx.set_xticks([2, 4, 8, 16, 32, 64, 96], ["2", "4", "8", "16", "32", "64", "96"])
    bx.set_yticks(10.0 ** np.arange(-15, 1, 3))
    bx.minorticks_off()
    bx.grid(axis="y", color=RULE)
    for key, label, c, marker in (
        ("wrapped", "Wrapped", WARM, "^"),
        ("fixed", "Average readings", INK, "s"),
        ("lifted", "Interpolate positions", ACCENT, "o"),
    ):
        bx.plot(
            [2 * int(r["order"]) for r in rates],
            [np.sqrt(float(r[key + "_mse"])) for r in rates],
            color=c,
            lw=1.9,
            label=label,
            marker=marker,
            ms=4.7,
        )
    bx.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.105),
        frameon=False,
        ncol=3,
        handlelength=1.4,
        columnspacing=1.2,
        fontsize=10,
    )
    finish(
        fig,
        "readout_uncertainty.png",
        "24 draws. Dotted marks give the floor if only the sign is unknown. Fine subdivides Mixed into shorter tokens. The reference uses 192 trajectories.",
    )


def speed_comparisons():
    rows = read(OUT / "speed_replication/means.csv")
    data = {(int(r["states"]), r["method"]): r for r in rows if r["a"] == "all"}
    t = read(OUT / "speed_replication/contrasts.csv")
    counts = (2, 4, 8, 16, 32, 64)
    assert len(t) == 306 and all(r["qualified"] == "64" for r in t)
    fig = page(
        "Better weighting closes the gap on unseen switches",
        "Average risk over 16 duration pairs. Each method uses the same final positions. Only the calculation of the predicted reading changes.",
        h=6.65,
    )
    ax = fig.add_axes([0.084, 0.214, 0.418, 0.482])
    ax.set_title("Mean squared forecast error", loc="left", pad=11, fontsize=12)
    ax.set(xlim=(-0.16, 5.17), ylim=(0.345, 0.506))
    ax.set_xticks(range(6), counts)
    ax.set_xlabel("Trajectories stored", labelpad=7)
    ax.set_yticks([0.36, 0.4, 0.44, 0.48, 0.50])
    ax.grid(axis="y", color=RULE)
    floor = float(data[0, "spectral"]["floor"])
    ax.axhline(floor, color=MUTED, linestyle="--", lw=1.15)
    ax.text(5.04, floor - 0.003, "Ambiguity floor", ha="right", va="top", fontsize=10, color=MUTED)
    for key, label, col, mark in (
        ("fixed", "Fixed weights", MUTED, "s"),
        ("lift", "Interpolate positions", ACCENT, "o"),
        ("weighted", "Adapt weights", WARM, "^"),
    ):
        ax.plot(
            range(6),
            [float(data[n, key]["risk"]) for n in counts],
            label=label,
            color=col,
            lw=2,
            ms=6.5 if key != "weighted" else 6,
            marker=mark,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.102),
        frameon=False,
        ncol=3,
        columnspacing=1.35,
        handlelength=1.5,
        fontsize=10.5,
    )
    bx = fig.add_axes([0.61, 0.214, 0.34, 0.482])
    bx.set_title("Change from adapting the weights", loc="left", pad=11, fontsize=12)
    bx.set(xlim=(-0.5, 3.5), ylim=(3.5, -0.5))
    bx.set_xticks(range(4), [1, 4, 16, 64])
    bx.set_xlabel("Duration of second command", labelpad=7)
    bx.set_yticks(range(4), [1, 4, 16, 64])
    bx.set_ylabel("Duration of first command")
    durations = ("1", "4", "16", "64")
    sub = {(r["a"], r["b"]): r for r in t if r["control"] == "weighted" and r["states"] == "2"}
    for i, a in enumerate(durations):
        for j, b in enumerate(durations):
            r = sub[a, b]
            value = -float(r["benefit"])
            color = plt.matplotlib.colors.to_rgba(WARM, min(0.98, 0.07 + 5.0 * max(0, value)))
            bx.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=color, ec="white", lw=2))
            ink = "white" if value > 0.118 else INK
            label = f"{value:+.3f}" if abs(value) >= 0.0005 else "≈ 0"
            bx.text(
                j,
                i,
                label + ("*" if r["direction"] == "-1" else ""),
                ha="center",
                va="center",
                color=ink,
                fontsize=11,
                weight="bold" if r["direction"] == "-1" else "normal",
            )
    fig.text(
        0.61, 0.759, "Two trajectories, improvement over interpolation", fontsize=10.6, color=MUTED
    )
    finish(
        fig,
        "speed_comparisons.png",
        "64 systems. Stars mark decisions after adjustment and effect thresholds. At four trajectories only one duration pair favored adapting the weights.",
    )


def planar_switch():
    primary = read(OUT / "planar_replication/means.csv")
    check = read(OUT / "planar_context_replication/means.csv")
    means = {r["model"]: float(r["switch"]) for r in primary + check if r["panel"] == "all"}
    paired = read(OUT / "planar_context_replication/contrast_seeds.csv")
    fig = page(
        "Keeping a physical state changes how the model handles a switch",
        "Training uses held commands. At test, only the final two commands change. Each draw pools eight physical systems.",
        h=6.5,
    )
    ax = fig.add_axes([0.104, 0.225, 0.39, 0.455])
    ax.set_title("Switch RMSE across 32 draws", loc="left", pad=33, fontsize=13)
    ax.set(xlim=(-0.04, 1.41), ylim=(-0.5, 3.5))
    ax.set_yticks(range(4), ["Shear", "Liquid", "GRU", "SwiGLU"])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.25])
    ax.grid(axis="x", color=RULE)
    zero = float(next(r for r in primary if r["panel"] == "all")["zero_switch"])
    ax.axvline(zero, color=MUTED, ls=":", lw=1.2)
    for j, m in enumerate(("shear", "liquid", "gru", "swiglu")):
        a, b = means[m], means["context_" + m]
        assert a > zero > b
        ax.plot([a, b], [j, j], lw=1.6, color=RULE)
        for x, c, sign in ((a, WARM, 1), (b, ACCENT, -1)):
            ax.scatter(x, j, color=c, s=42, zorder=3)
            ax.text(
                x + sign * 0.043,
                j,
                f"{x:.2f}",
                color=c,
                ha="left" if sign > 0 else "right",
                va="center",
                fontsize=10,
            )
    for x, label, c in (
        (0.25, "Controller", ACCENT),
        (zero, "Zero", MUTED),
        (1.24, "Direct", WARM),
    ):
        ax.text(x, 3.78, label, color=c, ha="center", fontsize=10.5, weight="bold")
    ax.set_xlabel("Lower is better", labelpad=7)
    bx = fig.add_axes([0.614, 0.225, 0.344, 0.455])
    bx.set_title("Hiding earlier commands in the controller", loc="left", pad=33, fontsize=13)
    bx.set_yticks(range(4), ["Shear", "Liquid", "GRU", "SwiGLU"])
    bx.axvline(0, color=INK, lw=1)
    bx.set_ylim(-0.5, 3.5)
    bx.grid(axis="x", color=RULE)
    for j, m in enumerate(("shear", "liquid", "gru", "swiglu")):
        a = np.array(
            [
                -float(r["switch"])
                for r in paired
                if r["panel"] == "all" and r["control"] == "held" and r["model"] == "context_" + m
            ]
        )
        assert (
            len(a) == 32
            and abs(a.mean() - (means["context_" + m] - means["context_" + m + "_held"])) < 1e-12
        )
        y = j + 0.43 * ((np.arange(32) * 13 % 32) / 31 - 0.5)
        bx.scatter(a, y, s=19, alpha=0.68, lw=0, color=np.where(a > 0, ACCENT, WARM), zorder=3)
        bx.vlines(a.mean(), j - 0.31, j + 0.31, color=INK, lw=2.4, zorder=4)
        bx.text(
            1.004,
            j,
            f"{(a > 0).sum()}/32",
            ha="right",
            va="center",
            transform=bx.get_yaxis_transform(),
            fontsize=10,
        )
    lo, hi = bx.get_xlim()
    bx.set_xlim(min(-0.09, lo), hi + 0.05)
    bx.set_xlabel("Reduction in Switch RMSE", labelpad=7)
    bx.text(0.0, 1.07, "One point per draw", transform=bx.transAxes, fontsize=10.5, color=MUTED)
    bx.text(
        1,
        1.07,
        "Improved",
        transform=bx.transAxes,
        fontsize=10.5,
        color=ACCENT,
        ha="right",
        weight="bold",
    )
    finish(
        fig,
        "planar_switch.png",
        "The controller changes velocity while the physical solver keeps the true command sequence. Dark bars show mean paired gains.",
    )


def planar_phase():
    folder = OUT / "planar_phase_replication"
    points = [r for f in sorted(folder.glob("*/diagnostics.csv")) for r in read(f)]
    assert len(points) == 1024 and all(r["nonzero"] == "3" for r in points)
    rows = read(folder / "contrasts.csv")
    fig = page(
        "Correcting the clock helps long paths at a cost on familiar ones",
        "A regression on the controller's training outputs sets the drift and sensor phase. The resulting 106-parameter model uses no controller.",
        h=6.75,
    )
    for i, (metric, tag, hi) in enumerate(
        (("rate", "Drift error", 0.31), ("phase", "Phase error in turns", 0.46))
    ):
        ax = fig.add_axes([0.082 + 0.308 * i, 0.217, 0.22, 0.453])
        ax.set_title(tag, loc="left", fontsize=12, pad=13)
        ax.set(xlim=(-0.012, hi), ylim=(-0.012, hi))
        ax.plot([0, hi], [0, hi], color=MUTED, lw=1, ls="--")
        ax.set_xlabel("Before", labelpad=5)
        ax.set_ylabel("After", labelpad=3)
        for d, c in (("oblique", WARM), ("unit", ACCENT)):
            pair = np.array(
                [
                    [float(r[metric + "_" + t]) for t in ("before", "after")]
                    for r in points
                    if r["task"].endswith(d)
                ]
            )
            assert pair.shape == (512, 2) and pair.max() < hi
            ax.scatter(*pair.T, c=c, s=12, lw=0, alpha=0.4, zorder=3)
        ax.set_aspect("equal", adjustable="box")
    fig.text(0.081, 0.75, "Unit drift", fontsize=11, color=ACCENT, weight="bold")
    fig.text(0.164, 0.75, "Oblique drift", fontsize=11, color=WARM, weight="bold")
    fig.text(0.39, 0.75, "Points below the line improved", fontsize=10.5, color=MUTED)
    bx = fig.add_axes([0.715, 0.217, 0.242, 0.453])
    bx.set_title("Liquid controller on Unit", loc="left", fontsize=12, pad=13)
    bx.set_xlabel("Reduction in RMSE", labelpad=5)
    bx.set_yticks(range(5), ["Chain", "Long", "Short", "Switch", "ID"])
    bx.set(ylim=(-0.55, 4.55), xlim=(-0.16, 0.65))
    bx.set_xticks([-0.1, 0, 0.2, 0.4, 0.6])
    bx.grid(axis="x", color=RULE)
    bx.axvline(0, color=INK, lw=1)
    for j, k in enumerate(("chain", "long", "short", "switch", "id")):
        (row,) = [
            r
            for r in rows
            if r["model"] == "context_liquid"
            and r["control"] == "full"
            and r["metric"] == k
            and r["panel"] == "unit"
        ]
        x, lo, hi = (float(row[t]) for t in ("benefit", "low", "high"))
        assert row["qualified"] == "32" and int(row["direction"]) == np.sign(x)
        color = ACCENT if x > 0 else WARM
        bx.plot((lo, hi), (j, j), lw=2, color=color)
        bx.scatter(x, j, s=37, color=color, zorder=3)
        bx.text(x, j + 0.22, f"{x:+.3f}", color=color, fontsize=10, ha="center", weight="bold")
    finish(
        fig,
        "planar_phase.png",
        "Left and center show all 1,024 controllers. At right, mean paired changes and marginal 95% intervals use 32 draws with all fits qualified.",
    )


def planar_recovery():
    source = read(OUT / "planar_recovery_replication/contrasts.csv")
    pairs = [
        ("clean_copy_refined", "refined", "Same 106 parameters, clean readings"),
        ("clean_wide", "clean_copy_refined", "Wide map versus inferred field"),
        ("noisy_wide", "noisy_copy_refined", "With noise added during training"),
    ]
    panels = [
        f"{family}_{drift}"
        for family in ("shear", "cells", "coupled", "vortices")
        for drift in ("unit", "oblique")
    ]
    labels = [s.replace("_", " ").title() for s in panels]
    fig = page(
        "The motion family and the quality of the readings both matter",
        "Paired changes in switch error over 32 draws. Each model starts with the same 32,768 final readings of held commands.",
        h=6.3,
    )
    for i, (model, baseline, title) in enumerate(pairs):
        ax = fig.add_axes([0.15 + 0.285 * i, 0.219, 0.244, 0.464])
        ax.set_title(title, loc="left", fontsize=12, pad=31)
        ax.set_yticks(range(8), labels if i == 0 else [])
        ax.set_ylim(7.55, -0.55)
        ax.axvline(0, color=INK, lw=1)
        if i == 0:
            ax.set(xticks=[0, 0.2, 0.4], xlim=(-0.02, 0.55), xlabel="Trained minus inferred RMSE")
        else:
            ax.set(
                xticks=[-0.2, -0.1, 0, 0.05], xlim=(-0.23, 0.09), xlabel="Inferred minus Wide RMSE"
            )
        ax.grid(axis="x", color=RULE)
        rows = {r["panel"]: r for r in source if (r["model"], r["control"]) == (model, baseline)}
        assert len(rows) == 11
        for j, p in enumerate(panels):
            r = rows[p]
            b, lo, hi = [float(r[k]) for k in ("benefit", "low", "high")]
            active = r["qualified"] == "32"
            assert bool(int(r["direction"])) == active
            c = (ACCENT if b > 0 else WARM) if active else MUTED
            ax.plot([lo, hi], [j, j], color=c, lw=1.8)
            ax.scatter(
                b, j, s=37, facecolor=c if active else "white", edgecolor=c, lw=1.55, zorder=3
            )
        if i == 0:
            ax.text(
                0,
                1.068,
                "Inferred field wins on six qualified laws",
                color=ACCENT,
                fontsize=10.4,
                transform=ax.transAxes,
            )
        else:
            ax.text(0, 1.068, "Favors field", color=WARM, fontsize=10.4, transform=ax.transAxes)
            ax.text(
                1,
                1.068,
                "Favors Wide",
                color=ACCENT,
                fontsize=10.4,
                ha="right",
                transform=ax.transAxes,
            )
    finish(
        fig,
        "planar_recovery.png",
        "Lines show marginal paired 95% intervals. Open circles mark incomplete ID qualification. The added Gaussian noise has standard deviation 0.1.",
    )


def unitary_forecasts():
    d = read(OUT / "unitary_replication/means.csv")
    bank = {r["model"]: r for r in d if r["panel"] == "all"}
    assert len(bank) == 62
    fig = page(
        "The same linear state can give very different forecasts",
        "Pooled RMSE on eight systems, averaged over 32 draws. Lower values are better. Clean and noisy refer to the training labels.",
        h=6.5,
    )
    groups = (
        ("fluid4", "Fluid 4"),
        ("field2", "Field 2"),
        ("field4", "Field 4"),
    )
    for i, (n, k, title, stop) in enumerate(
        (
            ("clean_", "switch", "One switch  ·  clean", 0.12),
            ("clean_", "chain", "24 tokens  ·  clean", 0.5),
            ("noisy_", "chain", "24 tokens  ·  noisy", 0.68),
        )
    ):
        ax = fig.add_axes([0.112 + i * 0.292, 0.221, 0.24, 0.45])
        ax.set_title(title, loc="left", pad=12)
        ax.set_yticks([0, 1, 2], [g[1] for g in groups] if i == 0 else [])
        ax.set(ylim=(2.48, -0.48), xlim=(0, stop), xlabel="RMSE")
        ax.grid(axis="x", color=RULE)
        for j, (m, _) in enumerate(groups):
            for idx, (h, label, color) in enumerate(
                zip(
                    ("linear", "end", "refresh"),
                    ("Linear read", "Rebuild at end", "Rebuild at each step"),
                    (MUTED, WARM, ACCENT),
                    strict=True,
                )
            ):
                r = bank[n + m + "_" + h]
                y, x = j + 0.235 * (idx - 1), float(r[k])
                ax.hlines(y, 0, x, color=color, lw=1.65)
                ax.scatter(
                    x,
                    y,
                    s=41,
                    edgecolor=color,
                    linewidth=1.5,
                    facecolor=color if r["qualified"] == "32" else "white",
                    label=label if i == j == 0 else None,
                    zorder=3,
                )
    fig.legend(loc="center", bbox_to_anchor=(0.727, 0.733), ncol=3, frameon=False, fontsize=10)
    finish(
        fig,
        "unitary_forecasts.png",
        "Open dots miss full ID qualification. Rebuilding each step adds nonlinear feedback. The other two use identical linear transitions.",
    )


def switch_visibility():
    rows = read(OUT / "switch_orders.csv")
    assert len(rows) == 204
    fig = page(
        "What one final reading can reveal about the order",
        "Three matched nine-token training orders in four dimensions. Each uses A, B and C three times, with the same counts of all adjacent pairs.",
        h=6.1,
    )
    ax = fig.add_axes([0.04, 0.19, 0.455, 0.49])
    ax.set_axis_off()
    for x, s in zip(
        [0.01, 0.515, 0.805], ["Training order", "All triples", "All quadruples"], strict=True
    ):
        ax.text(x, 0.96, s, weight="bold", ha="left" if x < 0.1 else "center", fontsize=12)
    for i, name in enumerate(("two", "three", "four")):
        group = [r for r in rows if r["design"] == name and float(r["horizon"]) == 1]
        y = 0.745 - 0.244 * i
        ax.axhline(y + 0.12, color=RULE)
        ax.text(0.01, y, group[0]["order"], fontfamily="monospace", fontsize=17, va="center")
        for x, length in zip([0.515, 0.805], (3, 4), strict=True):
            g = [r for r in group if len(r["pattern"]) == length]
            count = sum(r["covered"] == "True" for r in g)
            ax.text(
                x,
                y,
                f"{count} / {len(g)}",
                ha="center",
                va="center",
                fontsize=14,
                color=ACCENT if count == len(g) else WARM,
                weight="bold",
            )
    ax.text(
        0.01,
        0.01,
        "Count subsequences with unequal neighboring letters. Gaps are allowed.",
        color=MUTED,
        fontsize=10,
    )
    ax = fig.add_axes([0.615, 0.227, 0.333, 0.458])
    for pattern, c, label in (
        ("CAB", ACCENT, "Rotation  ·  3 steps"),
        ("CABA", WARM, "Damping  ·  4 steps"),
    ):
        g = [r for r in rows if r["design"] == "four" and r["pattern"] == pattern]
        h = np.array([float(r["horizon"]) for r in g])
        val = np.array([float(r["train"]) for r in g])
        assert len(g) == 17 and (val > 0).all()
        ax.loglog(h, val, color=c, lw=2, marker="o", ms=4, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 16, 256, 4096, 65536], ["1", "16", "256", "4,096", "65,536"])
    ax.set_yticks([1, 1e-5, 1e-10, 1e-15, 1e-20])
    ax.set(xlabel="Forecast horizon H", ylabel="RMS training difference")
    ax.set_title("On the third order, both signals shrink", loc="left", pad=12)
    ax.grid(color=RULE)
    ax.legend(loc="lower left", fontsize=10, frameon=False)
    finish(
        fig,
        "switch_visibility.png",
        "The paired systems slow down as 1/H. Their test separation stays fixed. On orders missing CAB or CABA, its training signal is exactly zero.",
    )


def retiming():
    root = OUT / "retiming_replication"
    checks = [
        r
        for r in read(OUT / "retiming_replication_checks/checks.csv")
        if r["task"].endswith("_even")
    ]
    fits = {
        (r["task"], r["seed"]): r["id_ok"] == "True"
        for r in read(root / "report/trials.csv")
        if r["model"] == "kick"
    }
    ok = np.array([fits[r["task"], r["seed"]] for r in checks])
    assert len(checks) == 144 and ok.sum() == 120
    assert all(r["same_even"] == r["same_weights"] == r["same_trace"] == "True" for r in checks)
    fig = page(
        "The same physical trajectory can give opposite model rankings",
        "Each test reuses the starting point, command, elapsed time and final reading. Only the subdivision changes.",
        h=6.6,
    )
    ax = fig.add_axes([0.08, 0.225, 0.35, 0.425])
    ax.set_title("Two fits that agree at every even length", loc="left", pad=33, fontsize=13)
    ax.text(0, 1.055, "Seven-token errors after Even training", transform=ax.transAxes, color=MUTED)
    x, y = np.array([[float(r[k]) for k in ("kick", "shifted")] for r in checks]).T
    ax.plot([0, 1.6], [0, 1.6], color=MUTED, lw=1.3, ls=":")
    ax.text(1.19, 1.04, "Equal error", va="top", ha="left", color=MUTED, fontsize=10)
    for keep, c, label, marker in (
        (ok, ACCENT, "120 passed ID", "o"),
        (~ok, WARM, "24 failed ID", "x"),
    ):
        ax.scatter(x[keep], y[keep], marker=marker, color=c, label=label, alpha=0.82, s=21)
    ax.set(
        xlim=(0, 1.65),
        ylim=(0, 1.65),
        xlabel="Kick RMSE",
        ylabel="Shifted RMSE",
        xticks=np.arange(0, 1.7, 0.4),
        yticks=np.arange(0, 1.7, 0.4),
    )
    ax.set_axisbelow(True)
    ax.grid(color=RULE)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax = fig.add_axes([0.555, 0.225, 0.399, 0.425])
    ax.set_title("Changing the training lengths", loc="left", pad=33, fontsize=13)
    ax.text(
        0,
        1.055,
        "Direct Transformers, 24 draws across six systems",
        transform=ax.transAxes,
        color=MUTED,
    )
    names = ["SwiGLU", "GRU", "Liquid", "Shear"]
    results = {
        (r["model"], r["metric"]): r
        for r in read(root / "contrasts.csv")
        if r["panel"] == "all" and r["policy"] == "adjacent" and r["reference"] == "even"
    }
    ax.axvline(0, color=MUTED, lw=1.5)
    for key, c, offset, marker in (("seven", WARM, 0.1, "o"), ("eight", ACCENT, -0.1, "s")):
        for j, name in enumerate(names):
            r = results[name.lower(), key]
            assert int(r["qualified"]) == 24
            ax.plot([float(r["low"]), float(r["high"])], [3 - j + offset] * 2, lw=2, color=c)
            ax.scatter(
                float(r["benefit"]),
                3 - j + offset,
                marker=marker,
                color=c,
                s=45,
                label=key.title() + " tokens" if j == 0 else None,
            )
    ax.set(
        yticks=range(4),
        yticklabels=names[::-1],
        ylim=(-0.55, 4.03),
        xlim=(-0.122, 0.59),
        xlabel="RMSE after Even training minus RMSE after Adjacent",
    )
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=10)
    finish(
        fig,
        "retiming.png",
        "Even uses 2, 4 or 6 tokens. Adjacent uses 3, 4 or 5 with the same pool of durations. Intervals are paired marginal 95% intervals.",
    )


def switch_adaptation():
    data = read(OUT / "switch_coverage.csv")
    fig = page(
        "How much shorter can a training experiment be?",
        "With three commands and free timing, two opposite cycles suffice at 1.5 times the hidden pattern length.",
        h=6.15,
    )
    ax = fig.add_axes([0.083, 0.242, 0.374, 0.427])
    ax.set_title("Best coverage of one fixed order", loc="left", pad=16, fontsize=14)
    for n, c in ((16, MUTED), (64, WARM), (128, ACCENT)):
        rows = [
            r for r in data if r["q"] == "3" and r["reduced"] == "True" and int(r["length"]) == n
        ]
        x = [int(r["cap"]) / n for r in rows]
        y = [float(r["fraction"]) for r in rows]
        assert y[x.index(1.5)] == 0.5 and y[-1] == 1
        ax.plot(x, y, color=c, lw=2.2, label=f"L = {n}")
    ax.axvline(1.5, color=INK, lw=1.0, ls=":")
    ax.scatter([1.5], [0.5], s=48, c=INK, zorder=4)
    ax.text(1.54, 0.42, "50%", weight="bold")
    ax.set(
        xlim=(1, 2.065),
        ylim=(-0.02, 1.03),
        xticks=[1, 1.25, 1.5, 1.75, 2],
        yticks=np.arange(0, 1.01, 0.25),
        yticklabels=["0", "25%", "50%", "75%", "100%"],
        xlabel="Maximum training tokens / L",
        ylabel="Share of reduced patterns",
    )
    ax.grid(axis="y", color=RULE)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax = fig.add_axes([0.569, 0.242, 0.379, 0.427])
    ax.set_title("When batches can use earlier answers", loc="left", pad=16, fontsize=14)
    rr = np.arange(1, 7)
    for q, c in ((6, MUTED), (4, WARM), (3, ACCENT)):
        ratio = 1 / (1 - (1 - 2 / q) ** rr)
        ax.plot(rr, ratio, "o-", color=c, lw=2.3, ms=5.5, label=f"{q} commands")
    ax.set(
        xlim=(0.85, 6.15),
        ylim=(0.925, 3.07),
        xticks=rr,
        yticks=np.arange(1, 3.1, 0.5),
        xlabel="Number of adaptive batches",
        ylabel="Required length ratio",
    )
    ax.grid(axis="y", color=RULE)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.annotate(
        "9/8", xy=(2, 1.125), xytext=(1.39, 1.065), fontsize=10, color=ACCENT, weight="bold"
    )
    finish(
        fig,
        "switch_adaptation.png",
        "L is the length of a required pattern. Right panel gives the sharp leading ratio for polynomially many scalar readings as dimension grows.",
    )


def switch_acquisition():
    folder = OUT / "switch_acquisition_replication"
    data = read(folder / "means.csv")
    contrasts = read(folder / "contrasts.csv")
    fig = page(
        "Choosing what to repeat can change the forecast",
        "Probe RMSE at time 1.25 per command. Same total noisy measurements, same estimator and 32 paired draws.",
        h=7.1,
    )
    panels = ("sign", "damping", "dense")
    n = [484, 4840, 32768]
    styles = (
        ("fork_full", "Fixed fork, 52 settings", WARM, "^"),
        ("complete_full", "All prefixes, 484 settings", INK, "s"),
        ("active_full", "Adaptive, 52 settings", ACCENT, "o"),
    )
    grid = {
        (r["panel"], r["model"], int(r["budget"])): float(r["probe"])
        for r in data
        if r["step"] == "1.0" and r["qualified"] == "32"
    }
    for i, p in enumerate(panels):
        ax = fig.add_axes([0.069 + 0.212 * i, 0.25, 0.181, 0.366])
        ax.set_title(p.title(), loc="left", pad=14, fontsize=13)
        for m, label, color, marker in styles:
            ax.plot(
                n, [grid[p, m, k] for k in n], lw=2.3, color=color, marker=marker, ms=7,
                label=label, mec="white", mew=0.7
            )
        ax.set(xscale="log", yscale="log", ylim=(0.0095, 0.8), xlim=(325, 50000))
        ax.minorticks_off()
        ax.set_xticks(n, ["484", "4,840", "32,768"])
        ax.set_yticks([0.01, 0.03, 0.1, 0.3, 0.6], [".01", ".03", ".10", ".30", ".60"] if not i else [])
        ax.tick_params(labelsize=10, pad=7)
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        if i == 1:
            ax.set_xlabel("Number of readings at unit time", labelpad=12)
            fig.legend(*ax.get_legend_handles_labels(), loc="upper left", frameon=False,
                       bbox_to_anchor=(0.056, 0.767), ncol=3, columnspacing=1.3, fontsize=10.6)
    edge = {
        r["panel"]: r for r in contrasts
        if r["kind"] == "paired" and r["model"] == "active_full"
        and r["control"] == "complete_full" and r["metric"] == "probe"
        and r["budget"] == "4840" and r["step"] == "0.35"
    }
    ax = fig.add_axes([0.756, 0.25, 0.202, 0.366])
    ax.set_title("Shorter command holds", loc="left", pad=41, fontsize=13)
    ax.text(0, 1.086, "4,840 readings at time .35", transform=ax.transAxes, color=MUTED)
    ax.axvline(0, lw=1.3, color=MUTED)
    for j, p in enumerate(panels):
        r = edge[p]
        assert r["qualified"] == "32"
        a, b, v = (float(r[k]) for k in ("low", "high", "benefit"))
        c = {"1": ACCENT, "-1": INK, "0": MUTED}[r["direction"]]
        ax.plot([a, b], [2-j] * 2, color=c, lw=2.2)
        ax.scatter(v, 2-j, s=50, edgecolor=c, color=c if r["direction"] != "0" else "white", zorder=3)
    ax.set(yticks=range(3), yticklabels=[p.title() for p in panels[::-1]], ylim=(-0.55, 2.55),
           xticks=[-0.1, 0, 0.1, 0.2], xlim=(-0.176, 0.204))
    ax.tick_params(labelsize=10, pad=7)
    ax.set_xlabel("All prefixes minus adaptive", labelpad=12)
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    finish(
        fig, "switch_acquisition.png",
        "Left panels use log scales. Right shows the mean paired RMSE difference with marginal 95% intervals. Filled markers pass the full comparison rule.",
    )


def switch_multiscale():
    data = read(OUT / "switch_multiscale.csv")
    fig = page(
        "Partial observation can produce a fractional exponent",
        "Only two of three initial coordinates vary. Each point compares two rotation systems with nearly matching training data.",
        h=6.6,
    )
    a = fig.add_axes([0.082, 0.235, 0.388, 0.44])
    b = fig.add_axes([0.575, 0.235, 0.379, 0.44])
    a.set_title("Training and test differences", loc="left", pad=33, fontsize=14)
    a.text(0, 1.06, "Test RMS × H²", transform=a.transAxes, color=MUTED)
    b.set_title("How fast the difference changes", loc="left", pad=33, fontsize=14)
    b.text(0, 1.06, "Slope between neighboring points in log coordinates", transform=b.transAxes, color=MUTED)
    for slope in (1, 2 / 3):
        b.axhline(slope, color=MUTED, ls=":", lw=1.3)
    for j, (color, marker) in enumerate(((WARM, "o"), (MUTED, "^"), (INK, "s"), (ACCENT, "D"))):
        x, y = np.array([
            [float(r[k]) for k in ("scaled_training", "scaled_test")]
            for r in data if int(r["horizon"]) == 10 ** (4 + j)
        ]).T
        assert len(x) == 25 and np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
        style = dict(marker=marker, color=color, ms=7.3-1.3*j, lw=1.6, label=rf"$H=10^{4+j}$")
        a.loglog(x, y, **style)
        b.semilogx(np.sqrt(x[:-1] * x[1:]), np.diff(np.log(y)) / np.diff(np.log(x)), **style)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xlim(1e-8, 1e9)
        ax.set_xticks(10.**np.arange(-7, 9, 3))
        ax.grid(axis="x", color=RULE)
        ax.set_axisbelow(True)
        ax.tick_params(pad=6, labelsize=10)
        ax.set_xlabel("Training RMS × H⁶", labelpad=8)
    a.set_yticks(10.**np.arange(-9, 4, 3))
    a.legend(frameon=False, loc="upper left", fontsize=10, ncol=2, columnspacing=1.2, handlelength=1.4)
    b.set(ylim=(0.616, 1.045), yticks=[2/3, 0.8, 0.9, 1], yticklabels=["2/3", ".8", ".9", "1"])
    b.text(0.74, 0.80, "Linear", transform=b.transAxes, color=MUTED)
    b.text(0.05, 0.15, "Fractional", transform=b.transAxes, color=MUTED)
    finish(
        fig, "switch_multiscale.png",
        "Computed with 145-digit arithmetic. Each curve covers 25 pairs. The curves nearly coincide after rescaling. H is the prediction horizon.",
    )


def motifs_fit():
    d = OUT / "motifs_replication"
    b = OUT / "motifs_recovery_replication"
    scores = read(d / "means.csv") + read(b / "means.csv")
    grid = {(r["panel"], r["model"], r["policy"]): r for r in scores}
    fig = page(
        "The forecast improves when the missing pattern appears",
        "Each fit sees one nine-command order and 32,768 final readings. Only the order changes across columns within each panel.",
        h=7,
    )
    clean = "clean_control_contraction_peel"
    styles = (
        ("liquid", "Liquid", INK, "s"),
        ("full", "Full, AdamW", WARM, "^"),
        (clean.replace("clean", "noisy"), "Full, integral fit with noise", "#7B61AF", "D"),
        (clean, "Full, integral fit", ACCENT, "o"),
    )
    orders = ("two", "three", "four")
    for i, (panel, title) in enumerate((
        ("sign", "Sign  ·  needs CAB"),
        ("damping", "Damping  ·  needs CABA"),
        ("dense", "Dense  ·  general controls"),
    )):
        ax = fig.add_axes([0.07 + 0.308*i, 0.24, 0.268, 0.374])
        ax.set_title(title, loc="left", pad=14, fontsize=13)
        if i < 2:
            ax.axvspan(-.25, i + .5, color="#F5F1EB")
            floor = float(grid[panel, clean, "two"]["floor"])
            ax.axhline(floor, color=MUTED, lw=1.2, ls=(0, (3, 3)))
            ax.text(2.16, floor*(.91 if i else .79), f"Blind bound  {floor:.3f}", color=MUTED, ha="right", va="top", fontsize=9)
        for model, label, color, marker in styles:
            cells = [grid[panel, model, j] for j in orders]
            y = np.array([float(r["probe"]) for r in cells])
            ax.plot(range(3), y, color=color, lw=2.1, label=label, marker=marker, ms=7,
                    mec="white", mew=.7)
            for j, r in enumerate(cells):
                if r["qualified"] != "32":
                    ax.scatter(j, y[j], color="white", edgecolor=color, marker=marker,
                               s=40, linewidth=1.3, zorder=3)
        ax.set(yscale="log", ylim=(.009, 2), xlim=(-.25, 2.25))
        ax.minorticks_off()
        ax.set_xticks(range(3), [p.title() for p in orders])
        ax.set_yticks([.01, .03, .1, .3, 1], [".01", ".03", ".10", ".30", "1"] if not i else [])
        ax.tick_params(labelsize=10.5, pad=7)
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Probe RMSE", labelpad=11)
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False,
                       bbox_to_anchor=(.5, .765), ncol=4, columnspacing=2.3, fontsize=11)
        if i == 1:
            ax.set_xlabel("Coverage of words without adjacent repeats", labelpad=12)
    finish(
        fig, "motifs_fit.png",
        "Mean of 32 paired draws on a log scale. Shading marks orders that hide the distinction. Open markers include fits that failed the in-distribution test.",
    )


def motifs_effect():
    scores = read(OUT / "motifs_recovery_replication/thresholds.csv")
    effects = {r["model"]: r for r in scores if r["metric"] == "interaction"}
    fig = page(
        "Which models respond at the predicted order?",
        "Positive values mean the early improvement favors Sign and the later improvement favors Damping, in total.",
        h=7.5,
    )
    groups = (
        ("Direct prediction", ("swiglu", "gru", "liquid", "affine", "cfc", "delta", "standalone",
            "read_swiglu", "read_gru", "read_liquid"),
            ("SwiGLU", "GRU", "Liquid", "Affine", "CfC", "Delta", "GRU alone", "Read SwiGLU",
             "Read GRU", "Read Liquid")),
        ("Shared physical state", ("skew", "one", "full", "fixed", "midpoint",
           "clean_raw_contraction_peel", "clean_control_skew_peel",
           "clean_control_contraction_peel", "noisy_control_contraction_peel"),
           ("Skew", "One", "Full", "Fixed", "Midpoint", "Raw integral", "Skew integral",
            "Full integral", "Full integral, noisy")),
    )
    for i, (title, models, labels) in enumerate(groups):
        ax = fig.add_axes([.134+.482*i, .22, .336, .454])
        ax.set_title(title, loc="left", pad=15, fontsize=13)
        ax.axvline(0, color=INK, lw=1.2)
        ys = np.linspace(0, 1, len(models))[::-1]
        for y, model in zip(ys, models, strict=True):
            r = effects[model]
            a, b, v = (float(r[k]) for k in ("low", "high", "benefit"))
            marker = "x" if r["qualified"] != "32" else "o"
            color = ACCENT if r["direction"] == "1" else MUTED if marker == "x" else INK
            ax.plot([a,b], [y,y], color=color, lw=2)
            ax.plot(v, y, marker, mec=color, ms=7, mew=1.5, mfc=color if r["direction"] == "1" else "white")
        ax.set(yticks=ys, yticklabels=labels, ylim=(-.07, 1.07), xlim=(-.53, 1.17),
               xticks=np.arange(-.5, 1.01, .25))
        ax.tick_params(labelsize=10, pad=8)
        ax.set_xlabel("Difference of changes in Probe RMSE", labelpad=12)
        ax.grid(axis="x", color=RULE, lw=.8)
        ax.set_axisbelow(True)
    finish(
        fig, "motifs_effect.png",
        "Marginal paired 95% intervals. Filled points meet the joint decision rule. Crosses fail qualification. All integral fits shown use the original sensor estimate.",
    )


def motifs_gauss():
    records = read(OUT / "motifs_gauss_replication/exposed.csv")
    records.extend(read(OUT / "motifs_batch_replication/exposed.csv"))
    fig = page(
        "A low median can hide a bad forecast",
        "Each row has 192 Probe errors across six exposed conditions and 32 shared draws. All models use the same 52-parameter forecast.",
        h=7.5,
    )
    panels = (
        ("Clean readings", "clean_", (.85e-8, 1.7),
         (1e-8,1e-6,1e-4,1e-2,1), ("10⁻⁸","10⁻⁶","10⁻⁴",".01","1"),
         (("copy_full","Integral fit"),("cold_full","Full"),("twice_full","Full twice"),
          ("adam_full","After AdamW"),("warm_full","Warm Full"),("warm_direct","Warm Direct"),
          ("cold_direct","Direct"))),
        ("Training noise with standard deviation .1", "noisy_", (.003, 1.15),
         (.005,.01,.03,.1,.3,1), (".005",".01",".03",".10",".30","1"),
         (("copy_full","Integral fit"),("cold_full","Full"),("cold_direct","Direct"),
          ("large_direct","Large"),("growing_direct","Growing"),("mean_direct","Mean"),
          ("proposals_direct","Proposals"))),
    )
    for i,(title,prefix,limits,ticks,labels,methods) in enumerate(panels):
        ax = fig.add_axes([.135+.475*i,.225,.343,.415])
        ax.set_title(title, loc="left", pad=15, fontsize=12.5)
        for j,(m,label) in enumerate(methods):
            vals = np.array([float(r["probe"]) for r in records if r["model"]==prefix+m])
            assert len(vals)==192 and min(vals)>limits[0] and max(vals)<limits[1]
            lo, q1, med, q3, hi = np.quantile(vals, [0,.1,.5,.9,1])
            color = ACCENT if m in ("proposals_direct","cold_direct") else INK
            y = len(methods)-1-j
            ax.plot([lo,hi],[y,y],lw=1.2,color=MUTED,alpha=.65)
            ax.plot([q1,q3],[y,y],lw=5,color=color,solid_capstyle="round")
            ax.plot(med,y,"o",color="white",mec=color,mew=1.9,ms=6.8)
            ax.plot(hi,y,"x",color=WARM,mew=1.6,ms=6.7)
        ax.set(xscale="log",xlim=limits,ylim=(-.6,len(methods)-.4))
        ax.minorticks_off()
        ax.set_xticks(ticks,labels)
        ax.set_yticks(range(len(methods)),[label for _, label in methods[::-1]])
        ax.tick_params(labelsize=10.5,pad=8)
        ax.set_xlabel("Probe RMSE  ·  log scale",labelpad=13)
        ax.grid(axis="x",color=RULE,lw=.8)
        ax.set_axisbelow(True)
    fig.text(.135,.72,"Thin line   full range        Thick line   middle 80%        Circle   median",color=MUTED,fontsize=11)
    fig.text(.642,.72,"×   worst case",color=WARM,weight="bold",fontsize=11)
    finish(
        fig,"motifs_gauss.png",
        "Full fits triangular factors. Direct fits matrix entries. Large and Growing change batch sizes. Mean and Proposals average after and before the constraint.",
    )


def motifs_window():
    data = [r for s in range(57101,57133) for r in read(OUT / f"motifs_window/{s}/scores.csv")]
    assert len(data)==3456
    fig = page(
        "Why averaging can help, and when it can fail",
        "Development diagnostics on the same 32 draws. Training noise has standard deviation .1. No new measurements.",
        h=7.4,
    )
    ax = fig.add_axes([.081,.236,.366,.414])
    ax.set_title("False damping in pure rotations", loc="left", pad=14, fontsize=13)
    for mode,color,label in (("cold",INK,"Random start"),("warm",ACCENT,"Integral start")):
        paired = {}
        for r in data:
            if r["mode"]!=mode or r["system"] not in ("rotation", "plus", "minus", "lossless"):
                continue
            if r["system"]!="rotation" and r["policy"]!="four" and (r["policy"]=="two" or r["system"]=="lossless"):
                continue
            key = (r["seed"],r["policy"],r["system"])
            paired.setdefault(key,{})[r["method"]] = float(r["decay"])
        xy = np.array([(z["projected"],z["proposal"]) for z in paired.values()])
        assert xy.shape==(256,2)
        ax.scatter(*xy.T,c=color,s=17,alpha=.46,label=label,linewidths=0)
    ax.plot([.0012,.148],[.0012,.148],color=MUTED,ls="--",lw=1.4)
    ax.set(xscale="log",yscale="log",xlim=(.0012,.148),ylim=(.0012,.148))
    ax.minorticks_off()
    for fun in (ax.set_xticks,ax.set_yticks):
        fun([.002,.005,.01,.02,.05,.1],[".002",".005",".010",".020",".050",".100"])
    ax.set_xlabel("Project each proposal, then average",labelpad=12)
    ax.set_ylabel("Average, then project",labelpad=12)
    ax.legend(loc="upper left",frameon=False)
    ax.grid(color=RULE,lw=.8)
    ax.set_axisbelow(True)
    ax = fig.add_axes([.563,.236,.385,.414])
    ax.set_title("The three large errors after averaging",loc="left",pad=14,fontsize=13)
    target=[r for r in data if r["system"]=="rotation" and r["mode"]=="cold" and r["method"]=="proposal"]
    y = np.array([[float(r[f"block_{j}"])**.5 for j in range(1,17)] for r in target])
    mask = np.array([float(r["probe"])>.1 for r in target])
    assert mask.sum()==3 and len(y)==96
    ax.axvspan(64,128,color="#F6EDE6")
    ax.axvspan(112,128,color="#D6F1EC")
    n=np.arange(8,129,8)
    ax.plot(n,np.median(y[~mask],axis=0),color=INK,lw=2.4,label="Median of other runs")
    for i,row in enumerate(y[mask]):
        ax.plot(n,row,color=WARM,alpha=.9,lw=1.75,marker="o",ms=3.8,label=None if i else "Late improvement")
    ax.text(86,.91,"64 steps",ha="center",color=WARM,fontsize=10)
    ax.text(120,.91,"16",ha="center",color=ACCENT,fontsize=10,weight="bold")
    ax.set(xlim=(0,128),ylim=(0,1),xticks=[0,32,64,96,112,128])
    ax.set_ylabel("Training RMSE before each update",labelpad=12)
    ax.set_xlabel("Completed batches  ·  groups of eight",labelpad=12)
    ax.grid(axis="y",color=RULE,lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left",bbox_to_anchor=(.16,.84),frameon=False,fontsize=9.4)
    for a in fig.axes:
        a.tick_params(labelsize=10,pad=6)
    finish(
        fig,"motifs_window.png",
        "Left shows the negative trace per coordinate on log scales for 256 exposed pure rotations per start method. Right shows the two averaging windows.",
    )


def motifs_validation():
    root = OUT / "motifs_validation"
    cases = read(root / "exposed.csv")
    data = [r for s in range(57801,57897) for r in read(root / str(s) / "scores.csv")]
    assert len(data) == 10368 and len(cases) == 6912
    fig = page(
        "Averaging helps on fresh data, with one large miss",
        "96 independent draws. Each fit sees 32,768 noisy scalar readings in a single command order. The noise standard deviation is .1.",
        h=7.4,
    )
    ax = fig.add_axes([.08,.236,.385,.425])
    ax.set_title("How often is the error large?",loc="left",pad=16,fontsize=13)
    for m, label, c in (("final","Final",INK),("projected","Project first",WARM),("proposals","Average first",ACCENT)):
        v = np.array([float(r["probe"]) for r in cases if r["model"]==m])
        assert len(v)==1152
        y = np.sort(v)[::-1]
        ax.step(y,np.arange(1,len(y)+1),where="post",lw=2,c=c,label=label)
        ax.scatter(y[0],1,color=c,s=30)
    ax.axvline(.1,ls=":",color=MUTED,lw=1)
    ax.set(xscale="log",yscale="log",xlim=(.0028,.7),ylim=(.76,1800))
    ax.set_xticks([.005,.01,.02,.05,.1,.2,.5],[".005",".01",".02",".05",".10",".20",".50"])
    ax.set_yticks([1,3,10,30,100,300,1000],["1","3","10","30","100","300","1,000"])
    ax.set_xlabel("Probe RMSE threshold",labelpad=12)
    ax.set_ylabel("Exposed cases at or above threshold",labelpad=9)
    ax.legend(frameon=False,fontsize=10,loc="lower left")
    ax = fig.add_axes([.566,.236,.38,.425])
    ax.set_title("How much damping did the fit learn?",loc="left",pad=16,fontsize=13)
    paired = {}
    for r in data:
        row = paired.setdefault((r["seed"],r["policy"],r["system"]),{})
        row[r["model"]] = float(r["decay"])
        row["true"] = float(r["true_decay"])
    x,y,t = np.array([[r["projected"],r["proposals"],r["true"]] for r in paired.values()]).T
    assert len(x)==1728 and (y<x).all()
    for flag,c,label in ((t>1e-10,INK,"True damping"),(t<=1e-10,ACCENT,"Pure rotation")):
        ax.scatter(x[flag],y[flag],s=17,linewidths=0,alpha=.45,color=c,label=label)
    ax.plot([.001,.25],[.001,.25],ls="--",lw=1.2,c=MUTED)
    ax.set(xscale="log",yscale="log",xlim=(.001,.25),ylim=(.001,.25))
    for method in (ax.set_xticks,ax.set_yticks):
        method([.001,.002,.005,.01,.02,.05,.1,.2],[".001",".002",".005",".01",".02",".05",".10",".20"])
    ax.set_xlabel("Project first",labelpad=12)
    ax.set_ylabel("Average first",labelpad=12)
    ax.legend(loc="upper left",fontsize=10,frameon=False)
    for a in fig.axes:
        a.tick_params(labelsize=10,pad=7)
        a.minorticks_off()
        a.grid(color=RULE,lw=.8)
        a.set_axisbelow(True)
    finish(
        fig,"motifs_validation.png",
        "Left covers the 1,152 cases with the relevant information. Right includes all 1,728 fits and plots the mean negative trace per coordinate. All axes use log scales.",
    )


def switch_repeats():
    rr=read(OUT/"switch_repeat_bayes_replication/means.csv")
    rr=[r for r in rr if r["method"]=="bayes"]
    assert len(rr)==43 and all(r["draws"]=="256" for r in rr)
    fig=page(
        "Repeating a start helps until too few starts remain",
        "Fraction of the uncertainty about the rotation speed left after a fixed number of noisy measurements. Lower means easier to distinguish.",
        h=7.55,
    )
    palette=((4096,INK,"4,096 labels","o"),(16384,ACCENT,"16,384 labels","s"),(65536,WARM,"65,536 labels","^"))
    for j,label in enumerate(("Same two systems at every repeat count","Harder pair as more repeats are allowed")):
        ax=fig.add_axes([.08+.477*j,.223,.391,.413])
        ax.set_title(label,loc="left",fontsize=13,pad=16)
        for n,c,caption,m in palette:
            rows=[r for r in rr if int(r["n"])==n and int(r["cap"])==(int(r["repeats"]) if j else 1)]
            x=np.array([int(r["repeats"]) for r in rows])
            y=np.array([float(r["remaining"]) for r in rows])*100
            assert len(x)==(7 if n==4096 else 8)
            ax.plot(x,y,color=c,lw=2,marker=m,ms=6,mec="white",mew=.7,label=caption)
            if j:
                ax.plot(x,[100*float(r["lower_bound"]) for r in rows],color=c,ls="--",lw=1.4,alpha=.87)
        ax.set_xscale("log",base=2)
        ax.set_xticks([1,4,16,64,256,1024,4096,16384,65536],["1","4","16","64","256","1k","4k","16k","65k"])
        ax.set(xlim=(.7,94000),ylim=(-2,103),yticks=range(0,101,20))
        ax.set_yticklabels([f"{v}%" for v in range(0,101,20)])
        ax.tick_params(labelsize=10,pad=7)
        ax.set_xlabel("Measurements per starting point   ·   log scale",labelpad=13)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        if not j:
            ax.legend(loc="upper left",bbox_to_anchor=(-.022,1.4),ncol=3,frameon=False,fontsize=10.5,columnspacing=1.6)
        else:
            ax.text(245,57,"Dashed lines bound the mean\nuncertainty from below.",ha="center",color=MUTED,fontsize=11)
    finish(
        fig,"switch_repeats.png",
        "256 paired draws per design. Simultaneous 95% Monte Carlo intervals extend at most 12.1 percentage points either way. Each pair shares the point at one reading.",
    )


def mixing_fit():
    rows = read(OUT / "mixing_replication/means.csv")
    by = {(r["panel"], r["model"]): r for r in rows}
    fig = page(
        "Updating from the current angle improves forecasts on mild controls",
        "Mean test RMSE across 32 systems after training on four commands. Every curve shown passed the training-length check on all 32.",
        h=7.3,
    )
    groups = (
        ("mild", "Mild controls", (
            ("liquid", "Liquid", INK, "o"),("static","Field at reset", WARM, "s"),
            ("field","Field at current state", "#7B5691", "^"),("tied","Tied",ACCENT,"D"))),
        ("strong", "Strong controls", (
            ("substeps","Four Euler steps", WARM, "s"),("second","Two harmonics", "#7B5691", "^"),
            ("tied","Tied", ACCENT,"D"))),
    )
    labels = ("id","eight","mixed","m24","m32","m48","m64","m96")
    xs=(4,8,16,24,32,48,64,96)
    for j, (panel,title,models) in enumerate(groups):
        ax=fig.add_axes([.078+.477*j,.216,.392,.432])
        ax.set_title(title,loc="left",pad=18,fontsize=13)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.axhline(1,color=MUTED,lw=1.05,ls=(0,(3,3)))
        for m,label,c,marker in models:
            r=by[panel,m]
            assert r["qualified"]=="32"
            y=[float(r[t]) for t in labels]
            ax.plot(xs,y,color=c,marker=marker,ms=6.3,mew=.8,mec="white",lw=2.1,label=label)
        ax.set(ylim=(-.045,1.505),yticks=np.arange(0,1.51,.25),xlim=(0,100),xticks=xs)
        ax.tick_params(labelsize=10,pad=6)
        ax.set_xlabel("Commands at test time",labelpad=11)
        ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.028,1.335),ncol=len(models),fontsize=10.1,handletextpad=.45,columnspacing=1.17,handlelength=1.5)
        if not j:
            ax.text(31,.29,"SwiGLU tracks Liquid within 0.003 RMSE.",color=INK,fontsize=10)
            assert max(abs(float(by[panel,"liquid"][t])-float(by[panel,"swiglu"][t])) for t in labels)<.003
    finish(fig,"mixing_fit.png",
        "The dashed line marks the population error of zero. Tied uses one harmonic and the known coupling. No general model qualified on strong controls.")


def mixing_risk():
    rr = read(OUT/"mixing_identification_replication/means.csv")
    rows = {(r["method"],int(r["length"])):r for r in rr if r["panel"]=="strong"}
    assert len(rows)==81
    fig = page(
        "Averaging plausible trajectories extends the useful forecast",
        "32 systems with strong controls. All estimates use the same 32,768 noisy readings per system, each taken after just four commands.",
        h=7.4,
    )
    xs=(4,8,16,24,32,48,64,96)
    def get(name,key):
        return np.array([float(rows[name,n][key]) for n in xs])
    for j,label in enumerate(("Test MSE across all questions","Error of the point estimate by confidence")):
        ax=fig.add_axes([.076+.475*j,.214,.39,.436])
        ax.set_title(label,loc="left",pad=17,fontsize=13)
        ax.set(ylim=(-.035,2.05),xlim=(0,100),xticks=xs,yticks=[0,.5,1,1.5,2])
        ax.tick_params(labelsize=10,pad=6)
        ax.set_xlabel("Commands at test time",labelpad=10)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.axhline(1,color=MUTED,ls=(0,(3,3)),lw=1.1)
        if not j:
            for name,lbl,c,marker in (("warm","Point",INK,"o"),("gate","Cutoff",WARM,"^"),("soft","Soft","#7B5691","D"),("ensemble","32 trajectories",ACCENT,"s")):
                assert all(rows[name,n]["qualified"]=="32" for n in xs)
                ax.plot(xs,get(name,"mse"),color=c,marker=marker,lw=2,ms=6,mew=.7,mec="white",label=lbl)
            ax.annotate("0.473",xy=(48,.473),xytext=(58,.26),color=ACCENT,weight="bold",arrowprops=dict(arrowstyle="-",color=ACCENT))
            ax.legend(loc="upper left",bbox_to_anchor=(-.025,1.337),ncol=4,frameon=False,handlelength=1.6,columnspacing=1.3,fontsize=10)
        else:
            for field,lbl,c,mk in (("accepted","Kept by cutoff",ACCENT,"o"),("rejected","Set to zero by cutoff",WARM,"s")):
                xx=[n for n in xs if int(rows["warm",n]["n"])*256*min(float(rows["warm",n]["coverage"]),1-float(rows["warm",n]["coverage"]))>=32]
                yy=[float(rows["warm",n][field]) for n in xx]
                ax.plot(xx,yy,color=c,marker=mk,lw=2,ms=6,mew=.7,mec="white",label=lbl)
            ax.legend(loc="upper left",bbox_to_anchor=(-.025,1.337),ncol=2,frameon=False,handlelength=1.6,columnspacing=2,fontsize=10)
            ax.text(6,1.78,"Share kept at 48 steps",color=MUTED,fontsize=10.5)
            ax.text(6,1.51,f'{float(rows["warm",48]["coverage"]):.1%}',color=INK,fontsize=16,weight="bold")
    finish(fig,"mixing_risk.png",
        "Zero has population MSE 1. The right panel shows the original forecast before applying the cutoff, where both groups contain at least 32 questions.")


def mixing_precision():
    data=read(OUT/"mixing_precision/means.csv")
    by={(r["panel"],int(r["bits"]),int(r["length"])):r for r in data if r["subset"]=="all"}
    assert len(by)==36
    fig=page(
        "The same learned rule can give different answers in a batch",
        "One trajectory versus batches of 128 with identical weights and inputs. Each point covers 8,192 paths from 32 fitted Field models.",
        h=7.4,
    )
    x=np.array([2,4,8,16,24,32,48,64,96])
    for j,title in enumerate(("RMS difference for strong controls","Share above tolerance for strong controls")):
        ax=fig.add_axes([.084+.47*j,.216,.384,.431])
        ax.set_title(title,loc="left",pad=19,fontsize=13)
        for bits,c,lab,mk in ((32,WARM,"Single precision","o"),(64,ACCENT,"Double precision","s")):
            rows=[by["strong",bits,n] for n in x]
            y=[float(r["shape_fail"])/int(r["n"]) if j else float(r["difference"]) for r in rows]
            ax.plot(x,y,lw=2.1,marker=mk,ms=6,mec="white",mew=.8,color=c,label=lab)
        ax.set(xlim=(0,100),xticks=x[1:])
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=6)
        ax.set_xlabel("Commands at test time",labelpad=11)
        if not j:
            ax.set_yscale("log")
            ax.set(ylim=(1e-17,4),yticks=[1e-16,1e-12,1e-8,1e-4,1])
            ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.027,1.34),ncol=2,fontsize=10.5)
        else:
            ax.set(ylim=(-.025,1.02),yticks=np.arange(5)/4)
            ax.set_yticklabels([f"{v}%" for v in range(0,101,25)])
            ax.text(5,.80,"Mild controls stayed within both\ntolerances through 96 commands.",fontsize=10.5,color=MUTED)
            assert all(int(r["shape_fail"])==0 for r in by.values() if r["panel"]=="mild")
    finish(fig,"mixing_precision.png",
        "Absolute tolerance scales with one plus the magnitude of the batched output. The multiplier is 0.0001 in single precision and one billionth in double.")


def mixing_active():
    root = OUT / "mixing_active_replication"
    estimates = {(int(r["labels"]), r["policy"], int(r["cap"])): r for r in read(root / "fits.csv")}
    risk = {(int(r["labels"]), r["policy"], int(r["length"])): r
            for r in read(root / "means.csv") if r["cap"]=="16" and r["head"]=="soft"}
    assert len(estimates)==34 and len(risk)==120
    fig=page(
        "Choosing commands from earlier readings extends the forecast",
        "64 systems with noisy training labels and exact controls. Both methods use the same number of commands at each training budget.",
        h=7.55,
    )
    axes=[fig.add_axes([.077+.476*j,.221,.393,.457]) for j in range(2)]
    for j,(ax,title) in enumerate(zip(axes,("Median phase error in radians","Mean squared error after training up to length 16"))):
        ax.set_title(title,loc="left",pad=18,fontsize=12.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.tick_params(labelsize=10,pad=6)
        for m,c,mk in (("spread",WARM,"o"),("adaptive",ACCENT,"s")):
            for n,ls in ((32768,"-"),(4096,(0,(3,2)))):
                xs=(4,8,12,16) if not j else range(32,193,16)
                src,field=(estimates,"median") if not j else (risk,"mse")
                yy=[float(src[n,m,x][field]) for x in xs]
                assert all(int(src[n,m,x]["draws"])==64 for x in xs)
                ax.plot(xs,yy,label=f"{m.title()}   {n:,} labels",lw=2,ls=ls,color=c,
                        marker=mk,ms=6.3,mec="white" if n==32768 else c,mew=1,
                        mfc=c if n==32768 else "white")
        if not j:
            ax.set_yscale("log")
            ax.set(xticks=xs,ylim=(7e-12,2e-3),yticks=[10.**i for i in range(-11,-2,2)])
            ax.set_xlabel("Maximum training length",labelpad=12)
        else:
            ax.set(xlim=(27,197),xticks=range(32,193,32),ylim=(-.055,1.072),yticks=np.arange(5)/4)
            ax.set_xlabel("Test length in commands",labelpad=12)
            ax.axhline(1,color=MUTED,ls=(0,(3,3)),lw=1)
            ax.axvline(128,color=MUTED,ls=(0,(3,3)),lw=1,zorder=0)
            ax.legend(loc="upper left",frameon=False,fontsize=10.2,handlelength=2.35,
                      bbox_to_anchor=(.003,.932),labelspacing=.63)
    finish(fig,"mixing_active.png",
           "Both policies fit four phases in a known system. Spread uses random centers. Adaptive updates them after each length. Zero has population MSE 1.")


def mixing_grid():
    root = OUT / "mixing_grid_replication"
    phases={r["policy"]:float(r["median"]) for r in read(root/"fits.csv") if r["labels"]=="32768"}
    risk={r["policy"]:float(r["mse"]) for r in read(root/"means.csv")
          if r["labels"]=="32768" and r["head"]=="soft" and r["length"]=="128"}
    assert len(phases)==len(risk)==26
    fig=page(
        "The same four directions can give very different forecasts",
        "64 systems and 32,768 readings apiece. Track simulates the next sequence. Snap rounds the phase estimate once per sequence.",
        h=7.55,
    )
    bits=(2,3,4,6,8,12,16,20,24,28,32)
    for j,(data,title) in enumerate(((phases,"Median phase error in radians"),(risk,"Forecast MSE at 128 commands"))):
        ax=fig.add_axes([.084+.47*j,.221,.385,.448])
        ax.set_title(title,loc="left",pad=18,fontsize=13)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.tick_params(labelsize=10,pad=6)
        for m,c,mk in (("snap",WARM,"o"),("track",ACCENT,"s")):
            y=[data[f"{m}{b}"] for b in bits]
            ax.plot(bits,y,label=m.title(),lw=2,marker=mk,ms=6.4,mec="white",mew=.85,color=c)
        ax.axhline(data["adaptive"],label="Unrestricted",ls=(0,(3,3)),lw=1.15,color=INK,zorder=1)
        ax.set(xlim=(.9,33), xticks=[2,4,8,12,16,20,24,28,32])
        ax.set_xlabel("Bits per control angle",labelpad=11)
        if not j:
            ax.set_yscale("log")
            ax.set(ylim=(8e-12,3e-6),yticks=[10.**i for i in range(-11,-5)])
            ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.025,1.31),ncol=3,
                      fontsize=10.4,handlelength=1.9,columnspacing=1.8)
        else:
            ax.set(ylim=(-.022,1.005),yticks=np.arange(0,1.01,.2))
            ax.text(17,.847,"Four directions",fontsize=10.5,color=MUTED)
            ax.text(17,.728,f'{risk["snap2"]:.3f}  →  {risk["track2"]:.3f}',fontsize=16,color=INK,weight="bold")
    finish(fig,"mixing_grid.png",
           "All commands are fixed before the apparatus runs. Each training sequence has at most 16 commands. The controller can compute in double precision.")


def mixing_jitter():
    root=OUT/"mixing_jitter_replication"
    risks={(int(r["cap"]),r["policy"],int(r["length"])):float(r["mse"]) for r in
           read(root/"means.csv") if r["head"]=="soft"}
    assert len(risks)==45*15
    fig=page(
        "Small errors in training commands shorten the forecast",
        "64 systems with 32,768 noisy readings apiece. Each training command has an unobserved angular error. Commands at test time are exact.",
        h=7.55,
    )
    for j,title in enumerate(("Prediction MSE with 0.0001 radians of jitter","MSE at 96 commands as training length rises")):
        ax=fig.add_axes([.076+.476*j,.222,.398,.434])
        ax.set_title(title,loc="left",pad=18,fontsize=12.4)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=6)
        if j==0:
            xs=range(16,193,16)
            for m,label,c,mk in (("naive4","Ignore jitter",WARM,"o"),("stop4","Stop early",INK,"^"),
                                 ("repeat4","Repeat",ACCENT,"s"),("exact","No jitter",MUTED,"D")):
                yy=[risks[16,m,x] for x in xs]
                ax.plot(xs,yy,label=label,lw=2,marker=mk,ms=6.5,mec="white",mew=.85,color=c)
            ax.axhline(1,color=MUTED,ls=(0,(3,3)),lw=1,zorder=1)
            ax.set(xlim=(10,198),xticks=range(32,193,32),ylim=(-.055,2),yticks=np.arange(5)/2)
            ax.set_xlabel("Test length after training up to 16",labelpad=12)
            ax.legend(loc="upper left",bbox_to_anchor=(-.03,1.34),ncol=4,frameon=False,
                      handlelength=1.5,columnspacing=1.26,handletextpad=.48,fontsize=10.2)
        else:
            caps=(8,16,32,64)
            for p,c,mk in ((2,WARM,"o"),(4,INK,"^"),(6,ACCENT,"s")):
                for m,ls in (("stop","--"),("repeat","-")):
                    yy=[risks[k,m+str(p),96] for k in caps]
                    ax.plot(range(4),yy,color=c,ls=ls,marker=mk,lw=2,ms=6.5,
                            mec=c if m=="stop" else "white",mfc="white" if m=="stop" else c,mew=.85)
                ax.text(3.16,yy[-1],r"$10^{-"+str(p)+r"}$ rad",va="center",fontsize=10.5,color=c)
            ax.set(ylim=(-.04,1.04),yticks=np.arange(5)/4,xlim=(-.14,3.88),xticks=range(4),xticklabels=caps)
            ax.set_xlabel("Maximum training length",labelpad=12)
            for ls,lab in (("--","Stop early"),("-","Repeat")):
                ax.plot([],[],ls=ls,lw=2.1,color=INK,label=lab)
            ax.legend(loc="upper left",bbox_to_anchor=(-.03,1.34),ncol=2,frameon=False,
                      handlelength=2.6,columnspacing=1.8,fontsize=10.2)
    finish(fig,"mixing_jitter.png",
           "Zero has expected MSE 1. Stop can use fewer commands. Repeat spends the remaining budget on the first movement before amplifying the response.")


def encoder_starts():
    root=OUT/"encoders_replication"
    old={r["model"]:r for r in read(root/"means.csv") if r["panel"]=="sign" and r["policy"]=="four"}
    gaps=[r for r in read(root/"contrast_seeds.csv") if r["panel"]=="sign" and
          r["model"]=="head_liquid" and r["control"]=="lift_liquid" and
          r["policy"]==r["reference"]=="four"]
    assert len(old)==17 and len(gaps)==32
    fig=page(
        "The effect of reset features reverses when commands change",
        "The same two Liquid models on 32 matched draws. Lift sees the reset features in its first token. Head uses them directly in its final prediction.",
        h=7.55,
    )
    for j,(key,title) in enumerate((("outer","Change the starting range"),("joint","Change the starting range and commands"))):
        ax=fig.add_axes([.073+.476*j,.219,.394,.455])
        ax.set_title(title,loc="left",pad=18,fontsize=12.5)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=6)
        yy=[float(r[key]) for r in gaps]
        assert all(v>0 if j==0 else v<0 for v in yy)
        color=ACCENT if j==0 else WARM
        ax.bar(range(1,33),yy,width=.8,color=color)
        mu=np.mean(yy)
        ax.axhline(mu,color=INK,ls=(0,(3,3)),lw=1.25)
        ax.set(xticks=[1,8,16,24,32],xlim=(0,33))
        ax.set_xlabel("Paired draw",labelpad=11)
        ax.text(.0,1.21,f"Mean RMSE reduction from Head    {mu:+.3f}",color=color,fontsize=11,weight="bold",transform=ax.transAxes)
    finish(fig,"encoder_starts.png",
           "Sign systems trained on the order covering every reduced four-letter pattern. Positive bars favor Head. The same 32 draws appear in each panel.")


def encoder_fit():
    root=OUT/"encoders_identification_replication"
    groups={(r["model"],r["panel"],r["policy"]):float(r["probe"]) for r in read(root/"means.csv")}
    assert len(groups)==180
    fig=page(
        "Which commands reveal the rule in an unknown coordinate system?",
        "Learn both coordinates and motion from one reading per trajectory. Each point averages 32 draws of the paired systems.",
        h=7.55,
    )
    for j,kind in enumerate(("clean","noisy")):
        ax=fig.add_axes([.087+.475*j,.224,.387,.43])
        title=("Clean training labels","Training noise with standard deviation 0.1")[j]
        ax.set_title(title,loc="left",pad=18,fontsize=12.5)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=6)
        ax.set(xlim=(-.18,2.18),xticks=[0,1,2],xticklabels=["Two","Three","Four"])
        ax.set_xlabel("Training order",labelpad=10)
        for i,(panel,c,mk,label) in enumerate((("sign",WARM,"o","Sign"),("damping",ACCENT,"s","Damping"),("dense",INK,"^","General"))):
            y=[groups[kind+"_warm",panel,x] for x in ("two","three","four")]
            ax.plot(np.arange(3)+.047*(i-1),y,label=label,color=c,marker=mk,lw=2,ms=7,mec="white",mew=.9)
        ax.set_yscale("log")
        if j:
            ax.set(ylim=(.01,1),yticks=[.01,.02,.05,.1,.2,.5,1])
            ax.set_yticklabels([".01",".02",".05",".10",".20",".50","1"])
        else:
            ax.set(ylim=(1e-8,2),yticks=[1e-8,1e-6,1e-4,1e-2,1])
            ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.025,1.34),ncol=3,fontsize=10.4)
    finish(fig,"encoder_fit.png",
           "Probe RMSE, with a different log scale in each panel. All orders match command counts and adjacent pairs. Sign requires CAB and damping requires CABA.")


def mixing_twins():
    root=OUT/"mixing_twins_replication"
    data=read(root/"means.csv")
    assert len(data)==414 and all(int(r["n"])==32 for r in data)
    rows={(r["panel"],r["model"],int(r["t"])):r for r in data if r["changed"]=="pair"}
    fig=page(
        "A short test can be passed while ignoring the commands",
        "Hold the starting angles and final question fixed, then replace all four commands. Each point averages 32 systems.",
        h=7.55,
    )
    order=["swiglu","gru","liquid","cfc","axes","radii","additive","frozen","free","tied"]
    labels=["SwiGLU","GRU","Liquid","CfC","Axes","Radii","Additive","Frozen","Free","Tied"]
    for j,(key,title) in enumerate((("rmse","Ordinary prediction error"),("fraction","Fraction of change explained"))):
        ax=fig.add_axes([.119+.455*j,.202,.358,.514])
        ax.set_title(title,loc="left",pad=18,fontsize=12.5)
        ax.set(xlim=(-.028,1.045),ylim=(9.6,-.6),yticks=range(10),yticklabels=labels)
        ax.grid(axis="x",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=5,length=0)
        x=np.array([[float(rows[p,m,4][key]) for m in order] for p in ("mild","strong")])
        y=np.arange(10)
        ax.hlines(y,x[0],x[1],color=RULE,lw=2)
        ax.scatter(x[0],y-.09,c=ACCENT,s=62,label="Mild",edgecolor="white",zorder=3)
        ax.scatter(x[1],y+.09,c=WARM,s=53,label="Strong",edgecolor="white",marker="D",zorder=3)
        if j==0:
            ax.legend(frameon=False,loc="upper right",bbox_to_anchor=(1.01,1.156),ncol=2,fontsize=10.4)
        else:
            ax.axvline(.10,ls="--",color=INK,lw=1)
        ax.set_xlabel(("RMSE, lower is better","Response score, higher is better")[j],labelpad=11)
    finish(fig,"mixing_twins.png",
           "Axes and Radii are analytic controls. Additive uses the true phases. The dashed line marks the minimum response score of 0.10.")


def mixing_width():
    data=read(OUT/"mixing_tail"/"comparison.csv")
    assert len(data)==2813
    rows={(int(r["rank"]),int(r["t"])):r for r in data}
    ranks=[80,1088,16640,263168,1050624]
    colors=["#a6a9b0","#638092",INK,ACCENT,WARM]
    fig=page(
        "Even a million fixed features lose half the signal by step 47",
        "Strong commands, exact equations, known parameters. Each new command can change every coefficient of a linear readout.",
        h=7.4,
    )
    ax=fig.add_axes([.084,.223,.63,.502])
    ax.set(xlim=(0,96),ylim=(-.015,1.025),xticks=np.arange(0,97,16))
    ax.grid(axis="y",color=RULE,lw=.8)
    ax.set_axisbelow(True)
    ax.set_title("Best possible mean squared error",loc="left",pad=15,fontsize=12.5)
    ax.set_xlabel("Number of commands",labelpad=11)
    ax.tick_params(labelsize=10,pad=5,length=0)
    ax.axhline(.5,ls="--",color=MUTED,lw=1)
    for rank,color in zip(ranks,colors,strict=True):
        xx=np.arange(97)
        yy=np.array([[float(rows[rank,t][k]) for t in xx] for k in ("lower","linear_upper")])
        ax.fill_between(xx,*yy,color=color,alpha=.6)
        ax.plot(xx,yy.mean(0),color=color,lw=2.4,label=f"{rank:,}")
        k=int(np.argmax(yy[0]>=.5))
        assert k==np.argmax(yy[1]>=.5)
        ax.plot(k,yy[:,k].mean(),marker="o",ms=8,mec="white",color=color)
        ax.text(k+.18,.427,str(k),ha="left",color=color,weight="bold",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",pad=.15))
    ax.legend(frameon=False,loc="center left",bbox_to_anchor=(1.076,.56),title="Features of the start",title_fontsize=11,fontsize=11,labelspacing=1.05)
    finish(fig,"mixing_width.png",
           "Dots mark the first step with MSE at least 0.5. Lines use the midpoint of the numerical bounds. The maximum interval width is 0.0086.")


def mixing_orders():
    data=read(OUT/"mixing_orders"/"bounds.csv")
    assert len(data)==4288
    fig=page(
        "How many commands have to interact to explain half the signal?",
        "Every term in the prediction has access to the starting point, the final question and a subset of the commands.",
        h=7.55,
    )
    names=[("mild","Mild commands",ACCENT),("strong","Strong commands",WARM)]
    for j,(panel,title,color) in enumerate(names):
        ax=fig.add_axes([.081+.477*j,.206,.389,.488])
        ax.set_title(title,loc="left",pad=18,fontsize=12.5)
        ax.set(xticks=[0,16,32,48,64],yticks=[0,16,32,48,64],xlim=(0,65),ylim=(-2,67))
        ax.grid(color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10,pad=6)
        ax.set_xlabel("Number of commands",labelpad=9)
        if not j:
            ax.set_ylabel("Interaction order",labelpad=9)
        curves=[]
        for t in range(1,65):
            group=[r for r in data if r["panel"]==panel and int(r["t"])==t]
            assert [int(r["order"]) for r in group]==list(range(t+1))
            curves.append([[next(int(r["order"]) for r in group if float(r[k])>=p) for k in ("upper","lower")] for p in (.1,.5,.9)])
        y=np.array(curves)
        x=np.arange(1,65)
        ax.fill_between(x,y[:,0,0],y[:,2,1],color=color,alpha=.15)
        ax.plot(x,x,ls="--",color=MUTED,lw=1.2)
        ax.plot(x,y[:,1].mean(axis=1),color=color,lw=2.5)
        for n in (16,32,48,64):
            k=y[n-1,1,0]
            assert k==y[n-1,1,1]
            ax.scatter(n,k,s=54,edgecolor="white",c=color,zorder=3)
            ax.annotate(str(k),(n,k),xytext=(-6,9),textcoords="offset points",ha="right",color=color,weight="bold",fontsize=11)
    finish(fig,"mixing_orders.png",
           "The line marks 50% of target power. Shading extends from 10% to 90%, including numerical uncertainty. The dashed line uses every command.")


def impact():
    data=read(OUT/"impact_replication"/"means.csv")
    assert len(data)==162 and all(int(r["n"])==32 for r in data)
    rows={(r["panel"],r["model"]):r for r in data if r["design"]=="iid"}
    fig=page(
        "Evaluating motion at the current position changes the forecast",
        "Trained on four commands with one noisy final reading per example. Mean RMSE over 32 systems, lower is better.",
        h=7.65,
    )
    labels=["Raw Liquid","Fixed Liquid","Live Liquid","Live SwiGLU","Live GRU","Live CfC","Live table","Tied"]
    order=["raw_liquid","fixed_liquid","live_liquid","live_swiglu","live_gru","live_cfc","table_live","tied"]
    for j,(panel,xmax) in enumerate((("mild",.8),("strong",1.5))):
        ax=fig.add_axes([.136+.452*j,.19,.338,.525])
        ax.set_title(panel.title()+" commands",loc="left",pad=17,fontsize=12.7)
        ax.set(xlim=(-xmax*.035,xmax*1.07),ylim=(7.62,-.6),yticks=range(8),yticklabels=labels)
        ax.grid(axis="x",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10.4,pad=5,length=0)
        x,y=np.array([[float(rows[panel,m][k]) for m in order] for k in ("id","mixed")])
        h=np.arange(len(order))
        ax.hlines(h,x,y,color=RULE,lw=2)
        ax.scatter(x,h,c=ACCENT,s=55,label="4 steps",edgecolor="white",zorder=3)
        colors=[WARM if int(rows[panel,m]["eligible"])==32 else "white" for m in order]
        ax.scatter(y,h,c=colors,s=43,label="16 steps",edgecolor=WARM,marker="D",zorder=3)
        if j==0:
            ax.legend(frameon=False,loc="upper right",bbox_to_anchor=(1.03,1.16),ncol=2,fontsize=10.4)
        ax.set_xlabel("Prediction error",labelpad=10)
    finish(fig,"impact.png",
           "Hollow diamonds mark a failure to meet both short tests on all systems. Fixed uses the start. Live uses the predicted position at every step.")


def impact_reduction():
    data=read(OUT/"impact_reduction_replication"/"means.csv")
    assert len(data)==1584 and all(int(r["n"])==32 for r in data)
    rows={(r["model"],r["head"],int(r["t"])):r for r in data
        if r["design"]=="iid" and r["test"]==r["panel"]=="strong"}
    fig=page(
        "What survives when the trained network is reduced to a table?",
        "32 systems, Strong commands, independent test pairs. All reductions use the same frozen weights and no new training labels.",
        h=7.55,
    )
    stages=["native","mean","block","circle","unit"]
    labels=["Original","Average over history","Choose moving axis","Fit a circle","Set radius to one"]
    series=[("live_liquid","Liquid",ACCENT,"o"),("live_swiglu","SwiGLU",WARM,"D"),("table_live","Live table",INK,"s")]
    for j,t in enumerate((16,32)):
        ax=fig.add_axes([.169+.43*j,.205,.305,.497])
        ax.set_title(f"{t} steps",loc="left",pad=18,fontsize=12.5)
        ax.set(ylim=(4.55,-.55),yticks=range(len(stages)),yticklabels=labels)
        ax.grid(axis="x",color=RULE,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10.4,pad=5,length=0)
        for idx,(m,label,col,shape) in enumerate(series):
            points=[rows.get((m,key,t)) for key in stages]
            if m=="table_live":
                points[1]=points[0]
            assert all(int(r["qualified"])==32 for r in points)
            x=[float(r["rmse"]) for r in points]
            y=np.arange(len(x))+(idx-1)*.142
            ax.plot(x,y,color=col,lw=1.5,marker=shape,ms=7,mec="white",label=label)
        ax.set_xlim(left=0)
        if j==0:
            ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(.335,1.166),ncol=3,fontsize=10.4)
        ax.set_xlabel("Prediction RMSE",labelpad=10)
    finish(fig,"impact_reduction.png",
           "Each row adds a constraint to the previous one. The original table has no history to remove. Lower is better. Horizontal scales differ.")


def mixing_sensitivity():
    data = read(OUT / "mixing_sensitivity" / "bounds.csv")
    rows = {(int(r["t"]), float(r["budget"])): r for r in data}
    assert len(rows) == len(data) == 1746
    fig = page(
        "A more precise start buys a longer forecast",
        "Strong commands with the exact dynamics. Both panels show the best attainable MSE under one restriction at a time.",
        h=6.6,
    )
    t = np.arange(65)
    for j, (key, title) in enumerate([
        ("noise_", "Gaussian start error of 1/D radians per angle"),
        ("", "RMS gradient in the starting angles at most D"),
    ]):
        ax = fig.add_axes([.076 + .477 * j, .22, .405, .44])
        ax.set_title(title, loc="left", pad=14, fontsize=12)
        ax.set(xlim=(0, 64), ylim=(-.015, 1.015), xticks=t[::8], yticks=np.arange(5) / 4)
        ax.grid(axis="y", color=RULE)
        ax.axhline(.5, ls=(0, (4, 3)), lw=1.2, c=MUTED)
        ax.set_xlabel("Commands after reset", labelpad=9)
        ax.tick_params(length=0, pad=6)
        for d, color in zip((4, 16, 64, 1024), (INK, WARM, ACCENT, "#705696")):
            lo, hi = (np.array([float(rows[i, d][key + k]) for i in t]) for k in ("floor", "ceiling"))
            assert np.all(lo <= hi + 1e-12)
            ax.fill_between(t, lo, hi, color=color, alpha=.27)
            ax.plot(t, lo, color=color, lw=2.15, label=f"D = {d:,}")
            ax.plot(t, hi, color=color, lw=1.1)
            if key:
                first = np.flatnonzero(lo > .5)[0]
                assert np.all(hi[:first] < .5)
                ax.scatter(first, .5, s=40, c=color, zorder=5, edgecolors="white")
                ax.text(first + .9, .438, str(first), color=color, fontsize=10)
        if j == 0:
            ax.legend(frameon=False, ncol=4, bbox_to_anchor=(.37, 1.31), loc="upper left", fontsize=10.5)
    finish(fig, "mixing_sensitivity.png",
           "Dots mark the first step above half the target variance. Shading spans numerical bounds. Always predicting zero has MSE 1.")


def curves_identification():
    items = read(OUT / "curves_identification_replication" / "means.csv")
    assert len(items) == 78 and all(int(r["n"]) == 32 for r in items)
    data = {(r["panel"], r["model"]): r for r in items}
    methods = [("cold", "Zero start", MUTED, "o"), ("smooth", "Filtered start", WARM, "s"),
               ("select", "Select and refit", ACCENT, "D")]
    fig = page(
        "Which frequencies are worth keeping?",
        "Same 32,768 noisy readings from four-command paths. Mean 16-command RMSE across 32 systems, with lower values preferred.",
        h=6.2,
    )
    for j, level in enumerate(("mild", "strong")):
        ax = fig.add_axes([.102 + .467*j, .221, .35, .427])
        ax.set_title(level.title() + " commands", loc="left", pad=13, fontsize=13)
        ax.set(yticks=[0,1,2],yticklabels=["Circle", "Ripple", "Loops"], ylim=(2.45, -.45))
        ax.grid(axis="x", color=RULE)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        for i, (m, label, color, mark) in enumerate(methods):
            group = [data[f"{law}_{level}", m] for law in ("circle", "ripple", "loops")]
            assert all(int(r["eligible"]) == 32 for r in group)
            x = [float(r["mixed"]) for r in group]
            y = np.arange(3) + (i-1)*.206
            ax.scatter(x, y, c=color, s=47, marker=mark, edgecolor="white", label=label, zorder=4)
            if i == 2:
                for a, b in zip(x, y):
                    ax.text(a + (.00155 if j==0 else .013), b, f"{a:.3f}", va="center", color=color, fontsize=10.5)
        ax.set_xlim(0, [.071,.61][j])
        ax.set_xlabel("Prediction RMSE", labelpad=9)
        if j == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(.33, 1.36), ncol=3, frameon=False, fontsize=10.7)
    finish(fig, "curves_identification.png",
           "Selection helped on Circle and Ripple. It hurt on Mild Loops and had little impact on Strong Loops. Horizontal scales differ.")


def curves_active():
    rows = read(OUT / "curves_active_replication" / "means.csv")
    assert len(rows) == 228 and all(int(r["n"])==32 for r in rows)
    data = {(r["law"], r["model"]): r for r in rows}
    fig = page(
        "How to spend 32,768 noisy readings",
        "At 64 grid points per type, changing which angle moves during calibration cuts forecast error. All pairs use 69,272 commands.",
        h=6.5,
    )
    t = np.array([4,8,16,24,32,48])
    cols = ["id", "eight", "mixed", "m24", "m32", "m48"]
    for j, law in enumerate(("circle", "ripple", "loops")):
        ax = fig.add_axes([.072+.314*j,.214,.264,.451])
        ax.set_title(law.title(),loc="left",pad=11,fontsize=13)
        ax.set(xlim=(1,50),ylim=(-.03,1.42),xticks=[4,16,24,32,48],yticks=[0,.3,.6,.9,1.2])
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
        for key, label, color, marker in [("repeat","Repeat",WARM,"s"),("stretch","Stretch",ACCENT,"o")]:
            row=data[law, f"32768_64_{key}_4"]
            assert int(row["eligible"])==32 and all(int(row["failed_gap_"+k])==0 for k in cols)
            assert float(row["tokens"]) == 69272
            y=np.array([float(row[c]) for c in cols])
            ax.plot(t,y,c=color,marker=marker,mec="white",lw=2.2,ms=7,label=label)
            ax.annotate(f"{y[2]:.3f}",(16,y[2]),xytext=(-9,10) if key=="repeat" else (7,-5),
                        textcoords="offset points",fontsize=10,color=color,ha="right" if key=="repeat" else "left")
        ax.set_xlabel("Test commands",labelpad=10)
        if j==0:
            ax.legend(ncol=2,loc="upper left",bbox_to_anchor=(1.17,1.32),frameon=False,fontsize=11)
    finish(fig,"curves_active.png",
           "Mean RMSE across 32 systems. Labels mark 16 steps. Both policies calibrate with up to four commands and one scalar answer per word.")


def mixing_kicks():
    rows = read(OUT / "mixing_kicks" / "means.csv")
    data = {(int(r["t"]), r["mode"], float(r["value"])): r for r in rows}
    assert len(data) == len(rows) == 871 and sum(r["overlap"] == "1" for r in rows) == 96
    fig = page(
        "When uncertainty enters more than once",
        "The system is known. The best possible forecast still loses accuracy when hidden shifts affect both angles along a path.",
        h=6.6,
    )
    t = sorted({k[0] for k in data})
    for j, (title, modes, limits) in enumerate([
        ("Critical noise at two times", [
            ("joint", .5, "Start and midpoint", WARM),
            ("joint_crossing", .5, "Threshold approximation", ACCENT),
            ("initial", 0, "Start alone", INK),
        ], (.45, .86)),
        ("Extra log precision of ν√m for m commands", [
            ("series", 1, "Every time", WARM),
            ("peak_crossing", 1, "Threshold approximation", ACCENT),
            ("initial", 1, "Start alone", INK),
        ], (.1, .76)),
    ]):
        ax = fig.add_axes([.07 + .48*j, .22, .405, .44])
        ax.set_title(title, fontsize=13, loc="left", pad=12)
        ax.set(xscale="log", ylim=limits, xlim=(3.6, 2380))
        marks = [4, 16, 64, 256, 1024, 2048]
        ax.set_xticks(marks, map(str, marks))
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.tick_params(pad=6)
        ax.set_xlabel("Commands", labelpad=9)
        for key, value, label, color in modes:
            sample = [data[m, key, value] for m in t]
            assert all(int(r["n"]) == 262144 for r in sample)
            lo, y, hi = [[float(r[k]) for r in sample] for k in ("low", "risk", "high")]
            ax.fill_between(t, lo, hi, color=color, alpha=.18, lw=0)
            ax.plot(t, y, color=color, label=label, lw=2.2)
            if color != ACCENT:
                ax.axhline(float(sample[0]["limit"]), color=color, ls=(0,(4,3)), lw=1.25, alpha=.8)
        ax.legend(frameon=False, loc="upper right", fontsize=10)
    finish(fig, "mixing_kicks.png",
           "MSE across 262,144 paths. Shading gives simultaneous 95% bounds. Dashes mark limits. The log growth scale ν is about .376.")


def curves_window():
    base = OUT / "curves_window_replication"
    items = read(base / "means.csv")
    assert len(items) == 150 and all(int(r["n"]) == 32 for r in items)
    rows = {r["model"]: r for r in items if r["law"] == "loops"}
    modes = [
        ("near_near", "Adjacent", WARM),
        ("pool_near", "Site only", "#996114"),
        ("near_pool", "Partner only", "#705696"),
        ("pool_pool", "Both", ACCENT),
        ("ideal_ideal", "True directions", MUTED),
    ]
    fig = page(
        "The direction used at many sites matters most",
        "Loops with up to eight calibration commands. We change where to pool neighboring measurements when estimating direction.",
        h=6.6,
    )
    ax = fig.add_axes([.17, .23, .32, .43])
    ax.set_title("256 locations per type", loc="left", pad=14, fontsize=13)
    for i, (key, label, color) in enumerate(modes):
        r = rows[f"131072_256_{key}_8"]
        assert int(r["eligible"]) == 32 and not int(r["failed_gap_mixed"])
        y = float(r["mixed"])
        ax.barh(i, y, color=color, height=.55)
        ax.text(y + .006, i, f"{y:.3f}", va="center", color=color, weight="bold")
    ax.set(yticks=range(5), yticklabels=[x[1] for x in modes], xlim=(0, .406), ylim=(4.55, -.55))
    ax.grid(axis="x", color=RULE)
    ax.tick_params(pad=6)
    ax.set_axisbelow(True)
    ax.set_xlabel("16-command RMSE", labelpad=10)
    ax = fig.add_axes([.569, .23, .38, .43])
    ax.set_title("Doubling resolution still hurts", loc="left", pad=14, fontsize=13)
    t = [4, 8, 16, 24, 32, 48]
    cols = ("id", "eight", "mixed", "m24", "m32", "m48")
    for n, color in [(256, ACCENT), (128, INK)]:
        r = rows[f"131072_{n}_pool_pool_8"]
        assert all(not int(r["failed_gap_" + k]) for k in cols)
        ax.plot(t, [float(r[k]) for k in cols], c=color, marker="o", mec="white", lw=2.2,
                label=f"Both, {n} locations")
    ax.set(xticks=t, yscale="log", ylim=(.0002, 1.22))
    ax.grid(axis="y", color=RULE)
    ax.minorticks_off()
    ax.tick_params(pad=6)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.set_xlabel("Test commands", labelpad=10)
    ax.set_ylabel("RMSE", labelpad=6)
    finish(fig, "curves_window.png",
           "Means over 32 systems with 131,072 noisy readings each. True directions use privileged information. Right panel uses a log scale.")


def curve_coupling():
    root = OUT / "curves_replication"
    rows = read(root / "contrasts.csv")
    fits = read(OUT / "velnorm_replication" / "means.csv")
    panels = ["circle", "ripple", "loops"]
    fig = page(
        "Restricting the motion rule helps long forecasts",
        "32 systems per condition   /   4 commands in training, 16 at test   /   mean error and separate numerical checks",
        5.9,
    )
    left = fig.add_axes((0.13, 0.21, 0.39, 0.47))
    right = fig.add_axes((0.69, 0.21, 0.26, 0.47))
    labels = []
    for i, name in enumerate(panels):
        for j, level in enumerate(("mild", "strong")):
            k = name + "_" + level
            y = 2 * i + j
            labels.append(name.title() + "   " + level)
            trial = next(
                r
                for r in rows
                if r["panel"] == k
                and r["metric"] == "mixed"
                and r["model"] == "cross7"
                and r["control"] == "full7"
            )
            a, b = float(trial["candidate"]), float(trial["baseline"])
            left.plot([a, b], [y, y], color=RULE, linewidth=3)
            for x, color in ((a, ACCENT), (b, WARM)):
                left.scatter(
                    x,
                    y,
                    color=color,
                    s=48,
                    zorder=3,
                    facecolor=color if trial["qualified"] == "32" else "white",
                )
            left.text(b + 0.045, y, f"{a:.3f} vs {b:.3f}", va="center", fontsize=9)
            result = next(
                r
                for r in fits
                if r["panel"] == k and r["model"] == "full_cap_base_liquid"
            )
            ok = int(result["eligible"])
            right.barh(y, 32, height=0.58, color=RULE)
            right.barh(y, ok, height=0.58, color=ACCENT)
            right.text(33, y, f"{ok}/32", va="center", fontsize=10)
    for ax in (left, right):
        ax.set_ylim(5.5, -0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, linewidth=0.7)
    left.set_yticks(range(6), labels, fontsize=10)
    left.set_xticks([0, 0.4, 0.8, 1.2, 1.6])
    left.set_xlim(-0.05, 1.83)
    left.set_title(
        "Cross7 (teal) vs Full7 (orange)   /   RMSE", fontsize=12, loc="left", pad=11
    )
    right.set_yticks(range(6), labels, fontsize=10)
    right.set_xticks([0, 8, 16, 24, 32])
    right.set_xlim(0, 40)
    right.set_title(
        "Capped liquid graft   /   eligible fits", fontsize=12, loc="left", pad=11
    )
    finish(
        fig,
        "curve_coupling.png",
        "The hollow pair missed the short-task gate. Every capped liquid fit passed the batch probe. Many still missed the short-task criteria.",
    )


def graft():
    data = read(OUT / "graft_contrasts.csv")
    panels = [
        ("dt2", "One update"),
        ("margin", "Increase from ID"),
        ("fine", "Three updates"),
    ]
    cases = [
        ("swiglu", "liquid", "SwiGLU → feedback"),
        ("gru", "liquid", "GRU → feedback"),
        ("power", "liquid", "Timed GRU → feedback"),
        ("affine", "liquid", "Affine → feedback"),
        ("unit", "power", "GRU, add elapsed time"),
        ("affine_const", "affine", "Affine, add elapsed time"),
        ("liquid_const", "liquid", "Feedback, add elapsed time"),
        ("constant", "two_stage", "Two-stage, add elapsed time"),
        ("swiglu", "swi_timed", "SwiGLU, time only"),
        ("swi_carry", "swi_decay", "SwiGLU carry, add time"),
        ("swi_feedback", "swi_liquid", "SwiGLU feedback, add time"),
        ("swi_decay", "swi_liquid", "SwiGLU decay, add feedback"),
        ("two_stage", "two_stage_both", "Two-stage, last → both"),
    ]
    fig = page(
        "What helps the Transformer on longer holds?",
        "Switching system   /   24 paired training draws   /   RMSE reduction after the change   /   positive favors the change",
        7,
    )
    for j, (metric, title) in enumerate(panels):
        ax = fig.add_axes((0.251 + 0.25 * j, 0.17, 0.211, 0.54))
        ax.axvline(0, color=INK, lw=0.85)
        for i, (a, b, _) in enumerate(cases):
            (item,) = [
                r
                for r in data
                if r["metric"] == metric and {r["control"], r["model"]} == {a, b}
            ]
            sign = 1 if item["control"] == a else -1
            mean = sign * float(item["benefit"])
            lo, hi = sorted(sign * float(item[k]) for k in ("low", "high"))
            good = int(item["direction"]) != 0
            c = (ACCENT if mean > 0 else WARM) if good else MUTED
            ax.plot([lo, hi], [i, i], color=c, lw=1.6, solid_capstyle="round")
            ax.scatter(
                mean, i, facecolors=c if good else "white", edgecolors=c, s=39, zorder=4
            )
        ax.set_ylim(len(cases) - 0.4, -0.6)
        ax.set_title(title, fontsize=12, loc="left", pad=12)
        ax.set_yticks(
            range(len(cases)),
            labels=[r[2] if j == 0 else "" for r in cases],
            fontsize=10,
        )
        ax.tick_params(axis="x", labelsize=9)
        ax.locator_params(axis="x", nbins=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.7)
    finish(
        fig,
        "graft.png",
        "Bars are paired 95% intervals. Filled points meet all criteria including Holm correction across 2,208 tests. Each panel has its own scale.",
    )


def graft_cost():
    rows = read(OUT / "graft_timing/means.csv")
    entries = {
        (r["model"], int(r["folds"])): (float(r["ms_128"]), float(r["rmse"]))
        for r in rows
    }
    raw = read(OUT / "graft_timing/scores.csv")
    scores = {
        (r["model"], int(r["seed"]), int(r["folds"])): float(r["rmse"])
        for r in raw
        if r["batch"] == "128"
    }
    assert len(entries) == 21 and len(scores) == 504
    assert all(v < scores[m, s, 3] for (m, s, n), v in scores.items() if n == 2)
    fig = page(
        "A second update helps every model. A third costs time and accuracy.",
        "Original switching simulation    /    24 paired fits per model    /    128 autonomous paths per timed batch    /    lower is better on both axes",
        6.65,
    )
    ax = fig.add_axes((0.09, 0.22, 0.54, 0.49))
    right = fig.add_axes((0.718, 0.22, 0.244, 0.49))
    ax.set_ylabel("Mean rollout RMSE", labelpad=10)
    ax.set_xlabel("Milliseconds for 24 commands", labelpad=8)
    ax.set_xlim(5.6, 32)
    ax.set_ylim(0.0035, 0.092)
    ax.set_yscale("log")
    ax.set_yticks(
        [0.005, 0.01, 0.02, 0.04, 0.08], [".005", ".010", ".020", ".040", ".080"]
    )
    ax.minorticks_off()
    ax.grid(axis="y", color=RULE, lw=0.9)
    right.set_title("Two updates per hold", fontsize=12, loc="left", pad=14)
    right.set_xlim(0, 0.031)
    right.set_ylim(-0.55, 6.6)
    right.set_xlabel("Mean rollout RMSE", labelpad=8)
    right.set_xticks([0, 0.01, 0.02, 0.03], ["0", ".01", ".02", ".03"])
    right.grid(axis="x", color=RULE, lw=0.9)
    for panel in (ax, right):
        panel.set_axisbelow(True)
    choices = [
        ("swiglu", "SwiGLU", INK),
        ("affine", "Affine", MUTED),
        ("two_stage_both", "Two-stage ×2", MUTED),
        ("two_stage", "Two-stage", MUTED),
        ("gru", "GRU", WARM),
        ("liquid", "Feedback", ACCENT),
        ("low_rank", "Low rank", "#6651a4"),
    ]
    for n, marker in enumerate(("o", "s", "^"), 1):
        ax.scatter(
            [],
            [],
            label=f"{n} update" + ("s" if n > 1 else ""),
            s=52,
            color=MUTED,
            marker=marker,
        )
    symbols = ax.legend(
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.013, 1.02),
        frameon=False,
        handletextpad=0.2,
        borderaxespad=0,
    )
    ax.add_artist(symbols)
    right.set_yticks(range(7), [a[1] for a in choices])
    for i, (m, label, col) in enumerate(choices):
        x, y = np.array([entries[m, n] for n in (1, 2, 3)]).T
        strong = col != MUTED
        ax.plot(
            x,
            y,
            color=col if strong else RULE,
            label=label if strong else None,
            lw=1.9 if strong else 1.2,
            zorder=2 if strong else 1,
        )
        for j, mark in enumerate(("o", "s", "^")):
            ax.scatter(
                x[j],
                y[j],
                s=67 if strong else 39,
                marker=mark,
                color=col,
                edgecolor="white",
                lw=0.6,
                zorder=4 if strong else 3,
            )
        right.hlines(i, 0, y[1], lw=2.2, color=col)
        right.scatter(y[1], i, s=55, color=col)
        right.text(
            y[1] + 0.001,
            i,
            f"{y[1]:.4f}".lstrip("0"),
            color=col,
            va="center",
            fontsize=10,
        )
    handles, titles = ax.get_legend_handles_labels()
    ax.legend(
        handles[3:],
        titles[3:],
        loc="upper right",
        ncol=2,
        handlelength=1.55,
        fontsize=10.5,
        frameon=True,
        edgecolor="white",
        columnspacing=1.25,
    )
    finish(
        fig,
        "graft_cost.png",
        "RTX PRO 6000 Blackwell with cached attention and recurrent state. Points are means over fits. Each time uses the median of seven measured rounds.",
    )


def recordings():
    from scripts.array_contrasts import CELLS, TYPES, baselines

    refs = baselines()
    means = {}
    for study in ("array_eval", "response_eval"):
        for r in read(OUT / study / "means.csv"):
            assert int(r["n"]) == 24
            mix = r["task"].split("_")[1]
            key = r["model"] + ("_rollout" if study == "array_eval" else "")
            assert (mix, key) not in means
            means[mix, key] = float(r["longer"])
    assert len(means) == 96
    fig = page(
        "A forecast from one observation on two recorded schedules",
        "Six post-change readings, 16 channels    /    one update every six seconds    /    each dot averages 24 fits    /    lower is better",
        6.7,
    )
    important = {
        "swiglu": (INK, "o", "SwiGLU"),
        "liquid": (WARM, "D", "Feedback"),
        "two_stage_both": (ACCENT, "s", "Two-stage ×2"),
        "constant_both": ("#705694", "^", "Its fixed clock"),
    }
    for i, (mix, title) in enumerate(
        (
            ("co", "CO schedule    /    64 events"),
            ("methane", "Methane schedule    /    61 events"),
        )
    ):
        ax = fig.add_axes((0.178 + 0.421 * i, 0.207, 0.365, 0.465))
        ax.set_title(title, loc="left", fontsize=14, pad=17)
        ax.set_xlim(0.06, 0.82)
        ax.set_xticks(np.arange(0.1, 0.81, 0.1))
        ax.set_xlabel("Test RMSE in training standard deviations", labelpad=9)
        ax.set_ylim(-0.6, 5.6)
        labels = [
            "One-step rollout",
            "Direct",
            "Direct + clock",
            "Direct + clock\n+ prior setting",
            "Hold first reading",
            "Curve regression",
        ]
        ax.set_yticks(np.arange(5, -1, -1), labels if i == 0 else [""] * 6)
        ax.tick_params(axis="y", pad=10)
        ax.grid(axis="x", color=RULE, lw=0.9)
        ax.axhline(1.5, color=RULE)
        ax.set_axisbelow(True)
        for j, method in enumerate(TYPES):
            y = 5 - j
            other = sorted(
                means[mix, m + "_" + method] for m in CELLS if m not in important
            )
            ax.scatter(
                other,
                y + np.linspace(-0.155, 0.155, len(other)),
                s=27,
                color="#aabac3",
                zorder=3,
            )
            for off, (m, (color, marker, _)) in zip(
                (0.245, 0.08, -0.085, -0.25), important.items(), strict=True
            ):
                ax.scatter(
                    means[mix, m + "_" + method],
                    y + off,
                    color=color,
                    marker=marker,
                    s=58,
                    edgecolor="white",
                    lw=0.6,
                    zorder=4,
                )
        for j, name in enumerate(("persist", "radial")):
            error = refs[mix, name]["longer"]
            ax.scatter(error, 1 - j, marker="|", color=INK, s=170, lw=2.5)
            ax.text(
                error + 0.02, 1 - j, f"{error:.3f}", va="center", fontsize=11, color=INK
            )
    for x, (color, marker, title) in zip(
        (0.18, 0.32, 0.47, 0.63, 0.79),
        [*important.values(), ("#aabac3", "o", "Eight others")],
        strict=True,
    ):
        fig.add_artist(
            plt.Line2D(
                [x],
                [0.766],
                color=color,
                marker=marker,
                ms=8,
                transform=fig.transFigure,
            )
        )
        fig.text(x + 0.012, 0.766, title, va="center", fontsize=11)
    finish(
        fig,
        "recordings.png",
        "Forecasts use one early sensor vector and known settings. The two chronological tests share a platform. Every fit contributes, including those that failed validation.",
    )


def calibration_pairs():
    from contexts import COUNT, META, episodes

    x, y = episodes("lag", 75087, 512)["longer"]
    cal = x[:2, 0, :META].reshape(2, COUNT, 4).numpy()
    assert np.array_equal(cal[0, :, [0, 1, 3]], cal[1, :, [0, 1, 3]])
    assert np.array_equal(x[0, :, META:], x[1, :, META:])
    future = y[:2, :, 0].numpy()
    fig = page(
        "Can twelve readings tell two devices apart?",
        "Paired simulations share every command and duration. The same switch setting speeds up one device and slows the other.",
        h=6.5,
    )
    ax = fig.add_axes([0.07, 0.235, 0.402, 0.437])
    ax.set_title("One pair with a delayed sensor", loc="left", pad=21, fontsize=14)
    ax.axvspan(0, 12.45, fc="#EFF4F6")
    ax.set_xlim(0.4, 26.45)
    ax.set_ylim(-0.61, 0.695)
    ax.set_yticks(np.arange(-0.6, 0.61, 0.3))
    ax.set_xticks([1, 6, 12, 15, 20, 26], ["1", "6", "12", "1", "6", "12"])
    ax.set_xlabel("Command number on each path", labelpad=9)
    ax.axhline(0, color=RULE, lw=1.1)
    ax.text(6.4, 0.568, "Observed", color=MUTED, ha="center", weight="bold")
    ax.text(20.5, 0.568, "To predict", color=MUTED, ha="center", weight="bold")
    for i, (col, mk) in enumerate(((INK, "o"), (WARM, "^"))):
        ax.plot(
            np.arange(1, 13),
            cal[i, :, 2],
            lw=1.9,
            color=col,
            marker=mk,
            ms=4,
            label=f"Device {i + 1}",
        )
        ax.plot(np.arange(15, 27), future[i], lw=1.9, color=col, marker=mk, ms=4)
    ax.axvline(13.6, ls=":", lw=1.5, color=MUTED)
    ax.text(
        13.6,
        -0.53,
        "Reset",
        ha="center",
        color=MUTED,
        fontsize=10,
        bbox={"fc": "white", "ec": "none", "pad": 1},
    )
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    ax = fig.add_axes([0.587, 0.235, 0.367, 0.437])
    ax.set_title("Error on longer commands", loc="left", pad=21, fontsize=14)
    rows = read(OUT / "context_pilot" / "fits.csv")
    ax.set_xlim(0, 1.56)
    ax.set_xticks(
        [0, 0.25, 0.5, 0.75, 1, 1.25], ["0%", "25%", "50%", "75%", "100%", "125%"]
    )
    ax.set_xlabel("RMSE relative to the best possible blind forecast", labelpad=9)
    ax.axvspan(0, 1, color="#EFF7F6")
    ax.axvline(1, color=WARM, lw=1.6, ls=(0, (3, 3)))
    kinds = ["Direct", "Lag", "Valve", "Exchange"]
    ax.set_yticks(range(4), kinds)
    ax.set_ylim(3.6, -0.55)
    for i, k in enumerate(kinds):
        block = [r for r in rows if r["task"] == "context_" + k.lower()]
        values = [
            float(r["longer_ratio"])
            for r in block
            if not r["model"].startswith(("blind_", "dictionary", "informed"))
        ]
        ref = [float(r["longer_ratio"]) for r in block if r["model"] == "dictionary"]
        assert len(values) == 56 and len(ref) == 4
        hits = sum(v < 1 for v in values)
        assert hits == (56 if not i else 0)
        ax.plot([0.005, 1.3], [i, i], color=RULE, lw=1)
        ax.scatter(
            values,
            i + np.random.default_rng(23).uniform(-0.215, 0.215, len(values)),
            s=18,
            alpha=0.55,
            color=INK,
            lw=0,
            label=None if i else "Transformer fits",
        )
        ax.scatter(
            ref,
            i + np.linspace(-0.16, 0.16, 4),
            s=24,
            color=ACCENT,
            marker="D",
            lw=0,
            label=None if i else "Closest of 180 systems",
        )
        ax.text(
            1.55,
            i,
            f"{hits}/56",
            ha="right",
            va="center",
            fontsize=11,
            weight="bold",
            color=ACCENT if hits else MUTED,
        )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.225),
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=1.1,
        columnspacing=2.7,
    )
    finish(
        fig,
        "calibration_pairs.png",
        "Left shows the first Lag pair. Right shows 14 prompt models × 4 training draws. Counts give fits below the blind error floor.",
    )


def command_memory():
    rows = read(OUT / "memory_pilot" / "fits.csv")
    pairs = {(r["task"], r["model"], int(r["seed"])): float(r["longer"]) for r in rows}
    assert len(pairs) == len(rows) == 816 and all(r["passed"] == "1" for r in rows)
    fig = page(
        "A delayed reading alone did not predict the gain",
        "Lower error with one feedback update versus SwiGLU    /    each small point is a training draw    /    bars show medians",
        6.55,
    )
    for j, (law, title) in enumerate(
        (("lag", "Linear actuator"), ("valve", "Nonlinear valve"))
    ):
        ax = fig.add_axes([0.086 + 0.467 * j, 0.236, 0.39, 0.446])
        ax.set_title(title, loc="left", fontsize=14, pad=18)
        ax.set_xlim(-10, 110)
        ax.set_ylim(-151, 108)
        ax.axhspan(0, 108, color="#EBF6F4")
        ax.grid(axis="y", color=RULE, lw=0.9)
        ax.axhline(0, lw=1.2, color=INK)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Fraction of sensor in the measurement", labelpad=9)
        ticks = [-150, -100, -50, 0, 50, 100]
        ax.set_yticks(ticks, [f"{v:+d}%" if v else "Tied" for v in ticks])
        for mode, color, offset, mark in (
            ("keep", ACCENT, -3, "o"),
            ("reset", WARM, 3, "D"),
        ):
            for d in (0, 25, 50, 75, 100):
                same = d == 0 or law == "lag" and d == 50
                if same and mode == "reset":
                    continue
                t = f"mixsensor_{law}_{mode}{d}"
                gains = np.array(
                    [
                        100 * (1 - pairs[t, "liquid", s] / pairs[t, "swiglu", s])
                        for s in range(74198, 74202)
                    ]
                )
                assert min(gains) > -150
                x = d + (0 if same else offset)
                ax.scatter(
                    x + np.linspace(-1.6, 1.6, 4),
                    gains,
                    marker=mark,
                    color=color,
                    alpha=0.69,
                    lw=0,
                    s=31,
                    label=mode.title() if d == 25 else None,
                    zorder=3,
                )
                ax.plot(
                    [x - 2.5, x + 2.5],
                    [np.median(gains)] * 2,
                    color=color,
                    lw=3.4,
                    solid_capstyle="butt",
                    zorder=4,
                )
        if j == 0:
            ax.legend(
                ncol=2, loc="upper left", frameon=False, fontsize=11, handlelength=1.2
            )
        else:
            ax.text(
                0.025,
                0.92,
                "Feedback helps",
                transform=ax.transAxes,
                va="top",
                weight="bold",
                color=ACCENT,
            )
            ax.text(
                0.025,
                0.062,
                "SwiGLU helps",
                transform=ax.transAxes,
                va="bottom",
                weight="bold",
                color=MUTED,
            )
    finish(
        fig,
        "command_memory.png",
        "Reset erases hidden state at each switch. Identical cases appear once at 0% in both plots and at 50% in the linear case.",
    )


def calibration_basis():
    from statistics import fmean

    tables = {}
    for study in ("context_pilot", "context_basis"):
        for r in read(OUT / study / "fits.csv"):
            if r["task"] != "context_direct" and r["model"] not in (
                "informed",
                "dictionary",
            ):
                tables.setdefault(r["model"], []).append(r)
    assert all(len(v) == 12 for v in tables.values())

    def avg(m, key):
        return fmean(float(r[key]) for r in tables[m])

    fig = page(
        "Which Transformers can use calibration on longer commands?",
        "Three delayed systems    /    four training draws each    /    12 earlier measurements    /    12 new commands from rest",
        6.8,
    )
    labels = [
        ("swiglu", "SwiGLU", INK, "o"),
        ("gru", "GRU", "#76609A", "^"),
        ("affine", "Affine", MUTED, "v"),
        ("liquid", "Feedback", WARM, "D"),
        ("two_stage_both", "Two-stage ×2", ACCENT, "s"),
    ]
    ax = fig.add_axes([0.14, 0.239, 0.352, 0.434])
    ax.set_title("Fits below the blind error floor", loc="left", pad=20, fontsize=14)
    counts = []
    for m, _, _, _ in labels:
        counts.append(
            [
                sum(int(r[g + "_beats_bound"]) for r in tables[p + m])
                for p, g in (
                    ("", "longer"),
                    ("match_", "longer"),
                    ("ridge_", "longer"),
                    ("ridge_", "equal"),
                )
            ]
        )
    assert counts == [[0, 0, 0, 12]] + [[0, 0, 12, 12]] * 4
    for j, row in enumerate(counts):
        for i, n in enumerate(row):
            ax.add_patch(
                plt.Rectangle(
                    (i - 0.48, j - 0.47), 0.96, 0.94, fc=ACCENT if n else "#EEF2F5"
                )
            )
            ax.text(
                i,
                j,
                f"{n}/12",
                ha="center",
                va="center",
                weight="bold",
                color="white" if n else MUTED,
                fontsize=12,
            )
    ax.set_ylim(4.5, -0.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(range(4), ["Prompt", "Match", "Ridge", "Ridge\n2 updates"])
    ax.set_yticks(range(5), [label for _, label, _, _ in labels])
    ax.tick_params(axis="both", pad=8)
    ax.spines["bottom"].set_visible(False)
    ax = fig.add_axes([0.566, 0.239, 0.385, 0.434])
    ax.set_title("Ridge with one update per command", loc="left", pad=20, fontsize=14)
    ax.set_xticks(range(3), ["Ordinary", "Mild", "Longer"])
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20], ["0", ".05", ".10", ".15", ".20"])
    ax.set_xlim(-0.12, 2.92)
    ax.set_ylim(0, 0.203)
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    ax.tick_params(pad=7)

    def path(m, metric):
        return [avg("ridge_" + m, k + "_" + metric) for k in ("id", "mild", "longer")]

    blind = path("swiglu", "floor")
    ax.plot(range(3), blind, color=MUTED, lw=1.7, ls=(0, (3, 3)))
    ax.text(2.1, blind[-1], "Blind floor", color=MUTED, fontsize=10, va="center")
    for m, label, c, mk in labels:
        if m == "affine":
            continue
        p = path(m, "rmse")
        ax.plot(range(3), p, color=c, marker=mk, lw=2.4, ms=6)
        ax.text(2.1, p[-1], label, color=c, va="center", fontsize=10, weight="bold")
    ax.text(0, 0.195, "Mean RMSE", fontsize=10, va="top", color=MUTED)
    finish(
        fig,
        "calibration_basis.png",
        "Left uses the same long commands throughout. Two updates split each one in half. Match averages learned responses. Ridge fits a combination.",
    )


def tank_pilot():
    rows = [r for r in read(OUT / "tank_pilot.csv") if r["omit"] == "none"]
    models = [
        ("ridge_two_stage_both", "Two-stage ×2"),
        ("ridge_power", "Timed GRU"),
        ("ridge_standalone_liquid", "Standalone feedback"),
        ("ridge_cfc", "CfC"),
        ("ridge_gru", "GRU"),
        ("ridge_liquid", "Feedback"),
        ("pool", "392 physical models"),
        ("ridge_swiglu", "Ordinary Transformer"),
        ("init_ridge_two_stage_both", "Two-stage before training"),
    ]
    fig = page(
        "A forecast trained in simulation transfers unevenly to two tanks",
        "12 observed levels    /    next 3 pump settings known    /    10 repeats of one recorded schedule    /    4 training draws",
        6.8,
    )
    left = fig.add_axes([0.205, 0.225, 0.312, 0.436])
    right = fig.add_axes([0.604, 0.225, 0.339, 0.436])
    floor = float(rows[0]["floor"])
    for ax, title in ((left, "Joint error"), (right, "Error by sensor")):
        ax.set_title(title, loc="left", pad=27, fontsize=14)
        ax.set_ylim(len(models) - 0.4, -0.7)
        ax.set_yticks(
            np.arange(len(models)), [s for _, s in models] if ax == left else []
        )
        ax.set_xticks(np.arange(0.4, 1.61, 0.2))
        ax.grid(axis="y", color=RULE, lw=0.7, zorder=0)
        ax.axvline(1, color=MUTED, ls="--", lw=1)
        ax.tick_params(axis="y", labelsize=10, pad=8)
        ax.set_xlabel("RMSE divided by persistence error", labelpad=9)
        ax.set_xlim(0.22, 1.76)
    left.axvline(floor, color="#7A60A0", lw=1.25, zorder=0)
    left.text(floor, -0.95, "Blind floor", color="#7A60A0", ha="center", fontsize=10)
    for ax in (left, right):
        ax.text(1, -0.95, "Persistence", color=MUTED, ha="center", fontsize=10)
    right.text(
        0.47, -0.95, "Channel 1", color=ACCENT, ha="center", fontsize=10, weight="bold"
    )
    right.text(
        1.44, -0.95, "Channel 2", color=WARM, ha="center", fontsize=10, weight="bold"
    )
    for i, (key, _) in enumerate(models):
        d = np.array(
            [
                [float(r[k]) for k in ("hold", "h1", "h2")]
                for r in rows
                if r["model"] == key
            ]
        )
        assert len(d) == (1 if key == "pool" else 4)
        avg, x, y = d.mean(0)
        color = ACCENT if not i else INK
        left.scatter(
            d[:, 0],
            i + np.linspace(-0.12, 0.12, len(d)),
            color=color,
            s=21,
            alpha=0.45,
            zorder=3,
        )
        left.scatter(avg, i, color=color, marker="D", s=32, zorder=4)
        left.text(
            1.735,
            i,
            f"{avg:.3f}",
            ha="right",
            va="center",
            color=color,
            weight="bold" if not i else "normal",
            fontsize=10,
        )
        right.plot([x, y], [i, i], lw=1.2, color="#9EACB5", zorder=2)
        for p, c, h, s in ((x, ACCENT, "right", -1), (y, WARM, "left", 1)):
            right.scatter(p, i, color=c, s=42, zorder=3)
            right.text(
                p + s * 0.051, i, f"{p:.2f}", color=c, ha=h, va="center", fontsize=10
            )
    finish(
        fig,
        "tank_pilot.png",
        "Diamonds show mean error. Dots at left show individual draws. Channel 1 contributes 94% of the joint persistence squared error.",
    )


def schedule_map():
    table = {
        (r["task"], r["model"], r["metric"]): r
        for r in read(OUT / "schedule_contrasts.csv")
        if r["control"] == "swiglu" and not r["other"]
    }
    tasks = [
        "lag_hidden",
        "lag_visible",
        "lag_direct",
        "valve_hidden",
        "valve_visible",
        "valve_direct",
        "exchange_hidden",
        "exchange_visible",
        "spring_hidden",
        "spring_visible",
    ]
    labels = [name.replace("_", "   /   ").title() for name in tasks]
    fig = page(
        "Where does a recurrent sublayer improve a Transformer?",
        "Same training examples and updates    /    one prediction per hold    /    32 paired draws    /    positive values favor the graft over SwiGLU",
        7.8,
    )
    styles = [
        ("liquid", "Feedback", ACCENT, "o", -0.16),
        ("two_stage_both", "Two-stage in both blocks", WARM, "D", 0.16),
    ]
    for i, (metric, adjusted, title, unit, factor) in enumerate(
        (
            (
                "longer",
                "margin",
                "Forecasting a reading",
                "Decrease in long-interval RMSE",
                1,
            ),
            (
                "regret_longer",
                "regret_margin",
                "Choosing an order",
                "Decrease in extra error (% of attainable span)",
                100,
            ),
        )
    ):
        ax = fig.add_axes([0.187 + 0.417 * i, 0.201, 0.356, 0.427])
        ax.set_ylim(9.7, -0.7)
        ax.set_yticks(np.arange(10), labels if not i else [])
        ax.tick_params(axis="y", pad=11)
        ax.set_title(title, loc="left", fontsize=14, pad=13)
        ax.set_xlabel(unit, labelpad=10)
        ax.grid(axis="x", color=RULE, lw=0.7, zorder=0)
        for j in (2.5, 5.5, 7.5):
            ax.axhline(j, color=RULE, lw=1)
        ax.axvline(0, color=INK, lw=1.1)
        for model, name, color, style, offset in styles:
            for j, key in enumerate(tasks):
                r, change = (
                    table["schedule_" + key, model, k] for k in (metric, adjusted)
                )
                good = int(r["qualified"]) == int(change["qualified"]) == 32
                assert int(r["n"]) == int(change["n"]) == 32
                firm = good and int(r["direction"]) * int(change["direction"]) == 1
                x, low, high = [
                    factor * float(r[k]) for k in ("benefit", "low", "high")
                ]
                y = j + offset
                ax.plot([low, high], [y, y], color=color, lw=1.5, zorder=2)
                ax.plot(
                    x,
                    y,
                    ls="none",
                    marker=style if good else "x",
                    ms=6.5,
                    color=color,
                    mew=1.5,
                    mfc=color if firm else "white",
                    zorder=3,
                )
            if not i:
                ax.plot([], [], color=color, marker=style, ms=7, lw=1.5, label=name)
        if not i:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.41, 1.166),
                ncol=2,
                frameon=False,
                handletextpad=0.5,
            )
        ax.margins(x=0.07)
    fig.text(
        0.589,
        0.716,
        "Filled when both tests pass in the same direction",
        color=MUTED,
        fontsize=11,
    )
    finish(
        fig,
        "schedule_map.png",
        "Bars give paired 95% intervals. The two tests compare long holds and the change from ordinary holds. × marks a failed ordinary accuracy check.",
    )


def history_choice():
    from plants import advance, coefficients
    from scripts.history_probe import pairs

    case = pairs("spring", 71327, 1)
    x, y = case["x"][1], case["truth"][1]
    goals = x[:, 0, 0, -1, 0]
    best = np.argmin(abs(y - goals[:, None, None]), axis=1)
    j = np.flatnonzero(best[:, 0] != best[:, 1])[0]
    assert j == 2 and np.array_equal(best[j], [1, 0])
    time = np.r_[0, np.cumsum(x[j, 0, 0, :8, 2])]
    time -= time[-1]
    goal = goals[j]
    fig = page(
        "The same reading can call for opposite corrections",
        "Simulated spring    /    eight measured commands    /    identical last command and reading    /    one long step to hold the current level",
        6.9,
    )
    ax = fig.add_axes([0.081, 0.208, 0.347, 0.458])
    ax.set_title(
        "Two histories and their best actions", loc="left", pad=15, fontsize=14
    )
    ax.axvline(0, color=RULE, lw=1.3)
    ax.axhline(goal, color=MUTED, lw=1.0, ls=":")
    ax.set(
        xlim=(-0.694, 1.138),
        ylim=(0.081, 0.521),
        xlabel="Time relative to the decision",
        ylabel="Spring position",
    )
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6], ["−0.6", "−0.3", "Now", "+0.3", "+0.6"])
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.text(-0.665, goal + 0.014, f"Goal  {goal:.3f}", fontsize=10, color=MUTED)
    ax.tick_params(axis="x", pad=8)
    for member, color, marker in [(0, ACCENT, "o"), (1, WARM, "D")]:
        a = best[j, member]
        seq = x[j, a, member]
        v = z = 0
        for idx, (reading, u, dt) in enumerate(seq):
            np.testing.assert_allclose(v, reading, atol=1e-12, rtol=0)
            t = np.linspace(0, dt, 40)
            vs, zs = advance("spring", v, z, u, 0, t, *coefficients("spring", 71327))
            if idx >= 5:
                ax.plot(
                    time[idx] + t, vs, color=color, lw=2.6, ls="--" if idx == 8 else "-"
                )
                ax.plot(time[idx], v, marker=marker, color=color, ms=6)
            v, z = vs[-1], zs[-1]
        assert abs(v - y[j, a, member]) < 1e-12
        for option in (a, 1 - a):
            target = y[j, option, member]
            label = "Raise" if option else "Lower"
            chosen = option == a
            ax.plot(
                dt,
                target,
                marker=marker,
                ms=7,
                mew=1.5,
                color=color,
                mfc=color if chosen else "white",
            )
            ax.text(
                dt + 0.055,
                target,
                label + (" ✓" if chosen else ""),
                va="center",
                color=color,
                weight="bold" if chosen else "normal",
                fontsize=11,
            )
    rows = {
        r["model"]: r
        for r in read(OUT / "history_means.csv")
        if r["task"] == "schedule_spring_hidden"
        and r["tail"] == "1"
        and r["grid"] == "longer"
    }
    assert len(rows) == 23 and all(int(r["passed"]) == 32 for r in rows.values())
    b = fig.add_axes([0.64, 0.208, 0.301, 0.458])
    b.set_title("Wrong correction across 32 draws", loc="left", fontsize=14, pad=15)
    order = [
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("affine", "Affine"),
        ("two_stage_both", "Two-stage"),
        ("power", "Timed GRU"),
        ("liquid", "Feedback"),
        ("filters", "Linear filters"),
        ("equation", "Fitted equation"),
    ]
    b.set(xlim=(0, 11.65), ylim=(7.65, -0.8), xlabel="Wrong direction  (%)")
    b.set_yticks(range(len(order)), [label for _, label in order])
    b.tick_params(axis="x", pad=8)
    b.tick_params(axis="y", pad=11)
    b.set_xticks(range(0, 11, 2))
    for i, (m, _) in enumerate(order):
        val = 100 * float(rows[m]["wrong"])
        col = ACCENT if m == "liquid" else MUTED if i >= 6 else INK
        b.barh(i, val, color=col, height=0.47)
        b.text(
            val + 0.19,
            i,
            f"{val:.2f}",
            va="center",
            fontsize=10,
            color=col,
            weight="bold" if m == "liquid" else "normal",
        )
    blind = 100 * float(rows["liquid"]["blind_error"])
    b.plot([blind, blind], [-0.56, 7.4], color=WARM, lw=1.6, ls="--")
    b.text(
        blind + 0.18,
        4.5,
        f"Without\nhistory\n≥ {blind:.2f}%",
        ha="left",
        va="center",
        color=WARM,
        fontsize=10,
    )
    finish(
        fig,
        "history_choice.png",
        "Left shows the first pair needing opposite actions on the first draw. Open marks give the other outcomes. Right uses all 4,096 pairs.",
    )


def splice_paths():
    from scipy.stats import t

    fig = page(
        "Replaying the last wait can improve the next decision",
        "Simulated spring   /   eight long waits   /   timed feedback Transformer   /   choose one long command to hold the current position",
        6.65,
    )

    def panel(study):
        groups = {}
        for k in "ab":
            for r in read(OUT / f"{study}_{k}_scores.csv"):
                if (
                    r["task"] != "schedule_spring_hidden"
                    or r["model"] != "liquid"
                    or r["grid"] != "longer"
                ):
                    continue
                if study == "pause" and (r["previous"] != "8" or r["goal"] != "hold"):
                    continue
                assert int(r["passed"]) == 1
                group = groups.setdefault(r["view"], {})
                assert r["seed"] not in group
                group[r["seed"]] = float(r["wrong"]) * 100
        assert all(
            len(g) == 32 and g.keys() == groups["measured"].keys()
            for g in groups.values()
        )
        return {v: np.array([g[s] for s in sorted(g)]) for v, g in groups.items()}

    a = fig.add_axes([0.082, 0.205, 0.306, 0.46])
    a.set_title("With the same measurements", loc="left", fontsize=14, pad=14)
    d = panel("pause")
    old, new = d["measured"], d["split"]
    assert (old > new).all()
    a.set(
        xlim=(-0.45, 1.45), ylim=(-0.4, max(old) + 1.1), ylabel="Wrong correction   (%)"
    )
    a.set_xticks([0, 1], ["One token", "Two halves"])
    a.tick_params(axis="x", pad=10)
    a.grid(axis="y", color=RULE, lw=0.7)
    for u, v in zip(old, new, strict=True):
        a.plot([0, 1], [u, v], color="#769da0", alpha=0.53, lw=1.1, marker="o", ms=3.3)
    a.plot([0, 1], [old.mean(), new.mean()], color=ACCENT, lw=3.5, marker="o", ms=8)
    for i, val in enumerate((old.mean(), new.mean())):
        a.text(
            -0.082 if i == 0 else 1.082,
            val,
            f"{val:.2f}%",
            weight="bold",
            color=ACCENT,
            ha="left" if i else "right",
            va="center",
            fontsize=13,
            bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=1),
        )
    a.text(
        0.985,
        0.975,
        "32 of 32 draws\nimproved",
        transform=a.transAxes,
        va="top",
        ha="right",
        color=ACCENT,
        fontsize=11,
        weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1),
    )
    d = panel("splice")
    views = [
        ("measured", "One token"),
        ("state", "Change only state"),
        ("context", "Change only context"),
        ("split", "Change both"),
        ("internal", "Two internal steps"),
        ("linear", "Linear midpoint"),
        ("stale", "Repeat old reading"),
    ]
    b = fig.add_axes([0.62, 0.205, 0.334, 0.46])
    b.set_title(
        "Separating state and context on new cases", loc="left", fontsize=14, pad=14
    )
    b.set_yticks(range(len(views)), [n for v, n in views])
    b.set_ylim(6.56, -0.6)
    b.tick_params(axis="y", pad=8)
    b.set_xlabel("Wrong correction   (%)", labelpad=8)
    b.grid(axis="x", color=RULE, lw=0.7)
    b.axhline(3.5, color=RULE)
    edge = 0
    for i, (v, _) in enumerate(views):
        x = d[v].mean()
        h = d[v].std(ddof=1) * t.ppf(0.975, 31) / np.sqrt(32)
        col = ACCENT if v in ("state", "split") else INK if i < 4 else MUTED
        b.errorbar(x, i, xerr=h, fmt="o", color=col, ms=7, lw=1.9, capsize=3)
        b.annotate(
            f"{x:.2f}%",
            (x + h, i),
            xytext=(7, 0),
            textcoords="offset points",
            color=col,
            weight="bold",
            fontsize=11,
            va="center",
        )
        edge = max(edge, x + h)
    b.set_xlim(0, edge * 1.22)
    finish(
        fig,
        "splice_paths.png",
        "Left shows 32 draws and the overall mean, with 128 histories per draw. Right uses 256 new histories per draw and 95% intervals on the means.",
    )


def horizon_choices():
    data = {
        (r["task"].split("_")[1], r["view"], r["model"]): r
        for r in read(OUT / "horizon_means.csv")
    }
    passed = {
        (r["task"].split("_")[1], r["view"], r["model"], r["metric"]): r["direction"]
        == "1"
        for r in read(OUT / "horizon_contrasts.csv")
        if r["control"] == "blind"
    }
    assert len(data) == 240 and len(passed) == 480
    arms = [
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("liquid_const", "Fixed\nfeedback"),
        ("power", "Timed\nGRU"),
        ("liquid", "Timed\nfeedback"),
        ("affine", "Timed\naffine"),
        ("two_stage_both", "Two-\nstage"),
        ("filters", "Linear\nfilters"),
        ("equation", "Fitted\nequation"),
        ("true_rate", "Scale true\nresponse"),
    ]
    fig = page(
        "When can a model use the deadline to change its choice?",
        "Chance of a mistake at either deadline (%)    /    32 draws per sensor    /    one goal and the same two settings at both deadlines",
        8.3,
    )
    a = fig.add_axes([0.038, 0.139, 0.934, 0.62])
    a.set(xlim=(-3.8, 10.16), ylim=(12.24, -1.83))
    a.axis("off")
    counts = np.zeros(len(arms), int)
    for j, (_, title) in enumerate(arms):
        a.text(
            j + 0.5,
            -1.24,
            title,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            weight="bold",
        )
    a.text(-3.75, -1.24, "Sensor", va="center", weight="bold")
    a.text(-2.58, -1.24, "History", va="center", weight="bold")
    a.text(
        -0.56,
        -1.24,
        "Fixed\nchoice ≥",
        ha="center",
        va="center",
        color=WARM,
        weight="bold",
    )
    for k, law in enumerate(("lag", "valve", "exchange", "spring")):
        a.text(-3.75, 3 * k + 1, law.title(), va="center", weight="bold", color=INK)
        a.axhline(3 * k - 0.50, color=RULE)
        for n, (view, label) in enumerate(
            [
                ("0_measured", "Ordinary"),
                ("8_measured", "Long"),
                ("8_split", "Long, split last"),
            ]
        ):
            i = 3 * k + n
            a.text(-2.58, i, label, va="center", fontsize=10.6)
            bound = 100 * float(data[law, view, "swiglu"]["mass"])
            a.text(
                -0.56,
                i,
                f"{bound:.2f}",
                va="center",
                ha="center",
                weight="bold",
                color=WARM,
            )
            for j, (m, _) in enumerate(arms):
                p = data[law, view, m]
                assert abs(float(p["mass"]) * 100 - bound) < 1e-10
                val = 100 * float(p["either"])
                ok = all(passed[law, view, m, s] for s in ("average", "either"))
                counts[j] += ok
                col = "#d7f1e9" if ok else "#f3f5f6"
                a.add_patch(
                    plt.Rectangle((j + 0.015, i - 0.46), 0.97, 0.92, color=col, lw=0)
                )
                a.text(
                    j + 0.50,
                    i,
                    ("<.01" if val < 0.005 else f"{val:.2f}") + (" ✓" if ok else ""),
                    fontsize=10.4,
                    ha="center",
                    va="center",
                    color="#005e55" if ok else INK,
                )
    a.axhline(11.54, color=RULE)
    a.text(-3.75, 12.32, "Passed both tests out of 12", weight="bold", va="center")
    for j, n in enumerate(counts):
        a.text(
            j + 0.50,
            12.32,
            str(n),
            va="center",
            ha="center",
            weight="bold",
            fontsize=13,
            color=ACCENT if n >= 11 else INK,
        )
    np.testing.assert_array_equal(counts, [3, 2, 4, 11, 11, 12, 12, 9, 12, 0])
    finish(
        fig,
        "horizon_choices.png",
        "✓  Both the paired error and the mean error beat the fixed-choice limits. The mean limit is half the value in orange. Histories share the same fits.",
    )


def response_selection():
    rows = [
        r
        for r in read(OUT / "response_decisions.csv")
        if r["task"].startswith("responsecurve_")
    ]
    arms = ("swiglu", "liquid", "two_stage_both")
    table = read(OUT / "response_contrasts.csv")
    means = {
        (r["task"], r["model"]): float(r["model_mean"])
        for r in table
        if r["group"] == "task"
        and r["metric"] == "longer"
        and r["control"] == "two_stage_both"
    }
    means.update(
        {
            (r["task"], r["control"]): float(r["control_mean"])
            for r in table
            if r["group"] == "task"
            and r["metric"] == "longer"
            and r["control"] == "two_stage_both"
        }
    )
    systems = list(dict.fromkeys(r["task"] for r in rows))
    assert len(rows) == 576 and len(systems) == 18
    fig = page(
        "A delayed response predicts many wins and misses nearly as many",
        "18 new conditions    /    32 training draws per row    /    the rule chooses between feedback and SwiGLU before training",
        9.6,
    )
    a = fig.add_axes([0.039, 0.145, 0.92, 0.595])
    a.set(xlim=(0, 1), ylim=(18.1, -2.1))
    a.axis("off")
    for x, title in zip(
        [0.299, 0.586, 0.673, 0.77, 0.86, 0.95],
        ["Mean\n$h_1/h_0$", "Found", "Missed", "SwiGLU", "Feedback", "Two-stage"],
        strict=True,
    ):
        a.text(x, -1.26, title, weight="bold", ha="center", va="center")
    a.text(0.002, -1.26, "Sensor", weight="bold", va="center")
    a.text(0.353, -1.26, "Sorted decisions", weight="bold", va="center")
    colors = (ACCENT, WARM, INK, RULE)
    totals = np.zeros(4, int)
    for i, t in enumerate(systems):
        b = [r for r in rows if r["task"] == t]
        assert len(b) == len({r["seed"] for r in b}) == 32
        y = i + 0.28 * (i // 6)
        _, law, name = t.split("_")
        if i % 6 == 0:
            a.axhline(y - 0.52, color=RULE)
            a.text(0.002, y, law.title(), weight="bold", va="center")
        label = (
            name.replace("keep", "") + "% sensor"
            if name.startswith("keep")
            else {"reset100": "Full reset", "half": "Half reset"}.get(
                name, name.title()
            )
        )
        a.text(0.113, y, label, va="center")
        a.text(
            0.299,
            y,
            f"{np.mean([float(r['ratio']) for r in b]):.2f}",
            va="center",
            ha="center",
            color=MUTED,
        )
        category = sorted(
            (2 * (r["win"] == "0") + (r["choice"] != "liquid")) for r in b
        )
        for j, kind in enumerate(category):
            a.add_patch(
                plt.Rectangle(
                    (0.353 + j * 0.0058, y - 0.327),
                    0.0052,
                    0.654,
                    color=colors[kind],
                    lw=0,
                )
            )
        n = np.bincount(category, minlength=4)
        totals += n
        for x, v, col in zip((0.586, 0.673), n[:2], colors[:2], strict=True):
            a.text(
                x,
                y,
                str(v),
                va="center",
                ha="center",
                weight="bold",
                color=col if v else MUTED,
            )
        scores = [means[t, m] for m in arms]
        for x, f in zip((0.77, 0.86, 0.95), scores, strict=True):
            a.text(
                x,
                y,
                f"{f:.4f}",
                ha="center",
                va="center",
                weight="bold" if f == min(scores) else "normal",
            )
    assert totals.tolist() == [249, 192, 7, 128]
    for x, c, n, title in zip(
        (0.043, 0.258, 0.459, 0.682),
        colors,
        totals,
        ("wins found", "wins missed", "false alarms", "correct rejections"),
        strict=True,
    ):
        fig.add_artist(
            plt.Rectangle((x, 0.093), 0.012, 0.016, transform=fig.transFigure, color=c)
        )
        fig.text(x + 0.020, 0.094, f"{n} {title}", size=11)
    finish(
        fig,
        "response_selection.png",
        "The rule requires a ratio above 1.25 and a small negative tail. Right columns show mean long-interval RMSE. Bold marks the lowest mean.",
    )


def deadlines_rank():
    stats = {
        (r["task"].split("_")[-1], r["model"], int(r["tail"])): r
        for r in read(OUT / "deadlines_means.csv")
        if r["grid"] == "longer"
    }
    tests = {
        (r["task"].split("_")[-1], r["model"], r["grid"], r["metric"]): r["direction"]
        == "1"
        for r in read(OUT / "deadlines_contrasts.csv")
        if r["control"] == "threshold" and r["tail"] == "0"
    }
    fig = page(
        "Can a model tell which pair will switch order?",
        "Both pairs agree now and at the short deadline. At the longer deadline only one of the pairs has reversed.",
        7.75,
    )
    arms = [
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("liquid_const", "Fixed feedback"),
        ("power", "Timed GRU"),
        ("affine", "Timed affine"),
        ("low_rank", "Low-rank"),
        ("liquid", "Timed feedback"),
        ("two_stage_both", "Two-stage"),
        ("filters", "Linear filters"),
        ("quadratic", "Quadratic filters"),
    ]
    assert len(stats) == 60 and len(tests) == 450
    for i, (task, title) in enumerate(
        [
            ("third", "Third   ·   primary"),
            ("average", "Average"),
            ("difference", "Difference"),
        ]
    ):
        a = fig.add_axes([0.17 + i * 0.274, 0.219, 0.234, 0.447])
        a.set(xlim=(-3, 124), ylim=(9.69, -0.74))
        a.set_yticks(range(len(arms)), [s for _, s in arms] if not i else [])
        a.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        a.set_title(title, pad=21, loc="left", size=13)
        a.axvline(50, ls="--", color=MUTED, lw=1)
        passed = []
        for j, (m, _) in enumerate(arms):
            v = stats[task, m, 0]
            r, s = [100 * float(v[t]) for t in ("reverse", "stable")]
            ok = tests[task, m, "ordinary", "wrong"] and all(
                tests[task, m, "longer", k]
                for k in ("wrong", "stable", "reverse", "either")
            )
            if ok:
                passed.append(m)
            a.hlines(j, 0, 100, color=RULE, lw=0.75)
            a.plot([r, s], [j - 0.105, j + 0.105], lw=1, color=MUTED)
            a.scatter(
                r,
                j - 0.105,
                s=45,
                c=WARM,
                zorder=3,
                label="Order reverses" if not j else None,
            )
            a.scatter(
                s,
                j + 0.105,
                s=40,
                marker="s",
                c=ACCENT,
                zorder=3,
                label="Order stays the same" if not j else None,
            )
            a.text(
                123,
                j,
                ("%.1f" % ((r + s) / 2)) + (" ✓" if ok else ""),
                color=ACCENT if ok else INK,
                weight="bold" if ok else "normal",
                size=10,
                ha="right",
                va="center",
            )
        a.text(123, -1.02, "Mean", color=MUTED, ha="right", size=10)
        if i == 0:
            a.legend(
                loc="upper left", bbox_to_anchor=(-0.046, -0.117), frameon=False, ncol=2
            )
        assert len(passed) == [2, 3, 5][i]
    fig.text(
        0.57,
        0.12,
        "✓   Passed the short test and all four long tests",
        weight="bold",
        color=ACCENT,
    )
    finish(
        fig,
        "deadlines_rank.png",
        "Percent wrong after one long update. Each method saw 128 matched problems per draw on 32 draws. The last command can differ between items.",
    )


def sign_return():
    rows = read(OUT / "inversion_a_scores.csv") + read(OUT / "inversion_b_scores.csv")
    means = {
        (r["task"][14:], r["model"], r["view"]): r
        for r in read(OUT / "inversion_means.csv")
    }
    assert len(rows) == 18432 and len(means) == 576
    fig = page(
        "Returning to a short wait can reverse the learned response",
        "Third stage of a simulated sensor    /    higher commands always produce higher readings    /    32 draws, 128 histories per draw",
        7.2,
    )
    a = fig.add_axes([0.083, 0.225, 0.386, 0.442])
    a.set_title("SwiGLU errors by training draw", loc="left", pad=20, size=13)
    a.set(xlim=(-0.5, 3.5), ylim=(-5, 105))
    a.set_yticks(range(0, 101, 25), [f"{z}%" for z in range(0, 101, 25)])
    a.set_xticks(range(4), ["None", "Last one", "All eight", "All eight,\nsplit last"])
    a.grid(axis="y", color=RULE)
    a.set_xlabel("Which previous waits were long?", labelpad=10)
    vals = {
        (r["view"], r["seed"]): float(r["short_inverted"])
        for r in rows
        if r["model"] == "swiglu" and r["task"].endswith("chain_third")
    }
    views = ["ordinary", "last", "long", "split"]
    seeds = sorted({s for _, s in vals})
    points = 100 * np.array([[vals[v, s] for v in views] for s in seeds])
    assert points.shape == (32, 4)
    for p in points:
        a.plot(p, lw=0.7, color="#8999a5", alpha=0.56, marker="o", ms=2)
    avg = points.mean(0)
    a.plot(avg, color=WARM, marker="o", lw=2.6)
    for j, y in enumerate(avg):
        a.text(
            j,
            y + 8,
            f"{y:.1f}%",
            size=11,
            ha="center",
            color=WARM,
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        )
    b = fig.add_axes([0.527, 0.225, 0.438, 0.442])
    b.set(xlim=(0, 1), ylim=(8.5, -1.45))
    b.set_title("After eight long waits", loc="left", pad=20, size=13)
    b.axis("off")
    for x, t in zip(
        (0.337, 0.544, 0.747, 0.934),
        ("Wrong\nsign", "Raw\nchoice", "With sign\nfixed", "After\nsplit"),
        strict=True,
    ):
        b.text(
            x, -1, t, va="center", ha="center", weight="bold", color=MUTED, size=10.5
        )
    arms = (
        ("swiglu", "SwiGLU"),
        ("gru", "GRU"),
        ("liquid_const", "Fixed clock"),
        ("affine", "Timed affine"),
        ("low_rank", "Low-rank"),
        ("liquid", "Feedback"),
        ("power", "Timed GRU"),
        ("two_stage_both", "Two-stage"),
    )
    for j, (m, t) in enumerate(arms):
        r = means["chain_third", m, "long"]
        z = means["chain_third", m, "split"]
        b.axhline(j - 0.46, color=RULE)
        b.text(
            0.001,
            j,
            t,
            va="center",
            weight="bold" if m in ("swiglu", "two_stage_both", "liquid") else "normal",
        )
        for x, val in zip(
            (0.337, 0.544, 0.747, 0.934),
            (r["short_inverted"], r["either"], r["sorted_either"], z["either"]),
            strict=True,
        ):
            b.text(
                x,
                j,
                f"{float(val):.2%}",
                va="center",
                ha="center",
                size=10.3,
                color=WARM if x < 0.4 else INK,
            )
    bound = float(r["mass"])
    b.axhline(7.52, color=RULE)
    b.text(
        0.001,
        8.25,
        f"Best fixed choice across deadlines   {bound:.2%} errors",
        weight="bold",
        color=ACCENT,
        size=11,
    )
    finish(
        fig,
        "sign_return.png",
        "Wrong sign refers to a short query. The last three columns give the probability of a wrong choice at either deadline for a uniform target.",
    )


def calibration_time():
    data = read(OUT / "context_time" / "fits.csv")
    rows = [r for r in data if "_direct_" not in r["task"]]
    assert len(rows) == 408 and len(data) == 544
    arms = [
        ("ridge_swiglu", "SwiGLU  ·  index distance"),
        ("relative", "SwiGLU  ·  elapsed distance"),
        ("mass_command", "SwiGLU  ·  local keys"),
        ("mass_command_context", "SwiGLU  ·  contextual keys"),
        ("ridge_two_stage_both", "Original two-stage"),
        ("clock_affine_both", "Affine"),
        ("clock_frozen_both", "Frozen rate"),
        ("clock_warp_both", "Exact nonlinear rate"),
        ("clock_end_both", "Lag with endpoint forcing"),
        ("clock_lag_both", "Lag with exact forcing"),
        ("dictionary", "180 simulations"),
        ("informed", "Known system family"),
    ]
    fig = page(
        "Elapsed time in attention helps even without recurrence",
        "Long-interval RMSE after twelve device readings    /    three delayed sensors, four draws each    /    one update per command",
        7.8,
    )
    a = fig.add_axes([0.04, 0.172, 0.92, 0.55])
    a.set(xlim=(0, 1), ylim=(12.8, -1.71))
    a.axis("off")
    a.text(0.002, -1.2, "Encoder or reference", va="center", weight="bold")
    a.text(0.283, -1.2, "Mean error and individual fits", va="center", weight="bold")
    for x, label in zip(
        (0.686, 0.776, 0.868, 0.955),
        ("RMSE", "Below\nlimit", "Max split\nchange", "Time\n(ms)"),
        strict=True,
    ):
        a.text(x, -1.22, label, ha="center", va="center", weight="bold", size=10.5)

    def locate(v):
        return 0.283 + 1.75 * v

    for x in [0, 0.05, 0.10, 0.15, 0.20]:
        a.vlines(locate(x), -0.48, 12.20, color=RULE, lw=0.75)
        a.text(
            locate(x), 12.67, f"{x:.2f}", ha="center", va="center", size=10, color=MUTED
        )
    for j, (m, title) in enumerate(arms):
        y = j + 0.27 * (int(j >= 4) + int(j >= 5) + int(j >= 10))
        if j in (0, 4, 5, 10):
            a.axhline(y - 0.51, color=RULE)
        part = [r for r in rows if r["model"] == m]
        err = np.array([float(r["longer_rmse"]) for r in part])
        n = sum(int(r["longer_beats_bound"]) for r in part)
        assert len(part) == 12 and n == 12 * (j != 0)
        color = WARM if j == 0 else ACCENT if m == "clock_lag_both" else INK
        a.text(
            0.002,
            y,
            title,
            color=color,
            weight="bold" if color != INK else "normal",
            va="center",
        )
        a.hlines(y, locate(min(err)), locate(max(err)), color=MUTED, lw=1.0)
        a.scatter(locate(err), [y] * len(err), s=27, lw=0, alpha=0.49, color=color)
        a.scatter(
            locate(err.mean()), y, s=61, marker="D", facecolor=color, edgecolor="white"
        )
        dx = time = "—"
        if part[0]["ms"]:
            diff = max(
                float(r[g + "_move_max"]) for r in part for g in ("equal", "uneven")
            )
            dx = "<.00001" if diff < 1e-5 else f"{diff:.3f}"
            time = f"{np.mean([float(r['ms']) for r in part]):.2f}"
        for x, s in zip(
            (0.686, 0.776, 0.868, 0.955),
            (f"{err.mean():.4f}", f"{n}/12", dx, time),
            strict=True,
        ):
            a.text(
                x,
                y,
                s,
                ha="center",
                va="center",
                color=color,
                weight="bold" if color != INK else "normal",
            )
    finish(
        fig,
        "calibration_time.png",
        "Diamonds show means. The limit applies to a model without readings. Split change is the largest prediction shift after subdividing a command.",
    )


def rest_keys():
    rows = read(OUT / "rest_means.csv")
    d = {(r["task"][14:], r["model"], r["view"]): r for r in rows}
    assert len(d) == 248 and all(r["n"] == "32" for r in rows)
    task = "chain_third"

    def risk(v, m="swiglu"):
        return 100 * float(d[task, m, v]["short_inverted"])

    fig = page(
        "A motionless sensor exposes a timing error",
        "Third stage    /    zero command and zero reading throughout the past    /    wrong sign on the next short command    /    4,096 cases",
        7,
    )
    left = fig.add_axes([0.194, 0.197, 0.264, 0.47])
    left.set_title("Actual histories", loc="left", pad=20, size=14)
    items = [
        ("empty", "No past"),
        ("ordinary", "Eight ordinary"),
        ("last", "Only last long"),
        ("long", "Eight long"),
        ("split", "Eight long, split"),
        ("extended", "Sixteen long"),
    ]
    for j, (v, name) in enumerate(items):
        x = risk(v)
        c = WARM if v == "long" else ACCENT if v == "ordinary" else INK
        left.barh(j, x, color=c, height=0.43)
        left.text(x + 2, j, f"{x:.1f}%", va="center", color=c, weight="bold", size=11)
    left.set(xlim=(0, 121), ylim=(5.6, -0.6))
    left.set_yticks(range(len(items)), [label for v, label in items])
    left.set_xticks(range(0, 101, 25), [str(x) + "%" for x in range(0, 101, 25)])
    left.set_axisbelow(True)
    left.grid(axis="x", color=RULE)
    b = fig.add_axes([0.625, 0.197, 0.33, 0.47])
    b.set_title("Replace past keys or values", loc="left", pad=20, size=14)

    def score(k, v):
        n = k + 2 * v
        view = {0: "long", 15: "ordinary"}.get(n, f"cache{n}")
        return risk(view)

    z = np.array([[score(k, v) for k in (0, 1, 4, 5)] for v in (0, 1, 4, 5)])
    b.imshow(z, cmap="Blues", aspect="auto", vmin=0, vmax=115)
    b.set_xticks(range(4), ["Neither", "First", "Second", "Both"])
    b.set_yticks(range(4), ["Neither", "First", "Second", "Both"])
    b.set_xlabel("Blocks with ordinary keys", labelpad=7)
    b.set_ylabel("Blocks with ordinary values", labelpad=8)
    for j, i in np.ndindex(z.shape):
        b.text(
            i,
            j,
            f"{z[j, i]:.1f}%",
            ha="center",
            va="center",
            size=12,
            weight="bold",
            color="white" if z[j, i] > 62 else INK,
        )
    finish(
        fig,
        "rest_keys.png",
        "Ordinary Transformer throughout. The right panel starts with eight long waits and takes selected tensors from eight ordinary waits.",
    )


def order_transfer():
    data = {(r["task"], r["model"]): r for r in read(OUT / "commission_means.csv")}
    with (OUT / "commission_contrasts.csv").open() as f:
        tests = {
            (r["task"], r["model"], r["control"], r["metric"]): int(r["direction"])
            for r in csv.DictReader(f)
            if r["metric"] in ("longer_regret", "delta_regret")
        }
    trunk = "ridge_swiglu"
    graft = "ridge_two_stage_both"
    names = [
        ("exchange", "Exchange"),
        ("valve", "Valve"),
        ("lag", "Lag"),
        ("direct", "Direct"),
        ("chain", "Three stages"),
        ("delay", "Transport delay"),
        ("difference", "Difference"),
        ("delayed", "Familiar delayed"),
        ("unseen", "All unfamiliar"),
    ]
    models = [
        (trunk, "SwiGLU"),
        ("ridge_liquid", "Feedback"),
        ("ridge_power", "Timed GRU"),
        (graft, "Two stages"),
        ("mass_command", "Attention"),
        ("filters", "Filters"),
    ]
    fig = page(
        "Twelve readings help a Transformer choose a sequence of commands",
        "Excess error as a percentage of the attainable range. Lower is better. The diamond marks the lower bound without the readings.",
        h=6.55,
    )
    ys = [8.65, 7.65, 6.65, 5.65, 4.35, 3.35, 2.35, 0.85, -0.15]
    left = fig.add_axes([0.18, 0.176, 0.305, 0.52])
    left.set(
        yticks=ys,
        yticklabels=[label for _, label in names],
        ylim=(-0.82, 9.35),
        xlim=(0, 27),
        xticks=range(0, 26, 5),
    )
    left.grid(axis="x", color=RULE)
    right = fig.add_axes([0.518, 0.176, 0.451, 0.52])
    right.set(xlim=(-0.5, 5.5), ylim=left.get_ylim(), xticks=[], yticks=[])
    left.text(
        0.47,
        1.055,
        "Ordinary SwiGLU",
        ha="right",
        transform=left.transAxes,
        fontsize=11,
        weight="bold",
        color=WARM,
    )
    left.text(
        0.53,
        1.055,
        "Two-stage graft",
        ha="left",
        transform=left.transAxes,
        fontsize=11,
        weight="bold",
        color=ACCENT,
    )
    for j, (model, label) in enumerate(models):
        right.text(
            j,
            9.92,
            label,
            ha="center",
            fontsize=10.5,
            weight="bold",
            color=ACCENT if model == graft else WARM if model == trunk else INK,
        )
    for ax in (left, right):
        ax.axhline(5, color=RULE)
        ax.axhline(1.6, color=RULE)
        ax.axhspan(-0.82, 1.6, color="#f0f6f7", zorder=-1)
    for (task, _), y in zip(names, ys, strict=True):
        a, b = (100 * float(data[task, k]["longer_regret"]) for k in (trunk, graft))
        bound = 100 * float(data[task, graft]["longer_blind"])
        assert a > b and int(data[task, graft]["passed"]) == 32
        left.plot([a, b], [y, y], color=MUTED, linewidth=1.4)
        left.scatter(
            [a, b], [y, y], s=78, c=[WARM, ACCENT], zorder=3, edgecolor="white"
        )
        left.scatter(bound, y, s=40, marker="D", color=INK, edgecolor="white", zorder=4)
        for j, (model, _) in enumerate(models):
            r = data[task, model]
            v = 100 * float(r["longer_regret"])
            claim = (
                model != trunk
                and tests[task, model, "bound", "longer_regret"] == 1
                and all(
                    tests.get(
                        (task, model, trunk, k), -tests.get((task, trunk, model, k), 0)
                    )
                    == 1
                    for k in ("longer_regret", "delta_regret")
                )
            )
            if claim:
                right.add_patch(
                    plt.Rectangle(
                        (j - 0.454, y - 0.41), 0.908, 0.82, color="#ccece7", lw=0
                    )
                )
            right.text(
                j,
                y,
                f"{v:.2f}",
                va="center",
                ha="center",
                color=INK if claim else MUTED,
                weight="bold" if claim else "normal",
                fontsize=10.8,
            )
    finish(
        fig,
        "order_transfer.png",
        "Shading requires beating the blind limit and SwiGLU at longer durations, plus less growth in regret than SwiGLU. 32 paired draws. Simulated devices.",
    )


def one_reading():
    data = {(r["panel"], r["model"]): r for r in read(OUT / "sensing_means.csv")}
    cases = [
        ("exchange", "Exchange"),
        ("valve", "Valve"),
        ("lag", "Lag"),
        ("direct", "Direct"),
        ("chain", "Three stages"),
        ("delay", "Transport delay"),
        ("difference", "Difference"),
    ]
    selected = "ridge_two_stage_both"
    comparisons = [
        (selected, "Two-stage graft", ACCENT, "o"),
        ("ridge_swiglu", "Ordinary SwiGLU", INK, "D"),
        ("cascade", "Two fixed filters in series", WARM, "s"),
    ]
    fig = page(
        "A request can guide the choice of one measurement",
        "Two possible requests use different information. A dashed line marks the best score of any single bit stored before the request.",
        h=6.65,
    )
    ys = [6.25, 5.25, 4.25, 3.25, 1.95, 0.95, -0.05]
    for j, (metric, floor, title, xmax) in enumerate(
        [
            ("long_error", "floor", "Wrong action, percent", 44),
            ("long_loss", "floor_loss", "Normalized loss, percent", 44),
        ]
    ):
        ax = fig.add_axes([0.163 + j * 0.42, 0.236, 0.373, 0.443])
        limit = 100 * float(data["delayed", selected][floor])
        ax.set(
            ylim=(-0.68, 6.85),
            xlim=(0, xmax),
            yticks=ys,
            yticklabels=[title for key, title in cases] if j == 0 else [],
            xticks=range(0, xmax, 10),
        )
        ax.axvspan(0, limit, color="#eaf6f1", zorder=-3)
        ax.grid(axis="x", color=RULE)
        ax.axhline(2.61, color=RULE)
        ax.axvline(limit, color=MUTED, ls=(0, (3, 3)), lw=1.6, zorder=1)
        ax.set_title(title, fontsize=12, pad=24)
        ax.text(limit, 7.04, f"{limit:.2f}%", color=MUTED, ha="center", fontsize=10)
        for k, (m, title, c, marker) in enumerate(comparisons):
            x = [100 * float(data[p, m][metric]) for p, _ in cases]
            y = np.array(ys) + (0.27 - k * 0.27)
            ax.scatter(
                x,
                y,
                c=c,
                s=64 if not k else 38,
                marker=marker,
                edgecolors="white",
                lw=0.6,
                zorder=4,
                label=title,
            )
            if k == 0:
                for yi, xi in zip(y, x, strict=True):
                    left = xi <= limit or xi > limit + 6
                    ax.text(
                        xi + (-0.95 if left else 0.95),
                        yi,
                        f"{xi:.1f}",
                        color=c,
                        fontsize=9.6,
                        ha="right" if left else "left",
                        va="center",
                        weight="bold",
                    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.096),
        frameon=False,
        ncol=3,
        handletextpad=0.3,
        columnspacing=2.1,
    )
    finish(
        fig,
        "one_reading.png",
        "Each policy sees the request, chooses one of twelve times, then uses the sign of one reading. Lower is better. Means over 32 paired draws.",
    )


def goal_dependence():
    model = "ridge_two_stage_both"
    tests = {
        (r["panel"], r["metric"]): r
        for r in read(OUT / "arrival_contrasts.csv")
        if r["panel"] == r["comparison_panel"]
        and r["model"] == r["control"] == model
        and r["ref"] in ("longer_blind", "longer_peak_blind")
    }
    cases = [("fast", "Fast"), ("immediate", "Immediate"), ("delayed", "Delayed")]
    fig = page(
        "The value of a calibration changes with the goal",
        "Margin over the best blind planner, in percentage points of the available span. Positive means smaller loss for the two-stage Transformer.",
        h=6.1,
    )
    for j, (metric, title) in enumerate(
        [
            ("longer_regret", "Hit a requested value"),
            ("longer_peak", "Reach the largest value"),
        ]
    ):
        ax = fig.add_axes([0.181 + j * 0.406, 0.236, 0.356, 0.458])
        ticks, labels = [], []
        ax.axvspan(0, 17, color="#eef7f3", zorder=-2)
        ax.grid(axis="x", color=RULE)
        ax.axvline(0, color=INK, lw=1)
        for pos in (1.66, 4.18):
            ax.axhline(pos, color=RULE)
        ax.set_title(title, pad=15, fontsize=13)
        for i, (k, label) in enumerate(cases):
            for h, sign in enumerate(("average", "difference")):
                y = 5.9 - 2.52 * i - 0.88 * h
                ticks.append(y)
                labels.append(f"{label} · {sign}")
                r = tests["all_" + k + "_" + sign, metric]
                x, lo, hi = [100 * float(r[v]) for v in ("benefit", "low", "high")]
                c = {0: MUTED, 1: ACCENT, -1: WARM}[int(r["direction"])]
                ax.plot([lo, hi], [y, y], color=c, lw=2, zorder=2)
                ax.scatter(
                    x,
                    y,
                    s=72,
                    facecolor=c if int(r["direction"]) else "white",
                    edgecolor=c,
                    zorder=3,
                    linewidth=1.63,
                )
                left = x < 0 and lo > -3
                ax.text(
                    lo - 0.67 if left else hi + 0.67,
                    y,
                    f"{x:+.2f}",
                    color=c,
                    va="center",
                    ha="right" if left else "left",
                    weight="bold",
                    fontsize=10,
                )
        ax.set(
            yticks=ticks,
            yticklabels=labels if j == 0 else [],
            ylim=(-0.76, 6.65),
            xlim=(-6, 17),
            xticks=[-5, 0, 5, 10, 15],
        )
    fig.text(
        0.039,
        0.115,
        "Filled points passed the adjusted test and effect checks. Intervals are unadjusted paired 95% intervals over 32 draws.",
        color=MUTED,
        fontsize=10.6,
    )
    finish(
        fig,
        "goal_dependence.png",
        "Immediate and Delayed take the same time to reach half response. The blind limit accounts for the best choice for each pair without a calibration.",
    )


def early_decisions():
    data = {r["model"]: r for r in read(OUT / "early_means.csv")}
    tests = {
        (r["model"], r["metric"]): r for r in read(OUT / "early_affine_contrasts.csv")
    }
    rows = [
        ("nearest", "64 neighbors"),
        ("liquid_const_odd", "Fixed clock"),
        ("gru_odd", "GRU"),
        ("swiglu_odd", "SwiGLU"),
        ("liquid_odd", "Timed feedback"),
        ("mlp_odd", "MLP"),
        ("least_squares", "Least squares"),
    ]
    fig = page(
        "A better late choice can still miss half the reversals",
        "Each rule extrapolates an early slope. The best straight line can use all the late answers. The forecasters get none.",
        h=6.7,
    )
    ys = np.arange(len(rows))[::-1]
    for j, (x0, metric, label, xticks) in enumerate(
        [
            (0.17, "project_long_error", "Late error, original", [22, 24, 26, 28, 30]),
            (
                0.44,
                "shift_project_long_error",
                "Late error, shifted",
                [30, 32, 34, 36, 38],
            ),
            (0.708, "", "Either choice wrong, original", [0, 20, 40, 60]),
        ]
    ):
        ax = fig.add_axes([x0, 0.225, 0.225 if j < 2 else 0.249, 0.455])
        ax.set(
            ylim=(-0.55, 6.65),
            yticks=ys,
            yticklabels=[name for _, name in rows] if j == 0 else [],
            xticks=xticks,
            xlim=(
                xticks[0] - (1 if j == 1 else 0),
                xticks[-1] + (7 if j == 2 else 0.7),
            ),
        )
        ax.set_title(label + " (%)", fontsize=12, pad=23)
        ax.grid(axis="x", color=RULE)
        limit = 100 * float(tests[rows[0][0], metric]["reference"]) if metric else 50.0
        ax.axvline(limit, color=INK, ls=(0, (3, 3)), zorder=2, lw=1.2)
        ax.text(
            limit,
            6.93,
            f"Best line   {limit:.2f}" if metric else "50%",
            ha="center",
            color=INK,
            fontsize=10,
        )
        for i, ((m, name), y) in enumerate(zip(rows, ys, strict=True)):
            if metric:
                x = 100 * float(data[m][metric])
                d = int(tests[m, metric]["direction"])
                color = {1: ACCENT, 0: MUTED, -1: WARM}[d]
                ax.plot([limit, x], [y, y], color=color, alpha=0.64, lw=1.8)
                ax.scatter(
                    x,
                    y,
                    c=color,
                    s=60,
                    marker="o" if d else "D",
                    zorder=3,
                    edgecolor="white",
                )
                left = x < limit
                ax.text(
                    x + (-0.25 if left else 0.25),
                    y,
                    f"{x:.1f}",
                    color=color,
                    ha="right" if left else "left",
                    va="center",
                    fontsize=10,
                )
            else:
                a, b = [
                    100 * float(data[m]["project_long_either_" + key])
                    for key in ("stable", "flip")
                ]
                ax.plot([a, b], [y, y], color=RULE, lw=2)
                for x, c, marker, lab in [
                    (a, ACCENT, "s", "Same winner"),
                    (b, WARM, "o", "Reversal"),
                ]:
                    ax.scatter(
                        x,
                        y,
                        c=c,
                        marker=marker,
                        s=55,
                        zorder=3,
                        label=lab if i == 0 else None,
                    )
                    ax.text(
                        x + 1.75,
                        y,
                        f"{x:.1f}",
                        fontsize=9.5,
                        ha="left",
                        va="center",
                        color=c,
                    )
    fig.text(
        0.17,
        0.115,
        "First two panels only. Circles pass the one-point margin and tests. Diamonds miss.",
        color=MUTED,
        fontsize=10.8,
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.821, 0.093),
        frameon=False,
        ncol=2,
        handletextpad=0.25,
        columnspacing=1.0,
    )
    finish(
        fig,
        "early_decisions.png",
        "Simulated responses, 32 paired draws. Neural models enforce wiring symmetry. Shift changes the rates and crossover times. Lower is better.",
    )


def matched_attention():
    data = {
        (r["task"], r["model"]): float(r["longer_regret"])
        for r in read(OUT / "erlang_means.csv")
    }
    order = ["exchange", "valve", "lag", "direct", "chain", "delay", "difference"]
    labels = [
        "Exchange",
        "Valve",
        "Lag",
        "Direct",
        "3 stages",
        "Transport",
        "Difference",
    ]
    fig = plt.figure(figsize=(14, 4), facecolor="white")
    ax = fig.add_axes([0.075, 0.28, 0.9, 0.54])
    x = np.arange(len(order))
    y = np.array(
        [data[k, "mass_command_context"] - data[k, "clock_lag_both"] for k in order]
    )
    assert y.argmin() == 4 and np.all(y[:3] > 0)
    ax.bar(x, y, width=0.51, color=[ACCENT if k > 0 else WARM for k in y])
    ax.set(
        xticks=x,
        xticklabels=labels,
        yticks=[-0.04, -0.02, 0, 0.01],
        ylim=(-0.048, 0.014),
    )
    ax.axhline(0, c=INK, lw=1)
    ax.axvline(3.5, c=RULE)
    for i, v in enumerate(y):
        ax.text(
            i,
            v + np.sign(v) * 0.0014,
            f"{v:+.4f}".replace("-", "−"),
            fontsize=12,
            ha="center",
            va="bottom" if v > 0 else "top",
        )
    fig.text(
        0.042,
        0.91,
        "Regret saved by local two-stage recurrence relative to contextual attention",
        weight="bold",
        fontsize=15,
    )
    finish(
        fig,
        "matched_attention.png",
        "Higher favors the graft. The first four systems were present during training. Three stages account for most of the loss on new systems.",
    )


def sampling_limit():
    from scripts.sector_transfer import limit, R, BOUND

    cut = 2 * (np.arccos(1 / (np.sqrt(2) * R)) - np.pi / 6)
    crossing = np.tan(cut) / (1 + np.tan(cut))
    assert np.isclose(np.arccos(limit(3, crossing)) / np.pi, 0.25)
    fig = plt.figure(figsize=(14, 4.25), facecolor="white")
    left = fig.add_axes([0.028, 0.17, 0.294, 0.714], aspect="equal")
    left.axis("off")
    left.set(xlim=(-1.26, 1.26), ylim=(-1.07, 1.10))
    left.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.6, color=RULE))
    for deg in (0, 60, 120):
        a = np.deg2rad(deg)
        x, y = np.cos(a), np.sin(a)
        left.plot([-x, x], [-y, y], color=ACCENT, lw=2)
        left.text(
            1.14 * x,
            1.14 * y,
            str(deg) + "°",
            ha="center",
            va="center",
            weight="bold",
            fontsize=12,
        )
    mid = np.pi / 6
    half = np.arctan2(BOUND, 1 - BOUND) / 2
    theta = np.linspace(mid - half, mid + half, 120)
    left.plot(np.cos(theta), np.sin(theta), lw=7, color=WARM, solid_capstyle="round")
    left.plot([0, np.cos(mid)], [0, np.sin(mid)], c=INK, ls="--")
    ax = fig.add_axes([0.365, 0.28, 0.60, 0.575])
    b = np.linspace(0, 0.60, 151)
    ax.set(
        xlim=(0, 60),
        ylim=(14, 41),
        yticks=[15, 20, 25, 30, 35, 40],
        xticks=[0, 10, 20, 30, 40, 50, 60],
    )
    ax.axhline(25, color=INK, lw=1.2, ls=(0, (5, 4)))
    ax.axvline(100 * BOUND, color=MUTED, lw=1.1, ls=":")
    ax.axvspan(0, crossing * 100, color="#eaf6f1", zorder=-3)
    ax.grid(axis="y", color=RULE)
    for k, c, label in ((2, WARM, "Two times"), (3, ACCENT, "Three times")):

        def f(z):
            return 100 * np.arccos(limit(k, z)) / np.pi

        ax.plot(b * 100, [f(x) for x in b], color=c, lw=2.5)
        ax.text(2, f(0.02) + 2, label, weight="bold", color=c, fontsize=12)
        ax.scatter(100 * BOUND, f(BOUND), color=c, s=52, zorder=4)
        ax.text(
            100 * BOUND + 1, f(BOUND) - 2.65, f"{f(BOUND):.2f}%", color=c, fontsize=12
        )
    ax.scatter(100 * crossing, 25, color=INK, marker="D", zorder=5)
    ax.text(
        100 * crossing + 2, 22.5, f"Limit at {crossing:.1%}", color=INK, fontsize=12
    )
    ax.set_title("Best worst-case error (%)", fontsize=14, loc="left", pad=10)
    ax.set_xlabel("Upper bound on the share of delays beyond 1.25 (%)")
    finish(
        fig,
        "sampling_limit.png",
        "Three lines of measurement, with the hardest arc shown in orange at 25% slow mass. The dashed horizontal line marks the passive error limit.",
    )


def learning_choices():
    rows = read(OUT / "learning_tasks.csv")
    scores = {(r["panel"], r["model"]): r for r in read(OUT / "learning_means.csv")}
    picked = "liquid_const_odd"
    tasks = [r for r in rows if r["panel"] == "close" and r["model"] == picked]
    fig = page(
        "A shrinking lead rarely justified switching runs",
        "Choose one of two runs at epoch 20 to finish at 40. In these 4,698 cases, the current leader’s margin shrank to at most two points.",
        h=6.6,
    )
    left = fig.add_axes([0.081, 0.242, 0.325, 0.45])
    x = np.array([100 * float(r["flip"]) / float(r["n"]) for r in tasks])
    y = np.array([100 * float(r["changed"]) for r in tasks])
    assert len(tasks) == 35 and int(sum(float(r["n"]) for r in tasks)) == 4698
    left.set(
        xlim=(-3, 103),
        ylim=(-3, 106),
        xticks=range(0, 101, 25),
        yticks=range(0, 101, 25),
        xlabel="Races that actually reversed (%)",
        ylabel="Predictions against the leader (%)",
    )
    left.set_title("Projected fixed-clock feedback", fontsize=13, pad=12)
    left.grid(color=RULE)
    left.plot([0, 100], [0, 100], ls=(0, (3, 3)), lw=1.4, c=MUTED)
    left.scatter(
        x,
        y,
        s=[14 + 0.25 * int(float(r["n"])) for r in tasks],
        color=WARM,
        alpha=0.72,
        zorder=3,
        edgecolors="white",
        linewidths=0.45,
    )
    left.text(58, 51, "Equal rates", rotation=31, fontsize=10, color=MUTED)
    left.text(
        5,
        74,
        "98.7% of choices\nreject the leader",
        color=WARM,
        fontsize=12,
        weight="bold",
    )
    labels = [
        ("hold", "Keep leader"),
        ("past", "Past runs"),
        ("direct_mlp", "Direct MLP"),
        ("inverse", "Inverse time"),
        ("logtime", "Log time"),
        ("linear", "Linear trend"),
        (picked, "Fixed clock"),
        ("liquid_odd", "Timed feedback"),
    ]
    offset = np.arange(len(labels))[::-1]
    for j, (k, heading, xmax) in enumerate(
        (("error", "Wrong choice (%)", 89), ("loss", "Accuracy lost (pp)", 1.13))
    ):
        ax = fig.add_axes([0.556 + 0.219 * j, 0.24, 0.184, 0.45])
        ax.set(
            xlim=(0, xmax),
            ylim=(-0.59, len(labels) - 0.4),
            yticks=offset,
            yticklabels=[r[1] for r in labels] if not j else [],
            xticks=[0, 25, 50, 75] if not j else [0, 0.25, 0.5, 0.75, 1.0],
        )
        ax.set_title(heading, fontsize=12, pad=12)
        ax.grid(axis="x", color=RULE)
        for pos, (m, _) in zip(offset, labels, strict=True):
            v = float(scores["close", m][k]) * (100 if not j else 1)
            col = (
                ACCENT if m == "hold" else WARM if m in (picked, "liquid_odd") else INK
            )
            ax.barh(pos, v, 0.5, color=col)
            ax.text(
                v + xmax * 0.018,
                pos,
                f"{v:.1f}" if not j else f"{v:.2f}",
                color=col,
                va="center",
                fontsize=10.4,
            )
    fig.text(
        0.556,
        0.127,
        "Equal weight per dataset. Lower is better in both columns.",
        fontsize=10.5,
        color=MUTED,
    )
    finish(
        fig,
        "learning_choices.png",
        "LCBench validation accuracy. Each circle is one dataset, sized by race count. Projection uses a sensor model trained on simulations alone.",
    )


def rotating_schedule():
    from scripts.spin_contrasts import BLIND_LOSS, optimal

    fig = page(
        "A missing timestamp separates the models from the bound",
        "Rotate a simulated calibration schedule at random before learning the question. Keep one sign from any two of the three allowed times.",
        h=6.4,
    )
    x = np.linspace(0, 1, 501)
    left = fig.add_axes([0.082, 0.245, 0.35, 0.46])
    left.set(
        xlim=(0, 1),
        ylim=(0, 40),
        xlabel="Maximum slow fraction",
        ylabel="Worst relative loss (%)",
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    left.set_title("Best possible with one time missing", fontsize=12.6, pad=12)
    left.axhspan(0, 100 * BLIND_LOSS, color=ACCENT, alpha=0.055)
    left.axhline(100 * BLIND_LOSS, ls=(0, (3, 3)), color=MUTED, lw=1.3)
    left.text(0.018, 100 * BLIND_LOSS - 3.15, "One-bit limit", color=MUTED, fontsize=10)
    for dep, color, title in (
        (False, ACCENT, "Fixed delays"),
        (True, WARM, "Varying delays"),
    ):
        loss = 50 * (1 - np.array([optimal(b, dep, True) for b in x]))
        left.plot(x, loss, color=color, lw=2.4)
        cross = np.interp(BLIND_LOSS * 100, loss, x)
        left.plot([cross, cross], [0, 100 * BLIND_LOSS], lw=1, ls=":", color=color)
        left.scatter([cross], [100 * BLIND_LOSS], s=40, color=color, zorder=5)
        left.text(cross + 0.015, 1.5, f"{cross:.3f}", color=color, fontsize=10)
        left.text(
            0.08, 34 if dep else 29, title, color=color, fontsize=11, weight="bold"
        )
        left.scatter(
            np.array([0.25, 0.5]),
            loss[[125, 250]],
            color=color,
            s=30,
            edgecolors="white",
            zorder=5,
        )
    r = fig.add_axes([0.644, 0.245, 0.282, 0.46])
    r.set_title("Fixed delays, slow fraction ≤ .25", pad=12, fontsize=12.6)
    methods = (
        ("Arc midpoint", "midpoint"),
        ("Second command", "second"),
        ("Filter bank", "filters"),
        ("Timed + frozen rates", "clock_frozen_both"),
        ("Two stages", "ridge_two_stage_both"),
        ("Timed feedback", "ridge_liquid"),
        ("Ordinary SwiGLU", "ridge_swiglu"),
    )
    table = {a["model"]: a for a in read(OUT / "spin_means.csv") if a["panel"] == "raw"}
    r.set(
        xlim=(0, 37.5),
        ylim=(-0.6, len(methods) - 0.3),
        xticks=np.arange(0, 36, 5),
        yticks=np.arange(len(methods)),
        yticklabels=[name for name, _ in methods],
        xlabel="Worst relative loss (%)",
    )
    r.invert_yaxis()
    r.axvline(BLIND_LOSS * 100, color=MUTED, ls=(0, (3, 3)), lw=1.4)
    r.axvspan(0, 100 * BLIND_LOSS, color=ACCENT, alpha=0.055)
    r.tick_params(axis="y", length=0, labelsize=10.8)
    for i, (_, m) in enumerate(methods):
        a, b = (
            100 * float(table[m]["fixed25_" + g + "_loss"]) for g in ("three", "two")
        )
        r.plot([a, b], [i, i], lw=2, color=RULE)
        r.scatter([a], [i], color=INK, s=45, zorder=3)
        r.scatter(
            [b], [i], color=ACCENT if b < 100 * BLIND_LOSS else WARM, s=45, zorder=3
        )
        r.text(b + 1.15, i, f"{b:.1f}", color=INK, va="center", fontsize=10)
    fig.text(
        0.553,
        0.116,
        "Navy uses all three times. Labels give the worst result after deletion.",
        fontsize=10,
        color=MUTED,
    )
    finish(
        fig,
        "rotating_schedule.png",
        "Left uses continuous rotations. Right uses 360, with the worst request and missing time for each fit, averaged over 32 draws. Lower is better.",
    )


def mixed_sensors():
    """Put the new differential target next to the ordinary calibration gate."""
    means = read(OUT / "blend_means.csv")
    table = {(r["task"], r["model"]): r for r in means}
    tasks = ("blend_exchange", "blend_valve", "blend_lag", "blend_direct")
    arms = (
        "ridge_swiglu",
        "ridge_gru",
        "ridge_power",
        "ridge_affine",
        "ridge_liquid",
        "filters",
        "ridge_two_stage_both",
        "moments",
    )
    names = (
        "SwiGLU",
        "GRU",
        "Timed GRU",
        "Affine",
        "Liquid feedback",
        "180 filters",
        "Two stages in both blocks",
        "Known family and prior",
    )
    fig = page(
        "Forecasting a difference after training on single sensors",
        "Mean forecast error as a share of the RMS difference. Each model gets twelve mixed readings and the new commands.",
        6.1,
    )
    for i, t in enumerate(tasks):
        ax = fig.add_axes([0.21 + 0.195 * i, 0.197, 0.174, 0.463])
        color = [MUTED] * 5 + [WARM, ACCENT, INK]
        vals = np.array([float(table[t, m]["difference_relative"]) for m in arms])
        assert all(int(table[t, m]["passed"]) == 32 for m in arms)
        y = np.arange(8)[::-1]
        ax.axvline(0.5, c=RULE, ls=(0, (2, 2)), zorder=0)
        ax.barh(y, vals, height=0.46, color=color)
        for j, (x, v, c) in enumerate(zip(vals, y, color, strict=True)):
            ax.text(
                x + 0.021,
                v,
                f"{x:.0%}",
                color=c,
                weight="bold" if j == 6 else "regular",
                va="center",
                fontsize=10,
            )
            if i == 0:
                ax.text(
                    -0.042,
                    v,
                    names[j],
                    color=c,
                    fontsize=10.5,
                    weight="bold" if j == 6 else "regular",
                    ha="right",
                    va="center",
                )
        ax.set(
            yticks=[],
            xticks=[0, 0.5, 1],
            xticklabels=["0", "50%", "100%"],
            ylim=(-0.55, 7.55),
            xlim=(0, 1),
        )
        ax.set_title(
            ("Exchange", "Valve", "Lag", "Direct")[i], loc="left", fontsize=13, pad=13
        )
    finish(
        fig,
        "mixed_sensors.png",
        "32 draws per system. Short-interval validation passed on every draw shown. The last row receives extra system information. Lower is better.",
    )


def ranking_choices():
    entries = [r for r in read(OUT / "ranking_means.csv") if r["panel"] == "pool"]
    scores = {r["model"]: r for r in entries}
    neural = entries[10:]
    x, y = [np.array([float(r[k]) for r in neural]) for k in ("rmse", "loss")]
    x0, y0 = [float(scores["hold"][k]) for k in ("rmse", "loss")]
    assert len(neural) == 40 and (y > y0).all() and (x < x0).sum() == 24
    fig = page(
        "Better forecasts can still pick worse runs",
        "Choose one of ten runs at epoch 20 to finish at 50. Each of 35 held-out datasets contributes 100 pools. Lower is better throughout.",
        h=6.6,
    )
    ax = fig.add_axes([0.079, 0.24, 0.364, 0.45])
    ax.set(
        xlim=(3.09, 5.18),
        ylim=(0.19, 0.63),
        xticks=[3.25, 3.75, 4.25, 4.75, 5],
        yticks=[0.2, 0.3, 0.4, 0.5, 0.6],
        xlabel="Forecast RMSE (percentage points)",
        ylabel="Accuracy lost (percentage points)",
    )
    ax.set_title("40 neural rules and the current leader", fontsize=13, pad=12)
    ax.axvspan(3.09, x0, color=ACCENT, alpha=0.057)
    ax.grid(color=RULE, axis="y")
    ax.axvline(x0, c=MUTED, ls="--", lw=1)
    ax.axhline(y0, c=MUTED, ls="--", lw=1)
    ax.scatter(
        x,
        y,
        s=44,
        color=np.where(x < x0, ACCENT, INK),
        alpha=0.8,
        edgecolors="white",
        lw=0.65,
        zorder=3,
    )
    ax.scatter(x0, y0, color=WARM, marker="D", s=65, zorder=4)
    ax.text(
        x0 + 0.047, y0 + 0.018, "Keep leader", fontsize=11, weight="bold", color=WARM
    )
    ax.text(
        3.16,
        0.306,
        "24 lower forecast errors",
        fontsize=11,
        weight="bold",
        color=ACCENT,
    )
    labels = [
        ("hold", "Keep leader"),
        ("last_two", "Last two"),
        ("mlp_scaled", "MLP"),
        ("swiglu_scaled", "SwiGLU"),
        ("gru_scaled", "GRU"),
        ("liquid_scaled", "Feedback"),
        ("affine_scaled", "Affine"),
        ("histogram", "Boosted trees"),
    ]
    for i, (k, title, xmax) in enumerate(
        [("error", "Wrong choice (%)", 45), ("loss", "Accuracy lost (pp)", 0.92)]
    ):
        ax = fig.add_axes([0.59 + i * 0.207, 0.24, 0.159, 0.45])
        offset = np.arange(len(labels))[::-1]
        ax.set(
            xlim=(0, xmax),
            ylim=(-0.6, len(labels) - 0.4),
            yticks=offset,
            yticklabels=[v for _, v in labels] if not i else [],
            xticks=[0, 10, 20, 30, 40] if not i else [0, 0.2, 0.4, 0.6, 0.8],
        )
        ax.set_title(title, fontsize=12, pad=12)
        ax.grid(color=RULE, axis="x")
        for pos, (m, _) in zip(offset, labels, strict=True):
            val = float(scores[m][k]) * (1 if i else 100)
            c = (
                WARM
                if m == "hold"
                else ACCENT
                if float(scores[m]["rmse"]) < x0
                else INK
            )
            ax.barh(pos, val, 0.52, color=c)
            ax.text(
                val + 0.019 * xmax,
                pos,
                f"{val:.2f}" if i else f"{val:.1f}",
                color=c,
                va="center",
                fontsize=10.4,
            )
    fig.text(
        0.59,
        0.124,
        "Neural models at right use a scaled forecast residual.",
        color=MUTED,
        fontsize=10.2,
    )
    finish(
        fig,
        "ranking_choices.png",
        "LCBench. The leader has the highest current validation accuracy. Accuracy lost is the gap to the best final run. Ties are resolved uniformly.",
    )


def joint_choices():
    data = {r["model"]: r for r in read(OUT / "joint_means.csv")}
    info = {(r["population"], r["law"]): r for r in read(OUT / "joint_information.csv")}
    picked = "levels_odd_liquid"
    fig = page(
        "Two readings together beat an additive limit",
        "Predict a late choice from two early trials. Either reading by itself leaves the choice at chance. Lower error is better.",
        h=6.6,
    )
    a = fig.add_axes([0.197, 0.219, 0.31, 0.468])
    rows = [
        ("levels_local_swiglu", "Pointwise only"),
        ("levels_local_liquid", "Feedback only"),
        ("levels_odd_swiglu", "Attention + SwiGLU"),
        (picked, "Attention + feedback"),
        ("levels_odd_gru", "Attention + GRU"),
        ("neighbors", "64 neighbors"),
        ("product", "Product features"),
    ]
    y = np.arange(len(rows))[::-1]
    a.set(
        xlabel="Late decision error (%)",
        xlim=(0, 58),
        ylim=(-0.7, len(rows) - 0.34),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=y,
        yticklabels=[label for _, label in rows],
    )
    a.set_title("Original response rates", fontsize=13, pad=14)
    a.grid(axis="x", color=RULE)
    a.axvline(25, lw=1.6, color=WARM, ls=(0, (3, 3)))
    a.text(
        26.6,
        3.95,
        "25% minimum for\nadditive decisions",
        color=WARM,
        va="center",
        fontsize=10.5,
    )
    for i, (m, _) in zip(y, rows, strict=True):
        value = float(data[m]["usual_error"]) * 100
        c = ACCENT if "liquid" in m else INK
        a.barh(i, value, 0.54, color=c)
        a.text(value + 0.9, i, f"{value:.1f}", va="center", fontsize=10.5, color=c)
    ax = fig.add_axes([0.667, 0.219, 0.293, 0.468])
    ax.set(
        xlabel="Late decision error (%)",
        xlim=(-2, 55),
        xticks=range(0, 51, 10),
        ylim=(-0.45, 4.85),
        yticks=[4, 3, 2, 1, 0],
        yticklabels=["One stage", "Two stages", "Three stages", "Delay", "All laws"],
    )
    ax.set_title("Feedback with attention", fontsize=13, pad=19)
    ax.grid(axis="x", color=RULE)
    ax.axvline(25, lw=1, color=MUTED, ls=(0, (3, 3)))
    for i, law in enumerate(("direct", "cascade", "deep", "transport", "pooled")):
        for j, (g, c) in enumerate([("usual", ACCENT), ("shift", WARM)]):
            metric = "error" if law == "pooled" else law
            v = float(data[picked][g + "_" + metric]) * 100
            best = float(info[g, law]["upper"]) * 100
            y = 4 - i + 0.15 - 0.30 * j
            ax.plot([best, v], [y, y], color=c, lw=1.65, zorder=2)
            ax.scatter(
                best,
                y,
                s=31,
                marker="s",
                edgecolor=c,
                facecolor="white",
                lw=1.3,
                zorder=3,
            )
            ax.scatter(v, y, color=c, s=46, zorder=4)
    ax.text(
        0.0,
        1.013,
        "Original",
        transform=ax.transAxes,
        fontsize=10.6,
        color=ACCENT,
        weight="bold",
    )
    ax.text(
        0.29,
        1.013,
        "Shifted rates",
        transform=ax.transAxes,
        fontsize=10.6,
        color=WARM,
        weight="bold",
    )
    finish(
        fig,
        "joint_choices.png",
        "Dots show model errors. Squares show the upper end of the noise-averaged optimum for an observer who knows the test distribution.",
    )


def ratio_winner():
    from scipy.special import gammainc

    cert = read(OUT / "ratio_bound.csv")
    assert (
        len(cert) == 3
        and min(
            min(float(r[k]) for k in ("stable_bound", "switch_bound")) for r in cert
        )
        > 0.02
    )
    fig = page(
        "A growing lead can hide a shrinking share",
        "Two inputs drive a three-stage response. Both readouts favor the same input at any given time. Only their short slopes disagree.",
        h=6.5,
    )
    t = np.linspace(0.2, 0.8, 601)
    a = gammainc(3, 5 * t) * gammainc(3, 0.95 * 0.62) / gammainc(3, 5 * 0.62)
    b = gammainc(3, 0.95 * t)
    for j, (z, title, scale, ylab) in enumerate(
        (
            (a - b, "Difference", 1000, "Difference (thousandths)"),
            (
                (a - b) / (a + b),
                "Difference divided by sum",
                1,
                "Normalized difference",
            ),
        )
    ):
        ax = fig.add_axes([0.099 + 0.476 * j, 0.223, 0.359, 0.475])
        early = z[[100, 200]] * scale
        forecast = 5 * early[1] - 4 * early[0]
        correct = forecast * z[-1] > 0
        assert correct == bool(j)
        c = ACCENT if correct else WARM
        ax.set(
            xlim=(0.19, 0.852),
            ylim=(-0.265, 0.57) if j else (-16, 13),
            xticks=[0.2, 0.3, 0.4, 0.5, 0.62, 0.7, 0.8],
            xticklabels=[".20", ".30", ".40", ".50", ".62", ".70", ".80"],
            xlabel="Time from command",
            ylabel=ylab,
        )
        ax.set_title(title, fontsize=13, pad=11)
        ax.axvspan(0.19, 0.4, color=RULE, alpha=0.46)
        ax.axhline(0, c=MUTED, lw=1)
        ax.plot(t, z * scale, c=INK, lw=2.7)
        ax.plot([0.3, 0.4, 0.8], [*early, forecast], ls=(0, (3, 2)), lw=1.9, c=c)
        ax.scatter([0.3, 0.4], early, s=50, c=INK, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter([0.8], [z[-1] * scale], s=48, c=INK, zorder=3)
        ax.scatter([0.8], [forecast], s=49, c=c, marker="D", zorder=3)
        ax.text(
            0.309 if j else 0.211,
            0.50 if j else 10.1,
            "Early",
            weight="bold",
            color=INK,
            fontsize=10,
        )
        ax.text(
            0.517,
            0.264 if j else 10.3,
            "Correct winner" if j else "Wrong winner",
            weight="bold",
            color=c,
            fontsize=11.5,
        )
        ax.text(
            0.476, -0.212 if j else -11.8, "Actual response", color=INK, fontsize=10.2
        )
    finish(
        fig,
        "ratio_winner.png",
        "Circles mark early values and the true endpoint. Diamonds extend the line through the early values. Rates 0.95 and 5. Crossover at 0.62.",
    )


def pulse_encoders():
    root = OUT / "pulse_transfer"
    means = {r["model"]: r for r in read(root / "means.csv")}

    def err(name, outcome):
        return float(means[name][outcome])

    left = "fixed_swiglu"
    right = "fixed_mlp"

    def percentages(name):
        return np.asarray(
            [
                100
                * (
                    1
                    - err(left, f"{name}_cell{i:02}") / err(right, f"{name}_cell{i:02}")
                )
                for i in range(24)
            ]
        )

    novel = percentages("novel")
    coarse = percentages("coarse")
    assert np.isfinite(coarse).all() and np.isfinite(novel).all() and novel.min() > 0
    fig = page(
        "The voltage gap widens on unfamiliar commands",
        "Each model gets twelve readings from a held-out device. Both history encoders use exactly the same rule to forecast the response.",
        h=6.4,
    )
    ax = fig.add_axes([0.08, 0.205, 0.35, 0.455])
    ax.set_title("Mean voltage error  /  mV", loc="left", pad=19, fontsize=14)
    for n, label, c, dy in [
        (right, "MLP", WARM, 0),
        (left, "Transformer", ACCENT, 0),
        ("swiglu", "Direct", MUTED, 0),
    ]:
        v = [err(n, k) for k in ("coarse", "novel")]
        ax.plot([0, 1], v, "o-" if n != "swiglu" else "o--", c=c, lw=2.3, ms=7)
        ax.text(
            1.07,
            v[1] + dy,
            f"{v[1]:.1f}   {label}",
            color=c,
            va="center",
            weight="bold",
        )
    ax.set_xticks([0, 1], ["Familiar", "Unfamiliar"])
    ax.set(xlim=(-0.1, 1.75), ylim=(31, 77), yticks=[35, 45, 55, 65, 75])
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    fig.text(
        0.08,
        0.108,
        "Direct predicts the changes without the response rule.",
        color=MUTED,
        fontsize=10,
    )
    ax = fig.add_axes([0.55, 0.205, 0.403, 0.455])
    ax.set_title(
        "Error reduction vs MLP  /  all 24 devices", loc="left", pad=19, fontsize=14
    )
    for j in (4.5, 7.5, 14.5):
        ax.axvline(j, color=RULE, zorder=-1)
    x = np.arange(len(novel))
    ax.vlines(x, coarse, novel, lw=1.6, color=RULE, zorder=0.8)
    ax.scatter(x, coarse, c=MUTED, s=29, label="Familiar")
    ax.scatter(x, novel, c=ACCENT, s=33, marker="D", label="Unfamiliar")
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xticks([2, 6, 11, 19], ["A", "B", "C", "D"])
    ax.set(xlim=(-0.55, 23.55), ylim=(-3, 52))
    ax.set_yticks([0, 10, 20, 30, 40, 50], [f"{k}%" for k in range(0, 51, 10)])
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=10,
        borderaxespad=0.1,
        columnspacing=0.8,
        handletextpad=0.25,
    )
    fig.text(
        0.55,
        0.108,
        "Letters group device types. Type B contains small modules.",
        color=MUTED,
        fontsize=10,
    )
    finish(
        fig,
        "pulse_encoders.png",
        "Gasper et al.  •  Mean within-device RMSE over 24 fits. Direct and the history Transformer use ordinary SwiGLU. The MLP has fewer parameters.",
    )


def difference_forecasts():
    means = {r["model"]: r for r in read(OUT / "gap_means.csv") if r["grid"] == "rapid"}
    pairs = {
        r["grid"]: r
        for r in read(OUT / "gap_contrasts.csv")
        if (r["model"], r["control"], r["metric"])
        == ("ridge_swiglu", "ridge_liquid", "rmse")
    }
    fig = page(
        "What if the recorder saves only the difference?",
        "All networks trained on individual devices. The paired test hides both original traces and gives the model their difference in either order.",
        h=6.25,
    )
    ax = fig.add_axes([0.172, 0.215, 0.276, 0.445])
    ax.set_title("Rapid  /  error in mV", loc="left", pad=18, fontsize=14)
    bars = [
        ("Direct", "liquid", "rmse", WARM),
        ("Two calls", "liquid", "odd", WARM),
        ("No change", "persist", "rmse", MUTED),
        ("Ridge", "ridge_liquid", "rmse", ACCENT),
        ("Separate*", "liquid", "separate", INK),
    ]
    for j, (_, m, k, c) in enumerate(bars):
        v = float(means[m][k])
        ax.barh(j, v, height=0.45, color=c)
        ax.text(v + 6, j, f"{v:.1f}", va="center", color=c, weight="bold")
    ax.set_yticks(range(len(bars)), [label for label, *_ in bars])
    ax.set(ylim=(4.55, -0.55), xlim=(0, 265), xticks=[0, 50, 100, 150, 200, 250])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    ax.tick_params(pad=6)
    fig.text(
        0.051,
        0.107,
        "*Separate gives the direct model both histories.",
        fontsize=10,
        color=MUTED,
    )
    ax = fig.add_axes([0.637, 0.215, 0.288, 0.445])
    ax.set_title("When did the graft help Ridge?", loc="left", pad=18, fontsize=14)
    for j, k in enumerate(("ordinary", "novel", "rapid")):
        r = pairs[k]
        counts = [int(r["n"]) - int(r["wins"]) - int(r["ties"]), int(r["negative"])]
        assert int(r["qualified"]) == 24 and int(r["n"]) == 24
        for i, (v, off) in enumerate(zip(counts, [-0.145, 0.145])):
            c = INK if i == 0 else ACCENT
            ax.barh(j + off, v, height=0.19, color=c)
            ax.text(v + 0.65, j + off, str(v), va="center", weight="bold", color=c)
    ax.set(ylim=(2.52, -0.52), xlim=(0, 27), xticks=[0, 6, 12, 18, 24])
    ax.set_yticks(range(3), ["Familiar", "Unfamiliar", "Rapid"])
    ax.tick_params(pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    fig.text(0.55, 0.107, "Training draws won", color=INK, fontsize=10, weight="bold")
    fig.text(0.725, 0.107, "Device pairs won", color=ACCENT, fontsize=10, weight="bold")
    finish(
        fig,
        "difference_forecasts.png",
        "Gasper et al.  •  Liquid feedback in the last feedforward layer. Wins count lower RMSE vs ordinary SwiGLU, each out of 24. Pairs share devices.",
    )


def peer_cost():
    rows = read(OUT / "peer_scale.csv")
    key = {
        (r["group"], r["metric"]): np.array(
            [float(r[k]) for k in ("mean", "low", "high")]
        )
        * 100
        for r in rows
    }
    groups = ["usual", "shift", "delay", "compound", "novel"]

    def column(k):
        return np.array([key[g, k] for g in groups]).T

    fig = page(
        "Other devices can reveal a hidden change in sensor scale",
        "Wrong decisions at 0.80 in five simulations. Each device supplies two noisy readings at 0.40 and shares one unknown gain.",
        h=6.5,
    )
    ax = fig.add_axes([0.13, 0.23, 0.372, 0.408])
    bx = fig.add_axes([0.586, 0.23, 0.359, 0.408])
    for a, title in [
        (ax, "What do 127 reference devices buy?"),
        (bx, "How many references did it take?"),
    ]:
        a.set_title(title, loc="left", fontsize=14, pad=36)
        a.set_axisbelow(True)
    y = np.arange(5)
    ax.set_yticks(y, ["Usual", "New rates", "New delays", "Both", "New law"])
    ax.set_ylim(4.48, -0.48)
    ax.grid(axis="x", color=RULE)
    ax.set_xticks([10, 20, 30, 40], ["10%", "20%", "30%", "40%"])
    ax.set_xlim(5, 41.5)
    left, right = column("rank127_late"), column("bound256")
    assert (left[2] + 2 < right[1]).all()
    ax.hlines(y, left[0], right[0], color=RULE, lw=3)
    for values, c, off, ha, label in [
        (left, ACCENT, -1.25, "right", "Peer rule"),
        (right, INK, 1.25, "left", "Single-device floor"),
    ]:
        m, lo, hi = values
        ax.errorbar(
            m, y, xerr=[m - lo, hi - m], color=c, fmt="o", capsize=4, lw=2, label=label
        )
        for pos, x in enumerate(m):
            ax.text(
                x + off, pos, f"{x:.1f}", va="center", ha=ha, color=c, weight="bold"
            )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.026, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    count = [1, 7, 31, 63, 127]
    u = [max(column(f"rank{n}_late")[2]) for n in count]
    assert min(u[:3]) > 23 > max(u[3:])
    bx.grid(axis="y", color=RULE)
    bx.set_xticks(y, count)
    bx.set_ylim(18, 39)
    bx.set_yticks([20, 25, 30, 35], ["20%", "25%", "30%", "35%"])
    bx.axhline(23, color=WARM, lw=1.5, ls="--")
    bx.text(-0.05, 22.4, "23% target", color=WARM, va="top", weight="bold")
    bx.plot(
        y,
        u,
        lw=2.25,
        color=INK,
        marker="o",
        ms=8,
        label="Worst upper limit over all five",
    )
    bx.legend(
        loc="lower left", bbox_to_anchor=(-0.023, 1), frameon=False, borderaxespad=0
    )
    for j, z in enumerate(u):
        c = ACCENT if z < 23 else INK
        bx.plot(j, z, "o", color=c, ms=9)
        bx.text(
            j + (0.15 if j == 1 else 0),
            z + 1.24,
            f"{z:.2f}%",
            va="bottom",
            ha="center",
            color=c,
            weight="bold",
        )
    ax.set_xlabel("Mean late error or lower bound", labelpad=8)
    bx.set_xlabel("Unlabeled devices per decision", labelpad=8)
    finish(
        fig,
        "peer_cost.png",
        "99% simultaneous intervals across 131,072 trials per panel. The single-device floor assumes log-uniform gain from 1/16 to 16. Peers share the target population.",
    )


def moved_readings():
    from regrid import GRIDS

    rows = {r["model"]: r for r in read(OUT / "regrid_pulse/means.csv")}
    fig = page(
        "When the same current step moves by one position",
        "On 18,102 recorded battery histories we moved one of twelve readings. The commands and all four future voltages stayed fixed.",
        h=6.55,
    )
    ax = fig.add_axes([0.123, 0.212, 0.309, 0.46])
    bx = fig.add_axes([0.631, 0.212, 0.311, 0.46])
    ax.set_title("Same step, different position", loc="left", pad=29, fontsize=14)
    ax.text(
        0,
        1.046,
        "Example with one change in the history",
        transform=ax.transAxes,
        color=MUTED,
    )
    for i, (name, t) in enumerate(GRIDS.items()):
        level = (t > 30).astype(int)
        ax.hlines(i, 0, 11, color=RULE, lw=2, zorder=0)
        ax.scatter(t / 10, np.full(len(t), i), s=66, color=np.where(level, ACCENT, INK))
        ax.text(
            11.65,
            i,
            f"#{1 + np.argmax(level)}",
            va="center",
            weight="bold",
            color=ACCENT,
        )
    ax.axvline(3, zorder=0, color=MUTED, lw=1, ls="--")
    ax.set(xlim=(-0.35, 12.88), ylim=(4.45, -0.45))
    ax.set_yticks(range(5), ["Uniform", "Same  A", "Moved  A", "Moved  B", "Same  B"])
    ax.set_xticks(range(12))
    ax.set_xlabel("Seconds from first reading", labelpad=8)
    bx.set_title("Voltage error after the move", loc="left", pad=29, fontsize=14)
    labels = {
        "history_flat": "Matched MLP",
        "history_wide": "Larger MLP",
        "aligned_flat": "Aligned MLP",
        "fixed_swiglu": "Transformer",
        "fixed_liquid": "Liquid graft",
        "history_gru": "GRU",
        "history_increment": "Pooled changes",
    }
    bx.set_yticks(range(len(labels)), list(labels.values()))
    bx.set_xlim(36, 56)
    bx.set_ylim(len(labels) - 0.5, -0.5)
    bx.set_xticks([36, 40, 44, 48, 52])
    bx.grid(axis="x", color=RULE)
    bx.set_axisbelow(True)
    for i, m in enumerate(labels):
        r = rows[m]
        assert int(r["passed"]) == 24
        s, p = float(r["same"]), float(r["moved"])
        bx.plot([s, p], [i, i], color=RULE, lw=4)
        bx.plot(s, i, "o", color=INK, ms=10, label=None if i else "Same")
        bx.plot(p, i, "o", color=WARM, ms=6, label=None if i else "Moved")
        bx.text(p + 0.55, i, f"{p:.1f}", color=WARM, va="center", weight="bold")
    bx.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.04, 0.988),
        ncol=2,
        borderaxespad=0,
    )
    bx.set_xlabel("Mean RMSE in mV", labelpad=8)
    finish(
        fig,
        "moved_readings.png",
        "Teal marks readings at the second current level. Numbers at left give the first such position. The right panel averages 24 training draws on 24 test devices.",
    )


def frozen_clock():
    from matplotlib.colors import LinearSegmentedColormap

    arms = {
        "ridge_swiglu": "Original Transformer",
        "duration": "Duration only",
        "mass": "Attention only",
        "first": "Duration + first block",
        "last": "Duration + last block",
        "end": "Duration + both blocks",
        "exact": "Exact repetition",
        "ridge_two_stage_both": "Trained two stages",
    }
    groups = ["exchange", "valve", "lag", "direct"]
    d = {(r["task"][6:], r["model"]): r for r in read(OUT / "fold_means.csv")}

    def ratio(t, m, g):
        r = d[t, m]
        assert r["passed"] == r["n"] == "32"
        return float(r[g + "_rmse"]) / float(r[g + "_floor"])

    fig = page(
        "The same weights can use calibration over longer steps",
        "Mean error divided by a lower bound for models denied the new device’s measurements. Values below 1 show that calibration helped.",
        h=6.6,
    )
    cmap = LinearSegmentedColormap.from_list(
        "loss", ["#08615d", "#8dd8cd", "#f7f8f7", "#fae3cf", "#da7948"]
    )
    for j, (metric, title) in enumerate(
        [("longer", "Longer commands"), ("rates", "Longer with new rates")]
    ):
        ax = fig.add_axes([0.232 + 0.395 * j, 0.162, 0.344, 0.494])
        arr = np.array([[ratio(t, m, metric) for t in groups] for m in arms])
        ax.imshow(arr, aspect="auto", vmin=0.15, vmax=1.85, cmap=cmap)
        ax.set_yticks(
            range(len(arms)), list(arms.values()) if not j else [""] * len(arms)
        )
        ax.tick_params(pad=6)
        ax.set_xticks(range(4), [t.title() for t in groups])
        ax.xaxis.tick_top()
        ax.set_title(title, loc="left", pad=13, fontsize=14)
        for (i, k), v in np.ndenumerate(arr):
            ax.text(
                k,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v < 0.44 else INK,
                weight="bold" if i in (0, 5) else "normal",
            )
        ax.axhline(6.5, color="white", lw=4)
        ax.add_patch(
            plt.Rectangle(
                (-0.5, 4.5), 4, 1, fill=False, lw=1.8, edgecolor=INK, clip_on=False
            )
        )
        if not j:
            ax.get_yticklabels()[5].set_weight("bold")
        ax.spines["bottom"].set_visible(False)
    finish(
        fig,
        "frozen_clock.png",
        "32 draws per system on shared simulated inputs. Rows 1–7 use the same frozen Transformer. The last row changes both feedforward layers during training.",
    )


def peer_models():
    from cohorts import GROUP

    base = "signed_equal_liquid"
    means = {r["model"]: r for r in read(OUT / "cohort_means.csv")}
    pairs = {
        r["metric"]: r
        for r in read(OUT / "cohort_contrasts.csv")
        if r["model"] == r["control"] == base
        and r["reference_metric"].endswith("_project_late")
    }
    assert len(pairs) == 5 and len(means) == 16
    fig = page(
        "Two uses for the same 127 reference devices",
        "In five simulations we used peers to calibrate two readings. We could then rank the frozen model’s predictions against the same peers.",
        h=6.6,
    )
    ax = fig.add_axes([0.131, 0.223, 0.343, 0.425])
    bx = fig.add_axes([0.617, 0.223, 0.338, 0.425])
    y = np.arange(len(GROUP))
    for a, title, labels in [
        (
            ax,
            "How much did ranking help?",
            ["Usual", "New rates", "New delays", "Both", "New law"],
        ),
        (
            bx,
            "Did it need the liquid layer?",
            ["Liquid", "SwiGLU", "GRU", "MLP", "Direct ratio"],
        ),
    ]:
        a.set_title(title, loc="left", fontsize=14, pad=37)
        a.set_ylim(4.48, -0.48)
        a.set_yticks(y, labels)
        a.set_axisbelow(True)
        a.grid(axis="x", color=RULE)
    r = [pairs[g + "_ratio_late"] for g in GROUP]
    m, lo, hi = np.array(
        [[100 * float(t[k]) for t in r] for k in ("benefit", "low", "high")]
    )
    assert [int(t["direction"]) for t in r] == [0, 1, 1, 1, 0]
    ax.text(
        0,
        1.061,
        "Liquid Transformer with signed training targets",
        transform=ax.transAxes,
        fontsize=10.5,
        color=MUTED,
    )
    ax.axvline(0, color=INK, lw=1)
    for i, t in enumerate(r):
        c = ACCENT if t["direction"] == "1" else MUTED
        ax.errorbar(
            m[i],
            i,
            xerr=[[m[i] - lo[i]], [hi[i] - m[i]]],
            color=c,
            fmt="o",
            ms=7,
            capsize=4,
            lw=2,
        )
        ax.text(hi[i] + 0.3, i, f"{m[i]:.2f}", va="center", color=c, weight="bold")
    ax.set_xlim(-0.44, 12)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Late errors avoided per 100 decisions", labelpad=9)
    for g, label, c, j in [
        ("shift", "New rates", INK, -0.155),
        ("compound", "Both changes", WARM, 0.155),
    ]:
        vals = [
            100 * float(means["signed_equal_" + k][g + "_ratio_late"])
            for k in ("liquid", "swiglu", "gru", "mlp")
        ]
        vals.append(100 * float(means[base][g + "_angle_late"]))
        bx.scatter(vals, y + j, s=54, color=c, label=label)
        for x, i in zip(vals, y, strict=True):
            bx.text(
                x + 0.57,
                i + j,
                f"{x:.1f}",
                va="center",
                weight="bold",
                color=c,
                fontsize=10,
            )
    bx.set_xlim(10, 25.5)
    bx.set_xticks([10, 15, 20, 25], ["10%", "15%", "20%", "25%"])
    bx.axvline(25, lw=1.5, color=INK, ls="--")
    bx.set_xlabel("Wrong late decisions with ranking", labelpad=9)
    bx.legend(
        loc="lower left",
        bbox_to_anchor=(-0.028, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handletextpad=0.3,
        columnspacing=1.1,
    )
    finish(
        fig,
        "peer_models.png",
        "Left shows paired gains over extending the trend, with 95% intervals across 32 training draws. Green meets all criteria. Right shows mean errors.",
    )


def gain_probe():
    from scripts.gain_probe import P, Q, proof

    result = json.loads((OUT / "gain_probe.json").read_text())
    assert json.loads(json.dumps(proof())) == result
    fig = page(
        "Four short commands reveal the sensor wiring",
        "A weighted average and half a difference can agree through any three short commands. A fourth makes a guaranteed test possible.",
        h=6.65,
    )
    a = fig.add_axes([0.077, 0.214, 0.385, 0.443])
    b = fig.add_axes([0.567, 0.468, 0.375, 0.188])
    c = fig.add_axes([0.567, 0.214, 0.375, 0.105])
    a.set_title(
        "Two possible responses to a constant +1", loc="left", pad=23, fontsize=14
    )
    a.set_axisbelow(True)
    a.grid(axis="y", color=RULE)
    time = np.linspace(0, 8, 1601)

    def path(parts):
        y = np.zeros_like(time)
        for mass, r, s in parts:
            v = np.exp(-r * time / 1000)
            if s:
                v = (s * v - r * np.exp(-s * time / 1000)) / (s - r)
            y += mass * (1 - v) / 100000
        return y

    avg = path(P)
    diff = (path(Q) - avg) / 2
    cutoff = 3 * 0.325
    assert np.max(abs(avg - diff)[time <= cutoff]) < 0.01
    a.axvspan(0, cutoff, color=RULE, alpha=0.66)
    a.plot(time, avg, lw=2.8, color=ACCENT)
    a.plot(time, diff, lw=2.8, color=WARM, linestyle="--")
    a.text(5.15, 0.73, "Weighted average", color=ACCENT, weight="bold")
    a.text(4.42, 0.19, "Half a difference", color=WARM, weight="bold")
    a.annotate(
        "First three holds",
        xy=(0.47, 0.58),
        xytext=(1.5, 0.82),
        arrowprops=dict(arrowstyle="->", color=MUTED),
        color=MUTED,
        fontsize=10,
    )
    a.set(
        xlim=(0, 8),
        ylim=(0, 1.02),
        xticks=[0, 2, 4, 6, 8],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.set_xlabel("Time since the command began", labelpad=7)
    b.set_title(
        "The four commands, each held for 0.325", loc="left", fontsize=14, pad=23
    )
    b.axhline(0, color=RULE, lw=1.5)
    steps = [1, 1, -0.69, 0.365]
    b.bar(np.arange(4), steps, width=0.96, color=INK)
    for i, (y, s) in enumerate(
        zip(steps, ["+1", "+1", "−0.69", "+0.365"], strict=True)
    ):
        b.text(i, y / 2, s, ha="center", va="center", color="white", weight="bold")
    b.set(xlim=(-0.5, 3.5), ylim=(-0.80, 1.06))
    b.set_axis_off()
    c.set_title(
        "Possible final readings including noise", loc="left", fontsize=12, pad=10
    )
    c.barh([0, 0], [0.17, 0.17], left=[-0.085, 0.095], height=0.5, color=[WARM, ACCENT])
    c.text(
        0,
        0,
        "Half a difference",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=10,
    )
    c.text(
        0.18,
        0,
        "Weighted average",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=10,
    )
    c.axvline(0.09, color=INK, linestyle=":", lw=1.25)
    c.set(xlim=(-0.086, 0.266), ylim=(-0.48, 0.48), yticks=[])
    c.set_xticks([-0.085, 0.09, 0.265], ["−0.085", "Cut at 0.09", "0.265"])
    finish(
        fig,
        "gain_probe.png",
        "Proof for mixtures of one- and two-stage filters starting from rest, with absolute reading error at most 0.005. The curves at left are an example.",
    )


def teaching():
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    data = {(r["task"][6:], r["model"]): r for r in read(OUT / "retro_means.csv")}
    methods = {
        "ridge_swiglu": "Original Transformer",
        "raw_liquid": "Feedback branch",
        "raw_gru": "GRU branch",
        "raw_linear": "Linear branch",
        "end": "Clock only",
        "end_liquid": "Clock + feedback",
        "ridge_two_stage_both": "Train two stages",
        "repeat": "Repeat two stages",
    }
    systems = ("exchange", "valve", "lag")

    def ratio(t, m, g, copies):
        use = "ridge_two_stage_both" if m == "repeat" else m
        r = data[t, use]
        assert r["passed"] == r["n"] == "24"
        key = copies if m == "repeat" else g
        return float(r[key + "_rmse"]) / float(r[g + "_floor"])

    fig = page(
        "How far does learning from repeated commands transfer?",
        "Forecast error relative to the limit for ignoring measurements. Values below 1 show that calibration helped.",
        h=6.65,
    )
    cmap = LinearSegmentedColormap.from_list(
        "measurement", ["#065851", "#9bdfcf", "#f5f8f7", "#fce2c9", "#db804b"]
    )
    scale = TwoSlopeNorm(vmin=-2.1, vcenter=0, vmax=2.5)
    for j, (g, copies) in enumerate(
        [("longer", "equal"), ("four", "repeat_four"), ("eight", "repeat_eight")]
    ):
        ax = fig.add_axes([0.228 + 0.253 * j, 0.16, 0.23, 0.497])
        arr = np.array([[ratio(t, m, g, copies) for t in systems] for m in methods])
        ax.imshow(np.log2(arr), aspect="auto", cmap=cmap, norm=scale)
        ax.set_title(f"{2 ** (j + 1)} short intervals", pad=13, loc="left", fontsize=14)
        ax.set_yticks(
            range(len(methods)),
            list(methods.values()) if not j else [""] * len(methods),
        )
        ax.set_xticks(range(3), [t.title() for t in systems])
        ax.xaxis.tick_top()
        ax.tick_params(pad=6)
        for (i, k), z in np.ndenumerate(arr):
            ax.text(
                k,
                i,
                f"{z:.2f}",
                ha="center",
                va="center",
                weight="bold" if z < 1 else "normal",
                color="white" if z < 0.34 else INK,
            )
        ax.axhline(5.5, color="white", lw=4)
        ax.axhline(6.5, color="white", lw=3)
    finish(
        fig,
        "teaching.png",
        "Each cell averages 24 training draws on one simulation panel. Only the bottom row uses one model input per short interval.",
    )


def long_clocks():
    data = {(r["task"][6:], r["model"]): r for r in read(OUT / "hold_means.csv")}
    systems = ["exchange", "valve", "lag"]
    base = "ridge_two_stage_both"

    def value(key, grid="eight_rmse"):
        return np.mean([float(data[t, key][grid]) for t in systems])

    def branch(method):
        return value("two_stage_both_" + method)

    scores = [
        ("Both clocks short", branch("short")),
        ("Unchanged", value(base)),
        ("Attention only", branch("mass")),
        ("Embedding only", branch("duration")),
        ("Embedding + attention", branch("end")),
        ("Plus decay correction", branch("decay")),
        ("Eight actual updates", value(base, "repeat_eight_rmse")),
    ]
    fig = page(
        "Two clocks in the same trained Transformer",
        "On eightfold holds, shortening the duration seen by the embedding cut error. Shortening the state update too raised it.",
        h=6.55,
    )
    ax = fig.add_axes([0.207, 0.185, 0.313, 0.482])
    ax.set_title("Mean error on delayed systems", loc="left", pad=16, fontsize=14)
    x = np.array([z for _, z in scores])
    y = np.arange(len(x))
    ax.barh(y, x, color=[WARM, INK, INK, ACCENT, ACCENT, ACCENT, MUTED], height=0.57)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.505)
    ax.set_yticks(y, [s for s, _ in scores])
    ax.tick_params(pad=7)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    for j, v in enumerate(x):
        ax.text(
            v + 0.011,
            j,
            f"{v:.3f}",
            va="center",
            color=INK,
            weight="bold" if j == 3 else "normal",
        )
    rows = read(OUT / "hold_equivalence.csv")
    right = fig.add_axes([0.664, 0.185, 0.298, 0.482])
    right.set_title(
        "Eight updates minus embedding only", loc="left", pad=16, fontsize=14
    )
    right.axvspan(-0.01, 0.01, color="#e6f3ef")
    right.axvline(0, color=MUTED, lw=1.3)
    for n in (-0.01, 0.01):
        right.axvline(n, color=ACCENT, lw=1.6)
    for i, t in enumerate(systems + ["direct"]):
        matches = [
            r
            for r in rows
            if r["metric"] == "eight_rmse"
            and r["task"] == "blend_" + t
            and r["model"] == "two_stage_both_duration"
        ]
        assert len(matches) == 1 and matches[0]["equivalent"] == "1"
        l, r, v = [float(matches[0][q]) for q in ("low", "high", "benefit")]
        right.plot([l, r], [i, i], lw=3, color=ACCENT, solid_capstyle="round")
        right.scatter([v], [i], s=66, color=INK, zorder=3, edgecolor="white")
    right.set_yticks(range(4), [s.title() for s in systems + ["direct"]])
    right.set_ylim(3.55, -0.72)
    right.set_xlim(-0.011, 0.011)
    right.set_xticks(
        [-0.01, -0.005, 0, 0.005, 0.01], ["−.010", "−.005", "0", ".005", ".010"]
    )
    right.tick_params(pad=7)
    finish(
        fig,
        "long_clocks.png",
        "Each law uses 24 paired training draws. All four simultaneous intervals lie inside the prespecified ±.010 tolerance for mean RMSE.",
    )


def probe_curve():
    folder = OUT / "probe_curve"
    model = json.loads((folder / "model.json").read_text())
    proof = json.loads((folder / "certificate.json").read_text())
    rows = read(folder / "bounds.csv")
    t = np.array([int(r["tick"]) for r in rows]) / 1000
    interval = np.array([int(r["interval"]) for r in rows]) / proof["scale"]
    vertices = np.array([int(r["upper"]) for r in rows]) / proof["scale"]
    assert np.isclose(interval.max(), proof["worst"] / proof["scale"])
    assert model["times"] == [int(r["tick"]) for r in rows]
    fig = page(
        "Forecasting the whole response from four readings",
        "The learner sees clean examples only through 0.975. On a new mixture the four short holds end at 1.30. Restart before forecasting.",
        h=6.5,
    )
    ax = fig.add_axes([0.080, 0.203, 0.373, 0.47])
    ax.set_title("Three samples per reference", loc="left", fontsize=14, pad=16)
    refs = np.loadtxt(folder / "references.csv", delimiter=",", skiprows=1)
    assert refs.shape == (150, 3)
    for n in range(3):
        y = refs[:, n]
        ax.scatter(
            np.full(150, (n + 1) * 0.325), y, s=18, linewidths=0, color=INK, alpha=0.27
        )
    ax.axvspan(0.975, 2.4, color=RULE, alpha=0.33)
    ax.text(
        1.68,
        0.52,
        "No later targets\nsupplied",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=11,
    )
    ax.set_xticks(
        [0, 0.325, 0.65, 0.975, 1.6, 2.4], ["0", ".325", ".65", ".975", "1.6", "2.4"]
    )
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    right = fig.add_axes([0.567, 0.203, 0.392, 0.47])
    right.set_title(
        "Worst-case error bounds after restart", loc="left", fontsize=14, pad=16
    )
    right.axhline(0.05, color=WARM, linewidth=1.5, linestyle="--")
    right.text(
        0.045,
        0.0518,
        "Required error below .05",
        fontsize=10.7,
        color=WARM,
        va="bottom",
    )
    right.stairs(
        interval[1:], t, baseline=None, color=ACCENT, lw=2, label="Entire interval"
    )
    right.plot(t, vertices, color=INK, marker=".", ms=4, lw=0, label="At each knot")
    right.set_ylim(-0.002, 0.061)
    right.set_xticks(
        np.linspace(0, 2.4, 7), ["0", ".4", ".8", "1.2", "1.6", "2.0", "2.4"]
    )
    right.set_yticks(
        [0, 0.01, 0.02, 0.03, 0.04, 0.05], ["0", ".01", ".02", ".03", ".04", ".05"]
    )
    right.legend(
        frameon=False,
        fontsize=10.6,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.82),
        borderaxespad=0,
    )
    for item, label in [
        (ax, "Time since the reference step"),
        (right, "Time since the new step"),
    ]:
        item.set_xlim(-0.02, 2.43)
        item.set_axisbelow(True)
        item.grid(axis="y", color=RULE)
        item.tick_params(pad=6)
        item.set_xlabel(label, labelpad=9)
    finish(
        fig,
        "probe_curve.png",
        "All mixtures of the specified filters and their half differences. Each measurement can be off by .005. A finer time grid tightens the bound near 2.4.",
    )


def flux_transfer():
    values = read(OUT / "flux_contrasts.csv")
    ix = {(r["band"], r["model"], r["control"], r["metric"]): r for r in values}
    assert len(ix) == 15228

    def score(band, a, b, k="coarse_rmse"):
        if (band, a, b, k) in ix:
            r, sign = ix[band, a, b, k], 1
        else:
            r, sign = ix[band, b, a, k], -1
        avg, lo, hi = -100 * np.expm1(
            -sign * np.array([float(r[j]) for j in ("benefit", "low", "high")])
        )
        return avg, min(lo, hi), max(lo, hi), sign * int(r["direction"])

    fig = page(
        "Calibration helped within the same frequency band",
        "Reduction in 16-step forecast RMSE on four materials. Both training sets face the same slow test paths at 50 °C.",
        h=6.75,
    )
    fig.text(
        0.04,
        0.725,
        "DENSE    50 and 80 kHz  ·  steps lengthen 4×",
        color=ACCENT,
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.53,
        0.725,
        "FAST    200 to 800 kHz  ·  frequency decreases",
        color=WARM,
        fontsize=11,
        weight="bold",
    )
    a = "path_ridge_swiglu"
    left = [
        ("Ordinary SwiGLU", a, "swiglu"),
        ("Operator bank", a, "control_bank"),
        ("Boosted trees", a, "control_boost"),
        ("Uncalibrated path", a, "path_swiglu"),
        ("Both blocks, two stages", a, "path_lag_both"),
        ("Calibrated feedback", a, "path_ridge_positive"),
    ]
    right = [
        (label, "path_ridge_" + arm, "path_" + arm)
        for arm, label in (
            ("swiglu", "SwiGLU"),
            ("positive", "Positive"),
            ("linear", "Linear"),
            ("opposed", "Opposed"),
        )
    ]
    for i, series in enumerate([left, right]):
        ax = fig.add_axes(
            [0.163 if not i else 0.632, 0.198, 0.306 if not i else 0.322, 0.406]
        )
        ax.set_title(
            (
                "Calibrated path SwiGLU vs alternatives",
                "Adding calibration within each model",
            )[i],
            loc="center",
            pad=14,
            fontsize=13,
        )
        ax.set_xticks(
            (
                [-20, -10, 0, 10, 20, 30, 40, 50, 60]
                if not i
                else [-20, -10, 0, 10, 20, 30]
            )
        )
        ax.set_xlim((-21, 68) if not i else (-22, 34))
        ax.set_yticks(np.arange(len(series)), [v[0] for v in series])
        ax.set_ylim(len(series) - 0.48, -0.52)
        ax.set_xlabel("Lower error to the right  (%)", labelpad=9)
        ax.grid(axis="x", color=RULE, alpha=0.72)
        ax.axvline(0, lw=1.15, color=MUTED)
        for j, (label, one, two) in enumerate(series):
            for band, color, y in [
                ("dense", ACCENT, j - 0.145),
                ("fast", WARM, j + 0.145),
            ]:
                gain, lo, hi, d = score(band, one, two)
                full = d == 1 and score(band, one, two, "separate_rmse")[-1] == 1
                assert full == (band == "dense" and two != "path_ridge_positive")
                ax.plot([lo, hi], [y, y], color=color, lw=2)
                ax.scatter(
                    gain,
                    y,
                    edgecolors=color,
                    facecolors=color if full else "white",
                    s=48,
                    lw=1.6,
                    zorder=4,
                )
                ax.annotate(
                    f"{gain:+.1f}".replace("-", "−"),
                    (hi if gain > 0 else lo, y),
                    xytext=(7 if gain > 0 else -7, 0),
                    textcoords="offset points",
                    ha="left" if gain > 0 else "right",
                    va="center",
                    color=color,
                    fontsize=10.5,
                    weight="bold" if full else "normal",
                )
    finish(
        fig,
        "flux_transfer.png",
        "Filled points pass on all windows and on separate waveform groups. Lines give paired 95% intervals across 24 fits per material.",
    )


def return_orders():
    from scripts.return_orders import B, P, N, SCALE
    from scripts.return_witness import LEFT, RIGHT, MASS
    from plants import advance

    data = json.loads((OUT / "return_orders.json").read_text())
    assert data["scale"] == SCALE and data["center"] == B and data["extreme"] == P

    def response(panel):
        weight, a0, a1, b = np.transpose(panel)
        dt = 0.325 / 160
        h = g = np.zeros(len(b))
        values = [0.0]
        for m in (0, 1, 0):
            for _ in range(160):
                g, h = advance("lag", g, h, 1, m, dt, (a1 if m else a0) / 5, b / 5)
                values.append(np.where(b, g, h) @ weight / MASS)
        return np.array(values)

    a, b = map(response, (LEFT, RIGHT))
    assert np.max(np.abs(a[:321] - b[:321])) < 1e-12
    for row, key in ((a, "probe_left"), (b, "probe_right")):
        lo, hi = data[key]
        assert lo / SCALE < row[-1] < hi / SCALE
    fig = page(
        "A return to the first mode reveals a hidden difference",
        "The two simulated instruments swap the mode labels. We want to pick a balanced order of 32 intervals after a fresh start.",
        h=6.1,
    )
    left = fig.add_axes([0.074, 0.206, 0.389, 0.45])
    left.set_title(
        "Difference in response during the test", pad=30, loc="left", fontsize=13
    )
    ticks = np.linspace(0, 0.975, len(a))
    left.plot(ticks, 1000 * (a - b), lw=3, color=ACCENT)
    left.axvspan(0.325, 0.65, color=RULE, alpha=0.42)
    left.axhline(10, ls="--", lw=1.3, color=MUTED)
    left.text(0.016, 10.8, "Separation needed with ±.005 noise", color=MUTED)
    left.scatter([0.975], [1000 * (a[-1] - b[-1])], s=55, color=ACCENT, clip_on=False)
    for t, k in enumerate("010"):
        left.text(
            (t + 0.5) / 3,
            1.04,
            "Mode " + k,
            transform=left.transAxes,
            color=MUTED,
            ha="center",
            weight="bold",
        )
    left.text(0.948, 16.2, "15.91", ha="right", weight="bold", color=ACCENT)
    left.text(
        0.325,
        1,
        "Identical through the first switch",
        ha="center",
        color=INK,
        fontsize=10,
    )
    left.set(ylim=(-0.8, 18.5), xlim=(0, 0.975), ylabel="Gap (thousandths)")
    left.set_xticks([0, 0.325, 0.65, 0.975], ["0", ".325", ".650", ".975"])
    left.set_xlabel("Time since the unit step")
    r = fig.add_axes([0.566, 0.48, 0.384, 0.209])
    r.set_title("Smallest worst expected loss", pad=12, loc="left", fontsize=13)
    for i, (key, title, color) in enumerate(
        [
            ("no_return", "Any number of one-switch tests", MUTED),
            ("three", "One three-interval test", ACCENT),
        ]
    ):
        val = np.mean(data[key]) / SCALE * 1000
        r.barh(1 - i, val, color=color, height=0.4)
        r.text(
            0.12, 1 - i, title, color="white", weight="bold", va="center", fontsize=10
        )
        r.text(val + 0.12, 1 - i, f"{val:.3f}", va="center", color=color, weight="bold")
    r.set(xlim=(0, 8.4), ylim=(-0.5, 1.46))
    r.axis("off")
    s = fig.add_axes([0.566, 0.235, 0.365, 0.12])
    s.set_title("Examples of optimal schedules", pad=11, loc="left", fontsize=12)
    for i, word in enumerate((P, B)):
        s.bar(
            np.arange(2 * N),
            [0.76] * (2 * N),
            bottom=1 - i,
            color=[ACCENT if x == "0" else WARM for x in word],
            width=0.91,
        )
    s.set(xlim=(-0.5, 2 * N - 0.5), ylim=(-0.06, 1.86))
    s.text(0, -0.32, "Mode 0", color=ACCENT, transform=s.transAxes, weight="bold")
    s.text(0.19, -0.32, "Mode 1", color=WARM, transform=s.transAxes, weight="bold")
    s.text(
        0.39,
        -0.32,
        "Top, first sensor. Bottom, equal mix.",
        transform=s.transAxes,
        color=MUTED,
        fontsize=9.3,
    )
    s.axis("off")
    finish(
        fig,
        "return_orders.png",
        "The controller knows the pair. Its unknown mixing weight ranges from 0 to 1. Loss is the shortfall in final response, in thousandths.",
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
    return_orders()
    flux_transfer()
    probe_curve()
    long_clocks()
    teaching()
    gain_probe()
    peer_models()
    frozen_clock()
    moved_readings()
    peer_cost()
    difference_forecasts()
    pulse_encoders()
    ratio_winner()
    joint_choices()
    ranking_choices()
    mixed_sensors()
    rotating_schedule()
    learning_choices()
    matched_attention()
    sampling_limit()
    early_decisions()
    goal_dependence()
    one_reading()
    order_transfer()
    rest_keys()
    calibration_time()
    sign_return()
    deadlines_rank()
    response_selection()
    horizon_choices()
    splice_paths()
    history_choice()
    schedule_map()
    tank_pilot()
    calibration_basis()
    command_memory()
    calibration_pairs()
    recordings()
    graft_cost()
    graft()
    curve_coupling()
    curves_window()
    mixing_kicks()
    curves_active()
    curves_identification()
    mixing_sensitivity()
    impact_reduction()
    impact()
    mixing_orders()
    mixing_width()
    mixing_twins()
    encoder_fit()
    encoder_starts()
    mixing_jitter()
    mixing_grid()
    mixing_active()
    mixing_precision()
    mixing_risk()
    mixing_fit()
    switch_repeats()
    motifs_validation()
    motifs_window()
    motifs_gauss()
    motifs_effect()
    motifs_fit()
    switch_multiscale()
    switch_acquisition()
    switch_adaptation()
    retiming()
    switch_visibility()
    unitary_forecasts()
    planar_recovery()
    planar_phase()
    planar_switch()
    speed_comparisons()
    readout_uncertainty()
    readout_switch()
    readout_noisy()
    endpoint_budget()
    hidden_turns()
    endpoint_validation()
    endpoint_physics()
    endpoint_cancellation()
    torus_deployment()
    motion_storage()
    broad_comparisons()
    torus_comparisons()
    orbit_swap()
    orbit_comparisons()
    solver_rates()
    flow_rates()
    frequency()
    sensor_calibration()
    surface_parameters()
    detector_gap()
    target_gain()
    clock_holdout()
    signed_choice()
    signed_clock()
    order_filter()
    learned_ranks()
    hidden_changes()
    rank_cost()
    harmonic_selection()
    polarity()
    innovation_length()
    feature_length()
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
