"""Render the locked comparison, numerical controls and finite-action stress tests from the ledgers."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from scripts.compare import OUT

INK = "#122B3F"
MUTED = "#506475"
ACCENT = "#007E76"
WARM = "#BF5829"
RULE = "#DBE4E9"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": RULE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def page(title, subtitle, h=5.7):
    fig = plt.figure(figsize=(14, h), facecolor="white")
    fig.text(0.038, 0.93, title, fontsize=21, weight="bold", va="top")
    fig.text(0.039, 0.83, subtitle, fontsize=12, color=MUTED, va="top")
    return fig


def finish(fig, name, note):
    fig.text(0.039, 0.045, note, color=MUTED, fontsize=10)
    fig.canvas.draw()
    for label in fig.texts:
        box = label.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width, (name, label.get_text())
    fig.savefig(OUT / f"{name}.png", dpi=155)
    plt.close(fig)


def confirmation():
    data = read("heldout_contrasts")
    models = [("liquid", "swiglu"), ("liquid", "gru"), ("liquid", "affine"), ("cfc", "swiglu")]
    assert len(data) == 12 and sum(r["confirmed"] == "True" for r in data) == 3
    fig = page(
        "Feedback cleared all three comparisons on switching alone",
        "Held-out H2 results across 12 paired training seeds. Positive differences favor the first model in each row.",
    )
    panels = [
        ("register", "Register", "Accuracy gain, percentage points", [-30, -15, 0, 15, 30, 45]),
        ("pendulum", "Pendulum", "Rollout RMSE reduction", [-0.04, -0.02, 0, 0.02]),
        ("switching", "Switching", "Rollout RMSE reduction", [-0.15, -0.075, 0, 0.075, 0.15]),
    ]
    for j, (task, title, label, ticks) in enumerate(panels):
        ax = fig.add_axes([0.18 + j * 0.268, 0.24, 0.197, 0.39])
        ax.set_title(title, loc="left", pad=20, fontsize=14)
        ax.text(1.25, 1.12, "Holm p", fontsize=10, color=MUTED, ha="right", transform=ax.transAxes)
        ax.axvline(0, color=INK, lw=1, alpha=0.6)
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.55, 3.55)
        ax.set_yticks(
            range(4),
            ["CfC vs SwiGLU", "Feedback vs affine", "Feedback vs GRU", "Feedback vs SwiGLU"]
            if not j
            else [],
        )
        ax.tick_params(axis="both", pad=8)
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0] - 0.035 * np.ptp(ticks), ticks[-1] + 0.035 * np.ptp(ticks))
        ax.set_xlabel(label, labelpad=11, fontsize=10)
        for y, (arm, control) in enumerate(reversed(models)):
            (r,) = [v for v in data if (v["task"], v["arm"], v["control"]) == (task, arm, control)]
            gain, low, high = (
                float(r[k]) * (100 if not j else 1) for k in ("benefit", "low", "high")
            )
            passed = r["confirmed"] == "True"
            color = ACCENT if passed else MUTED
            ax.plot([low, high], [y, y], lw=2.5, color=color, solid_capstyle="round")
            ax.plot(gain, y, marker="D" if passed else "o", ms=8, color=color, mec="white", mew=1)
            ax.text(
                1.25,
                y,
                f"{float(r['p_holm']):.3f}",
                va="center",
                ha="right",
                color=color,
                fontsize=11,
                weight="bold" if passed else "normal",
                transform=ax.get_yaxis_transform(),
            )
    finish(
        fig,
        "confirmation",
        "Bars show paired 95% Student intervals. Diamonds pass the frozen direction, size, ID and H1 checks plus a two-sided sign-flip test adjusted across 12 comparisons.",
    )


def switching():
    raw = [r for r in read("heldout") if r["task"] == "switching"]

    def values(arm, variant="long_fit", field="h2"):
        rs = sorted(
            (r for r in raw if r["variant"] == variant and r["arm"] == arm),
            key=lambda r: int(r["seed"]),
        )
        assert len(rs) == 12
        return np.array([float(r[field]) for r in rs])

    fig = page(
        "Shorter inference steps narrow the feedback advantage",
        "Switching task at H2. Each point on the left averages 12 seeds. On the right, each small dot is a trained model.",
    )
    a, b = fig.add_axes([0.157, 0.22, 0.321, 0.39]), fig.add_axes([0.646, 0.22, 0.3, 0.39])
    a.set_title("Change the inference grid", loc="left", fontsize=14, pad=31)
    b.set_title("Change what depends on state", loc="left", fontsize=14, pad=31)
    a.set_yticks(range(5), ["GRU, 3× updates", "Feedback", "Affine", "GRU", "SwiGLU"])
    a.set_xlim(0, 0.23)
    a.set_ylim(-0.6, 4.6)
    a.legend(
        handles=[
            Line2D([], [], marker="o", color=c, linestyle="none", label=label)
            for c, label in [(INK, "One step"), (ACCENT, "Four substeps")]
        ],
        bbox_to_anchor=(-0.02, 1.13),
        loc="upper left",
        frameon=False,
        fontsize=10,
        ncol=2,
        columnspacing=1.3,
        borderpad=0,
        handletextpad=0.3,
    )
    for y, arm in enumerate(("gru", "liquid", "affine", "gru", "swiglu")):
        v = "long_fit" if y else "matched_gru"
        coarse = values(arm, v).mean()
        fine = values(arm, v, "test_h2_fine_rollout").mean()
        a.plot([fine, coarse], [y, y], lw=2, color=RULE)
        for x, c in [(fine, ACCENT), (coarse, INK)]:
            a.plot(x, y, "o", color=c, ms=8)
            a.text(x + 0.006, y, f"{x:.3f}", va="center", color=c, fontsize=10)
    b.text(
        0,
        1.04,
        "One step per interval, separate rate and target maps",
        transform=b.transAxes,
        color=MUTED,
        fontsize=10,
    )
    b.set_yticks(range(4), ["Both", "Target only", "Rate only", "Neither"])
    b.set_xlim(0, 0.25)
    b.set_ylim(-0.54, 3.54)
    for y, arm in enumerate(("split_both", "split_value", "split_rate", "split_none")):
        scores = values(arm, "mechanism")
        b.scatter(
            scores,
            y + np.linspace(-0.145, 0.145, 12),
            s=22,
            color=INK,
            alpha=0.35,
            edgecolors="none",
        )
        b.plot(scores.mean(), y, "D", color=WARM, ms=8, mec="white")
        b.text(
            1.015,
            y,
            f"{scores.mean():.3f}",
            color=WARM,
            va="center",
            ha="left",
            transform=b.get_yaxis_transform(),
            fontsize=10,
        )
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE)
        ax.tick_params(pad=7)
        ax.set_xlabel("Rollout RMSE   ·   lower is better", labelpad=10)
    finish(
        fig,
        "switching",
        "Four substeps share the original controls and use predicted observations only. The longer GRU trained for 3,072 updates. Orange diamonds mark the ablation means.",
    )


def action_stress():
    first = {(r["task"], r["arm"]): r for r in read("words_means")}
    transfer = {(r["task"], r["arm"]): r for r in read("transfer_means")}
    models = ["point_gru", "point_lstm", "point_cfc", "point_direct", "win2_cfc", "win2_direct"]
    labels = [
        "Point GRU",
        "Point LSTM",
        "Point CfC",
        "Point direct",
        "Two-key CfC",
        "Two-key direct",
    ]
    fig = page(
        "Perfect random-word accuracy can hide a broken update rule",
        "Left, final accuracy on random actions and waits. Center and right, number of seeds correct at every tested position.",
        6.25,
    )
    left, middle, right = [
        fig.add_axes(rect)
        for rect in [
            (0.162, 0.225, 0.303, 0.405),
            (0.503, 0.225, 0.166, 0.405),
            (0.705, 0.225, 0.257, 0.405),
        ]
    ]
    cmap = LinearSegmentedColormap.from_list("teal", ["#EDF3F5", "#95D3C8", ACCENT, "#005248"])
    mats = []
    for m in models:
        a, b = [first[k, m] for k in ("dihedral", "permutation")]
        c = [transfer["dense_" + k, m] for k in ("square8", "even12", "vertex8")]
        pcts = [float(row[k]) for row in (a, b) for k in ("act192", "end192")]
        assert all(int(r["n"]) == 8 for r in (a, b)) and all(int(r["n"]) == 12 for r in c)
        mats.append(
            (pcts, [int(row["joint"]) for row in (a, b)], [int(row["n_perfect"]) for row in c])
        )
    panels = [
        (left, "192-token final accuracy", ["D4 act", "D4 wait", "S5 act", "S5 wait"], 1),
        (middle, "All tests, out of 8", ["D4", "S5"], 8),
        (right, "New actions, out of 12", ["Square", "Even", "Vertex"], 12),
    ]
    for j, (ax, title, cols, denom) in enumerate(panels):
        vals = np.array([v[j] for v in mats])
        ax.imshow(vals / denom, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_yticks(range(len(models)), labels if j == 0 else [])
        ax.set_xticks(range(len(cols)), cols)
        ax.set_title(title, fontsize=13, loc="left", pad=14)
        ax.tick_params(pad=9)
        for i, row in enumerate(vals):
            for k, x in enumerate(row):
                txt = f"{x:.1%}" if not j else str(x)
                ax.text(
                    k,
                    i,
                    txt,
                    color="white" if x / denom >= 0.54 else INK,
                    ha="center",
                    va="center",
                    fontweight="bold" if x == denom else "normal",
                )
        for k in range(len(cols) - 1):
            ax.axvline(k + 0.5, color="white", lw=2.5)
        for k in range(len(labels) - 1):
            ax.axhline(k + 0.5, color="white", lw=2.5)
    fig.text(
        0.039,
        0.114,
        "D4 and S5 act on four and five vertices. Wait appends identities after step 24. The center includes repeated motifs in float32 and float64.",
        fontsize=10,
        color=MUTED,
    )
    finish(
        fig,
        "action_stress",
        "The right panel includes all dense-label seeds and periodic inputs. Passing these finite tests leaves open whether a model is correct on every word.",
    )


def physical_controls():
    structured = {(r["task"], r["arm"]): r for r in read("structured_means")}
    bank = {r["arm"]: r for r in read("amplitude_means") if r["bank"] == "validation"}
    fig = page(
        "The strongest physical control depends on the system",
        "Eight seeds per neural model. The oscillator, cascade, relay and Duffing systems use simulated data. The circuit is a measured device.",
        6,
    )
    a, b = fig.add_axes([0.129, 0.24, 0.315, 0.38]), fig.add_axes([0.57, 0.24, 0.365, 0.38])

    def panel(ax, labels, lines, title, xlabel, stop):
        ax.set_title(title, loc="left", pad=32, fontsize=14)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(-0.65, len(labels) - 0.35)
        ax.set_xlim(0, stop)
        ax.tick_params(pad=7)
        ax.set_xlabel(xlabel, labelpad=10)
        for i, (x, y) in enumerate(zip(lines[0][2], lines[1][2], strict=True)):
            ax.plot([x, y], [i, i], lw=2, color=RULE)
        for name, c, values in lines:
            ax.scatter(
                values,
                range(len(labels)),
                label=name,
                color=c,
                s=56,
                edgecolors="white",
                lw=0.6,
                zorder=3,
            )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.015, 1.15),
            frameon=False,
            fontsize=10,
            ncol=2,
            columnspacing=1.3,
            borderpad=0,
            handletextpad=0.25,
        )

    tasks = ["duffing", "relay", "cascade", "oscillator"]
    sim = [
        (label, color, [float(structured[t, m][metric]) for t in tasks])
        for label, color, m, metric in [
            ("GRU, eight substeps", INK, "token_gru", "x8_fine_rmse"),
            ("Damped, one step", ACCENT, "linear_damped", "x8_rmse"),
        ]
    ]
    panel(
        a,
        ["Duffing", "Relay", "Cascade", "Oscillator"],
        sim,
        "Eightfold sampling intervals",
        "Endpoint RMSE   ·   lower is better",
        0.23,
    )
    models = ["token_swiglu", "token_cfc", "token_gru", "token_liquid", "tcn"]
    measured = [
        (label, c, [float(bank[m][key]) for m in models])
        for label, c, key in [
            ("1.0 V multisine", INK, "a5_rmse"),
            ("Growing amplitude", WARM, "arrow_rmse"),
        ]
    ]
    panel(
        b,
        ["SwiGLU", "CfC", "GRU", "Feedback", "TCN"],
        measured,
        "Separate circuit validation",
        "Output RMSE, volts   ·   lower is better",
        0.135,
    )
    finish(
        fig,
        "physical_controls",
        "Post-hoc controls. Simulation uses independent training commands. All circuit models share the same measured validation records from a single plant.",
    )


if __name__ == "__main__":
    confirmation()
    switching()
    action_stress()
    physical_controls()
