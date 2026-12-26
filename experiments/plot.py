"""Draw the README figures from the stored results.

    pip install matplotlib
    python experiments/plot.py

Reads results/baselines.json and results/laptop_run_metrics.csv,
writes SVG files to docs/figures/.
"""
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"     # series 1
ORANGE = "#f47230"   # series 2

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "svg.fonttype": "path",
})


def wilson(wins: int, n: int, z: float = 1.96):
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def style_axis(ax, title: str, ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=TEXT, pad=10)
    ax.set_ylabel(ylabel, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def reference_line(ax, y: float, label: str, x: float = 1.0, ha: str = "right", below: bool = False):
    """Dashed line with its name and value; ``x`` (axes fraction) places the label in free space."""
    ax.axhline(y, color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    dx = -2 if ha == "right" else (2 if ha == "left" else 0)
    ax.annotate(label, xy=(x, y), xycoords=("axes fraction", "data"), xytext=(dx, -4 if below else 4),
                textcoords="offset points", ha=ha, va="top" if below else "bottom",
                fontsize=8.5, color=TEXT_2)


def line_with_ci(ax, xs, ys, lows=None, highs=None, color=BLUE):
    if lows is not None:
        for x, lo, hi in zip(xs, lows, highs):
            ax.plot([x, x], [lo, hi], color=color, linewidth=1.5, alpha=0.45, solid_capstyle="round", zorder=2)
    ax.plot(xs, ys, color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=8, markerfacecolor=color,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)


def end_label(ax, x, y, text, dy=9, dx=0):
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha="center" if dx == 0 else "left", va="bottom" if dy > 0 else "top",
                fontsize=9, color=TEXT)


def save(fig, name: str):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


# ----------------------------------------------------------------------
def plot_search_scaling(results):
    rows = sorted((r for r in results if r["group"] == "scaling"), key=lambda r: r["sims"])
    sims = [r["sims"] for r in rows]
    xs = list(range(len(sims)))
    win = [100 * r["win_rate"] for r in rows]
    lo = [100 * r["win_rate_ci95"][0] for r in rows]
    hi = [100 * r["win_rate_ci95"][1] for r in rows]
    margin = [r["mean_payout_margin"] for r in rows]
    games = rows[0]["games"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    fig.subplots_adjust(wspace=0.28)

    style_axis(ax1, "Win rate against the rule-based player", "games won (%)")
    reference_line(ax1, 50, "even: 50%")
    line_with_ci(ax1, xs, win, lo, hi)
    ax1.set_ylim(20, 75)
    end_label(ax1, xs[0], lo[0], f"{win[0]:.1f}%", dy=-8)
    end_label(ax1, xs[-1], hi[-1], f"{win[-1]:.1f}%")

    style_axis(ax2, "Mean payout margin per game", "points")
    reference_line(ax2, 0, "even: 0")
    line_with_ci(ax2, xs, margin)
    ax2.set_ylim(-16, 8)
    end_label(ax2, xs[0], margin[0], f"{margin[0]:+.1f}", dy=-10)
    end_label(ax2, xs[-1], margin[-1], f"{margin[-1]:+.1f}")

    for ax in (ax1, ax2):
        ax.set_xticks(xs)
        ax.set_xticklabels([str(s) for s in sims])
        ax.set_xlabel("MCTS simulations per move", fontsize=9)
        ax.set_xlim(-0.4, len(xs) - 0.6)

    fig.text(0.125, -0.06,
             f"Search-only agent (hand-written evaluator, no learning). {games} games per point on paired "
             "deals; bars are 95% Wilson intervals.", fontsize=8.5, color=TEXT_2)
    save(fig, "search_scaling.svg")


def rounded_barh(ax, y, width, height, color):
    """Horizontal bar: square at the baseline, 4 px rounded at the data end."""
    if width <= 0:
        return
    radius = min(1.6, width / 2)
    ax.add_patch(FancyBboxPatch((0, y - height / 2), width, height,
                                boxstyle=f"round,pad=0,rounding_size={radius}",
                                mutation_aspect=height / 6.0, linewidth=0, facecolor=color, zorder=3))
    ax.add_patch(Rectangle((0, y - height / 2), width / 2, height, linewidth=0, facecolor=color, zorder=3))


def plot_sign_ablation(results):
    def find(group, b):
        return next(r for r in results if r["group"] == group and r["b"] == b
                    and r["a"] == "mcts-score" and r["sims"] == 100)

    opponents = [("random", "vs. random play"), ("heuristic", "vs. rule-based player")]
    series = [("baseline", "Corrected selection (this repository)", BLUE),
              ("sign_ablation", "Selection rule of the original code", ORANGE)]

    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    bar_h, gap = 0.22, 0.04
    yticks = []
    for i, (opp, opp_label) in enumerate(opponents):
        base = -i
        yticks.append((base, opp_label))
        for j, (group, _, color) in enumerate(series):
            r = find(group, opp)
            y = base + (0.5 - j) * (bar_h + gap)
            rounded_barh(ax, y, 100 * r["win_rate"], bar_h, color)
            ax.text(100 * r["win_rate"] + 1.2, y, f"{100 * r['win_rate']:.1f}%",
                    va="center", ha="left", fontsize=9, color=TEXT)

    ax.set_xlim(0, 100)
    ax.set_ylim(-1.5, 0.5)
    ax.set_yticks([y for y, _ in yticks])
    ax.set_yticklabels([label for _, label in yticks], fontsize=9.5, color=TEXT)
    ax.set_xlabel("games won (%)", fontsize=9)
    ax.set_title("Same search, same evaluator, two selection rules", loc="left",
                 fontsize=10.5, fontweight="bold", color=TEXT, pad=26)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    handles = [Rectangle((0, 0), 1, 1, facecolor=color, linewidth=0) for _, _, color in series]
    ax.legend(handles, [label for _, label, _ in series], loc="lower left", bbox_to_anchor=(-0.01, 1.0),
              ncol=2, frameon=False, fontsize=9, handlelength=1.0, handleheight=1.0, columnspacing=1.6,
              borderaxespad=0.2)

    games = find("baseline", "random")["games"]
    fig.text(0.125, -0.08,
             f"100 simulations per move, hand-written evaluator, {games} games per bar on paired deals.",
             fontsize=8.5, color=TEXT_2)
    save(fig, "sign_ablation.svg")


def plot_training(metrics_path):
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["loss"]]
    eval_rows = [r for r in rows if r["eval_win_rate"]]

    it = [int(r["iteration"]) for r in train_rows]
    eval_it = [int(r["iteration"]) for r in eval_rows]
    wins = [int(r["eval_wins"]) for r in eval_rows]
    n = [int(r["eval_wins"]) + int(r["eval_losses"]) + int(r["eval_draws"]) for r in eval_rows]
    win_rate = [100 * w / k for w, k in zip(wins, n)]
    ci = [wilson(w, k) for w, k in zip(wins, n)]
    margin = [float(r["eval_margin"]) for r in eval_rows]

    fig, grid = plt.subplots(2, 2, figsize=(9.2, 6.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.62)
    axes = list(grid.flat)

    style_axis(axes[0], "Policy loss", "cross-entropy")
    line_with_ci(axes[0], it, [float(r["loss_policy"]) for r in train_rows])
    style_axis(axes[1], "Value loss", "mean squared error")
    line_with_ci(axes[1], it, [float(r["loss_value"]) for r in train_rows])

    style_axis(axes[2], "Win rate vs. rule-based player", "games won (%)")
    reference_line(axes[2], 50, "even: 50%", x=0.78, ha="center", below=True)
    line_with_ci(axes[2], eval_it, win_rate, [100 * lo for lo, _ in ci], [100 * hi for _, hi in ci])
    axes[2].set_ylim(20, 90)
    end_label(axes[2], eval_it[0], 100 * ci[0][0], f"{win_rate[0]:.1f}%", dy=-2, dx=8)
    end_label(axes[2], eval_it[-1], 100 * ci[-1][1], f"{win_rate[-1]:.1f}%")

    style_axis(axes[3], "Mean payout margin vs. rule-based player", "points per game")
    reference_line(axes[3], 0, "even: 0", x=0.02, ha="left")
    line_with_ci(axes[3], eval_it, margin)
    end_label(axes[3], eval_it[0], margin[0], f"{margin[0]:+.1f}", dy=-2, dx=10)
    end_label(axes[3], eval_it[-1], margin[-1], f"{margin[-1]:+.1f}", dy=-10)
    pad = 0.15 * (max(margin) - min(margin) + 1)
    axes[3].set_ylim(min(min(margin), 0) - pad, max(max(margin), 0) + 2.5 * pad)

    for ax in axes:
        ax.set_xlabel("training iteration", fontsize=9)
        ax.set_xlim(-0.8, max(it) + 0.8)
        ax.set_xticks(range(0, max(it) + 1, 4))

    fig.text(0.125, 0.0,
             f"Small CPU run. Evaluation: {n[0]} games per point on the same paired deals, greedy network-guided MCTS;\n"
             "iteration 0 is the untrained network. Bars are 95% Wilson intervals.",
             fontsize=8.5, color=TEXT_2, va="top", linespacing=1.5)
    save(fig, "training_curve.svg")


def main():
    with open(os.path.join(ROOT, "results", "baselines.json")) as f:
        results = json.load(f)
    plot_search_scaling(results)
    plot_sign_ablation(results)
    metrics = os.path.join(ROOT, "results", "laptop_run_metrics.csv")
    if os.path.exists(metrics):
        plot_training(metrics)
    else:
        print("skipped training curve:", os.path.relpath(metrics, ROOT), "not found")


if __name__ == "__main__":
    main()
