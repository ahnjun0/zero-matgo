"""Draw the README figures from the stored results.

    pip install matplotlib
    python experiments/plot.py

Reads results/baselines.json and results/seeds/*_metrics.csv,
writes SVG files to docs/figures/.
"""
import csv
import json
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


def read_metrics(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["loss"]], [r for r in rows if r["eval_win_rate"]]


def band_with_mean(ax, xs, runs, color, markers=False):
    """Mean of the runs as a line, their minimum-to-maximum range as a band."""
    mean = [sum(col) / len(col) for col in zip(*runs)]
    ax.fill_between(xs, [min(col) for col in zip(*runs)], [max(col) for col in zip(*runs)],
                    color=color, alpha=0.18, linewidth=0, zorder=2)
    ax.plot(xs, mean, color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    if markers:
        ax.plot(xs, mean, linestyle="none", marker="o", markersize=8, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
    return mean


def plot_training(seed_dir):
    """Three seeds each for the default network and for the one without temporal input."""
    conditions = [("hist", "With observation history (default)", BLUE),
                  ("nohist", "Current observation only (--max-seq-len 1)", ORANGE)]
    seeds = (0, 1, 2)

    fig, grid = plt.subplots(2, 2, figsize=(9.2, 6.9))
    fig.subplots_adjust(wspace=0.28, hspace=0.62, top=0.88)
    axes = list(grid.flat)
    style_axis(axes[0], "Policy loss", "cross-entropy")
    style_axis(axes[1], "Value loss", "mean squared error")
    style_axis(axes[2], "Win rate vs. rule-based player", "games won (%)")
    style_axis(axes[3], "Mean payout margin vs. rule-based player", "points per game")
    reference_line(axes[2], 50, "even: 50%", x=0.78, ha="center", below=True)
    reference_line(axes[3], 0, "even: 0", x=0.02, ha="left")

    games = max_it = 0
    last = {2: [], 3: []}          # panel -> (value, text) of each series at the last evaluation
    for key, _, color in conditions:
        runs = [read_metrics(os.path.join(seed_dir, f"{key}_s{s}_metrics.csv")) for s in seeds]
        it = [int(r["iteration"]) for r in runs[0][0]]
        eval_it = [int(r["iteration"]) for r in runs[0][1]]
        max_it = max(it)
        first = runs[0][1][0]
        games = int(first["eval_wins"]) + int(first["eval_losses"]) + int(first["eval_draws"])

        band_with_mean(axes[0], it, [[float(r["loss_policy"]) for r in tr] for tr, _ in runs], color)
        band_with_mean(axes[1], it, [[float(r["loss_value"]) for r in tr] for tr, _ in runs], color)
        win = band_with_mean(axes[2], eval_it, [[100 * float(r["eval_win_rate"]) for r in ev] for _, ev in runs],
                             color, markers=True)
        margin = band_with_mean(axes[3], eval_it, [[float(r["eval_margin"]) for r in ev] for _, ev in runs],
                                color, markers=True)
        last[2].append((win[-1], f"{win[-1]:.1f}%"))
        last[3].append((margin[-1], f"{margin[-1]:+.1f}"))

    # End values to the right of the last point: the higher one above it, the lower one below.
    # In the margin panel the lower one is pushed clear of the zero line.
    for panel, values in last.items():
        for rank, (value, text) in enumerate(sorted(values, reverse=True)):
            below = -2 if panel == 2 else -10
            end_label(axes[panel], max_it, value, text, dy=2 if rank == 0 else below, dx=9)

    axes[2].set_ylim(30, 85)
    axes[3].set_ylim(-18, 10)
    for ax in axes:
        ax.set_xlabel("training iteration", fontsize=9)
        ax.set_xlim(-0.8, max_it + (4.2 if ax in axes[2:] else 0.8))
        ax.set_xticks(range(0, max_it + 1, 4))

    handles = [Rectangle((0, 0), 1, 1, facecolor=color, linewidth=0) for _, _, color in conditions]
    fig.legend(handles, [label for _, label, _ in conditions], loc="upper left", bbox_to_anchor=(0.115, 0.975),
               ncol=2, frameon=False, fontsize=9, handlelength=1.0, handleheight=1.0, columnspacing=1.6)

    fig.text(0.125, 0.0,
             f"Small CPU runs, three seeds per setting. Lines are the mean of the three seeds, bands their range.\n"
             f"Evaluation: {games} games per seed and point on the same paired deals, greedy network-guided MCTS;\n"
             "iteration 0 is the untrained network.",
             fontsize=8.5, color=TEXT_2, va="top", linespacing=1.5)
    save(fig, "training_curve.svg")


def main():
    with open(os.path.join(ROOT, "results", "baselines.json")) as f:
        results = json.load(f)
    plot_search_scaling(results)
    plot_sign_ablation(results)
    seed_dir = os.path.join(ROOT, "results", "seeds")
    if os.path.exists(os.path.join(seed_dir, "hist_s0_metrics.csv")):
        plot_training(seed_dir)
    else:
        print("skipped training curve:", os.path.relpath(seed_dir, ROOT), "has no metrics")


if __name__ == "__main__":
    main()
