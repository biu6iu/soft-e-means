from pathlib import Path

import matplotlib

matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np

from experiment import K, SOFT_TAU_SCALE

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


rows = []
with open(RESULTS / "scores.csv") as f:
    next(f)
    for line in f:
        method, T, seed, mse = line.strip().split(",")
        rows.append((method, int(T), int(seed), float(mse)))
# sorted by method, T then seed
rows.sort()

METHODS = [("hard", "hard e-means", "#257de0"), ("soft", "soft e-means", "#f47230"), ("kmeans", "k-means (Lloyd)", "#00b894")]
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

scores = {}
for method, T, seed, mse in rows:
    scores.setdefault(method, {}).setdefault(T, []).append(mse)


def caption():
    seeds = sorted({seed for _, _, seed, _ in rows})
    return (f"SIFT1M, 1,000,000 training points, k = {K}, soft e-means c_tau = {SOFT_TAU_SCALE} "
            f"(tuned on a validation split), {len(seeds)} seeds.\n")


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))


# figure 1: test MSE against the epoch budget
fig, ax = plt.subplots(figsize=(7, 4.2))
for method, label, colour in METHODS:
    Ts = sorted(scores[method])
    # one row per T, one column per seed, so each column is one seed's line
    per_seed = np.array([scores[method][T] for T in Ts])
    ax.plot(Ts, per_seed, color=colour, alpha=0.25, linewidth=1)
    ax.plot(Ts, np.median(per_seed, axis=1), color=colour, linewidth=2, marker="o", markersize=6, label=label)
ax.set_xticks([1, 2, 3, 5, 10])
ax.set_xlabel("epoch budget T", color=SECONDARY)
ax.set_ylabel("test MSE", color=SECONDARY)
ax.legend(frameon=False, labelcolor=SECONDARY, fontsize=9)
style(ax, "Test MSE against epoch budget")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(RESULTS / "figure1_mse_vs_epochs.png", dpi=200)
plt.close(fig)

# figure 2: test MSE at T = 10
fig, ax = plt.subplots(figsize=(6, 4.2))
for i, (method, label, colour) in enumerate(METHODS):
    values = scores[method][10]
    median = np.median(values)
    ax.bar(i, median, width=0.6, color=colour)
    ax.scatter([i] * len(values), values, color=INK, s=14, zorder=3, edgecolors="white", linewidths=1)
    ax.annotate(f"{median:,.0f}", (i, max(values)), xytext=(0, 8), textcoords="offset points",
                ha="center", color=INK, fontsize=9)
ax.set_xticks(range(len(METHODS)))
ax.set_xticklabels([label for _, label, _ in METHODS], color=INK)
ax.set_ylabel("test MSE", color=SECONDARY)
style(ax, "Test MSE at T = 10")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(RESULTS / "figure2_mse_at_T10.png", dpi=200)
plt.close(fig)

# figure 3: soft minus hard on the same seed
fig, ax = plt.subplots(figsize=(7, 4.2))
Ts = sorted(scores["soft"])
gap = np.array([scores["soft"][T] for T in Ts]) - np.array([scores["hard"][T] for T in Ts])
ax.axhline(0, color=AXIS, linewidth=1)
seed_lines = ax.plot(Ts, gap, color=METHODS[1][2], alpha=0.25, linewidth=1)
seed_lines[0].set_label("each seed")
ax.plot(Ts, np.median(gap, axis=1), color=METHODS[1][2], linewidth=2, marker="o", markersize=6,
        label="median over seeds")
ax.set_xticks(Ts)
ax.set_xlabel("epoch", color=SECONDARY)
ax.set_ylabel("soft test MSE - hard test MSE", color=SECONDARY)
ax.legend(frameon=False, labelcolor=SECONDARY, fontsize=9)
style(ax, "Difference in test MSE: soft e-means minus hard e-means")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(RESULTS / "figure3_soft_minus_hard.png", dpi=200)
plt.close(fig)
print("drew results/figure1_mse_vs_epochs.png, results/figure2_mse_at_T10.png and results/figure3_soft_minus_hard.png")
