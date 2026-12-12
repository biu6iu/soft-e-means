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
end_labels = []
for method, label, colour in METHODS:
    if method not in scores:
        continue
    Ts = sorted(scores[method])
    for seed_index in range(max(len(scores[method][T]) for T in Ts)):
        seed_Ts = [T for T in Ts if seed_index < len(scores[method][T])]
        ax.plot(seed_Ts, [scores[method][T][seed_index] for T in seed_Ts], color=colour, alpha=0.25, linewidth=1)
    medians = [np.median(scores[method][T]) for T in Ts]
    ax.plot(Ts, medians, color=colour, linewidth=2, marker="o", markersize=6, label=label)
    end_labels.append((medians[-1], Ts[-1], label))
end_labels.sort(reverse=True)
ax.autoscale_view()
previous = None
for y, x, label in end_labels:
    y_points = ax.transData.transform((x, y))[1] * 72 / fig.dpi
    placed = y_points if previous is None else min(y_points, previous - 12)
    ax.annotate(label, (x, y), xytext=(8, placed - y_points), textcoords="offset points", va="center",
                color=INK, fontsize=9)
    previous = placed
ax.set_xticks([1, 2, 3, 5, 10])
ax.set_xlabel("epoch budget T", color=SECONDARY)
ax.set_ylabel("test MSE", color=SECONDARY)
ax.legend(frameon=False, labelcolor=SECONDARY, fontsize=9)
style(ax, "Test MSE against epoch budget")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.07, 0.88, 1))
fig.savefig(RESULTS / "figure1_mse_vs_epochs.png", dpi=200)
plt.close(fig)

# figure 2: test MSE at T = 10
present = [(method, label, colour) for method, label, colour in METHODS if 10 in scores.get(method, {})]
fig, ax = plt.subplots(figsize=(6, 4.2))
for i, (method, label, colour) in enumerate(present):
    values = scores[method][10]
    median = np.median(values)
    ax.bar(i, median, width=0.6, color=colour)
    ax.scatter([i] * len(values), values, color=INK, s=14, zorder=3, edgecolors="white", linewidths=1)
    ax.annotate(f"{median:,.0f}", (i, max(values)), xytext=(0, 8), textcoords="offset points",
                ha="center", color=INK, fontsize=9)
ax.set_xticks(range(len(present)))
ax.set_xticklabels([label for _, label, _ in present], color=INK)
ax.set_ylabel("test MSE", color=SECONDARY)
style(ax, "Test MSE at T = 10")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(RESULTS / "figure2_mse_at_T10.png", dpi=200)
plt.close(fig)
print("drew results/figure1_mse_vs_epochs.png and results/figure2_mse_at_T10.png")
