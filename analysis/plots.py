from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def test_mse(x, centroids):
    # do this in chunks because at once would use too much memory
    total = 0.0
    for start in range(0, len(x), 1000):
        chunk = x[start:start + 1000]
        distances = ((chunk[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        total += distances.min(axis=1).sum()
    return total / len(x)


test = np.loadtxt(ROOT / "data" / "sift_test.csv", delimiter=",")

rows = []
for path in sorted((RESULTS / "centroids").glob("*_T*_seed*.csv")):
    method, t_part, seed_part = path.stem.split("_")
    T = int(t_part[1:])
    seed = int(seed_part[4:])
    centroids = np.loadtxt(path, delimiter=",")
    rows.append((method, T, seed, test_mse(test, centroids)))

rows.sort()
with open(RESULTS / "scores.csv", "w") as f:
    f.write("method,T,seed,test_mse\n")
    for method, T, seed, mse in rows:
        f.write(f"{method},{T},{seed},{mse:.6f}\n")
print(f"scored {len(rows)} files into results/scores.csv")

METHODS = [("hard", "hard e-means", "#257de0"), ("soft", "soft e-means", "#f47230"), ("kmeans", "k-means (Lloyd)", "#00b894")]
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

scores = {}
for method, T, seed, mse in rows:
    scores.setdefault(method, {}).setdefault(T, []).append(mse)


def read_header(path):
    header = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, value = line[1:].strip().split("=")
            header[key] = value
    return header


def caption():
    soft_files = sorted((RESULTS / "centroids").glob("soft_*.csv"))
    any_file = sorted((RESULTS / "centroids").glob("*_T*_seed*.csv"))[0]
    header = read_header(any_file)
    seeds = sorted({seed for _, _, seed, _ in rows})
    tau_scale = read_header(soft_files[0])["tau_scale"] if soft_files else "n/a"
    return (f"SIFT1M, k = {header['k']}, n = {int(header['n']):,}, c_tau = {tau_scale}, {len(seeds)} seeds.\n"
            f"e-means B and alpha0 from the paper's scaling laws. MacBook Air, 8 GB.")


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
    if method not in scores:
        continue
    Ts = sorted(scores[method])
    for seed_index in range(max(len(scores[method][T]) for T in Ts)):
        seed_Ts = [T for T in Ts if seed_index < len(scores[method][T])]
        ax.plot(seed_Ts, [scores[method][T][seed_index] for T in seed_Ts], color=colour, alpha=0.25, linewidth=1)
    medians = [np.median(scores[method][T]) for T in Ts]
    ax.plot(Ts, medians, color=colour, linewidth=2, marker="o", markersize=6, label=label)
    ax.annotate(label, (Ts[-1], medians[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)
ax.set_xticks([1, 2, 3, 5, 10])
ax.set_xlabel("epoch budget T", color=SECONDARY)
ax.set_ylabel("test MSE", color=SECONDARY)
ax.legend(frameon=False, labelcolor=SECONDARY, fontsize=9)
style(ax, "Test MSE against epoch budget (lower is better)")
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
style(ax, "Test MSE at T = 10 (lower is better)")
fig.text(0.01, 0.01, caption(), color=SECONDARY, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(RESULTS / "figure2_mse_at_T10.png", dpi=200)
plt.close(fig)
print("drew results/figure1_mse_vs_epochs.png and results/figure2_mse_at_T10.png")
