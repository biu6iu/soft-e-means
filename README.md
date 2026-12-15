# Soft E-means
This project builds a soft-assignment version of e-means (Bessa et al., 2026), a mini-batch k-means algorithm from Meta FAIR. 

## Background
K-means groups data into its natural grouping. The standard method is Lloyd's algorithm:

1. Initialise *k* centroids, e.g. by picking *k* data points at random.
2. Assign each data point to its nearest centroid (Euclidean distance).
3. Recompute each centroid as the mean of the points assigned to it.
4. Repeat steps 2–3 until the assignments stop changing.

Formally, we minimise:
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} \min_j \lVert x_i - c_j \rVert^2 .$$

Each cluster is the region closer to its centroid than to any other, so the boundaries lie halfway between centroids. Lloyd's algorithm always converges, but only to a local optimum, i.e., different starting centroids can give different clusters.

Lloyd's algorithm has two main weaknesses. Firstly, every update needs a full pass over the data (typically repeated 20–50 times), and because the loss only ever decreases it tends to get stuck in poor local optima. Secondly, mini-batch k-means makes each update cheap by using a small random batch, but it usually reaches a higher MSE, result in dead centroids (no points assigned, so they never move again), and there is no principled way to choose the batch size or step size. 

This motivates the e-means algorithm that Bessa et al. proposed. E-means is a mini-batch version that updates the centroids using an exponential moving average (EMA), which gradually forgets older batches, so points assigned while the centroids were still poorly placed stop pulling on them. The step size starts large so centroids can move far and escape bad starts, then shrinks smoothly along a cosine curve so they settle. Batch size and starting step size also don't need to be tuned. They are set by scaling laws fitted to the dataset size, number of clusters and number of passes over the data.

## What this project does
In this project, we will implement a soft assignment version of Meta's e-means. Firstly, the hard assignment version works as so:  
Each centroid $j$ keeps a running count $N_j$ and a running sum $S_j$, and its position is their ratio, $c_j = S_j / N_j$. For each random batch of $B$ points:

1. Assign each point to its nearest centroid. Let $n_j$ be the number of batch points assigned to centroid $j$, and $s_j$ their sum.
2. Blend the batch into the running totals with an EMA of step size $\alpha_t$, then move the centroid:
$$N_j \leftarrow (1-\alpha_t)\,N_j + \alpha_t\, n_j, \qquad S_j \leftarrow (1-\alpha_t)\,S_j + \alpha_t\, s_j, \qquad c_j = \frac{S_j}{N_j}.$$
3. Lower the step size along a cosine curve, from $\alpha_0$ at the first of the $M$ updates down to $0.1\,\alpha_0$ at the last:
$$\alpha_t = \alpha_0 \Big( 0.1 + 0.9 \cdot \tfrac{1}{2} \big( 1 + \cos(\pi t / M) \big) \Big).$$

The batch size $B$ and peak step $\alpha_0$ come from the paper's scaling laws. The final centroids are the plain average of the points assigned to each centroid during the last epoch.

To extend this to soft assignment, we let each point be shared between centroids instead of belonging to just one. Point $x_i$ gives centroid $j$ a weight (its *responsibility*) that is larger the closer the centroid is, with $d_{ij} = \lVert x_i - c_j \rVert^2$:
$$r_{ij} = \frac{\exp(-d_{ij}/\tau)}{\sum_{l=1}^{k} \exp(-d_{il}/\tau)}, \qquad n_j = \sum_{i \in \text{batch}} r_{ij}, \qquad s_j = \sum_{i \in \text{batch}} r_{ij}\, x_i .$$
Each point's weights add up to 1, and the temperature $\tau$ controls how much sharing happens. We set $\tau = c_\tau\, m_0$, where $m_0$ is the median squared distance from a training point to its nearest initial centroid, so the scale $c_\tau$ does not depend on the units of the data. As $\tau \to 0$ all of a point's weight goes to its nearest centroid, so $c_\tau = 0$ is exactly the hard version above. A larger $\tau$ spreads each point across more centroids. 

Both versions also use the paper's dead-cluster revival. Every five batches, a cluster whose count $N_j$ has fallen below a tenth of the average is revived. It takes half the count of a live donor, drawn in proportion to its count, and starts at the donor's centroid, nudged slightly apart from it. At $k = 256$ revival changed only one of the 30 e-means runs below (hard, 1 epoch, seed 3: test MSE 57,523 without it, 57,504 with it).

## Data
SIFT1M (Jégou, Douze and Schmid) from the [TEXMEX corpus](http://corpus-texmex.irisa.fr/). Unpack it into `data/sift/`.

## How to run
Set up Python once with `python3 -m venv .venv` and `.venv/bin/pip install -r requirements.txt`. Then:

- `make lib` builds `build/libsoftemeans.dylib`, the library Python uses to call the C++ code.
- `make results` builds the library, runs the comparison and draws the charts into `results/`. It takes about 3.5 hours.

Tuning $c_\tau$ is a separate step, not part of `make results`: run `make tune` (it rebuilds the library first if the C++ code changed), then set `SOFT_TAU_SCALE` in `analysis/experiment.py` to the value it prints. The value used here, 0.03, is already set.

See [`src/README.md`](src/README.md) and [`analysis/README.md`](analysis/README.md) for what each file does.

## Results
We will compare this with Sklearn's k-means (industry standard) and the hard assignment version ($c_\tau = 0$). All three run on SIFT1M (1,000,000 training vectors and 10,000 held-out test vectors, each with 128 dimensions) with $k = 256$ centroids, for epoch budgets of 1, 2, 3, 5 and 10, over three seeds. For each seed, all three start from the same initial centroids. They are scored by MSE on the test set, to answer two questions:

1. Does soft assignment help e-means?
2. Does soft e-means match Sklearn's k-means in fewer epochs?

The temperature scale was tuned first using `GridSearchCV` over $c_\tau \in \{0.003, 0.01, 0.03, 0.1\}$ on a 90/10 validation split at 10 epochs. It chose $c_\tau = 0.03$.

![Test MSE against epoch budget](results/figure1_mse_vs_epochs.png)

![Test MSE at 10 epochs](results/figure2_mse_at_T10.png)

The bars start at 0, so the gaps between the methods (at most 0.6%) are too small to see here. Figure 3 shows the soft-against-hard gap directly, seed by seed (faint lines) and as the median (bold).

![Soft minus hard test MSE](results/figure3_soft_minus_hard.png)

Median test MSE over the three seeds:

| Epochs | Hard e-means | Soft e-means | k-means (Lloyd) |
| --- | --- | --- | --- |
| 1 | 57,464 | 57,494 | 60,889 |
| 2 | 57,304 | 57,324 | 59,154 |
| 3 | 57,267 | 57,308 | 58,512 |
| 5 | 57,341 | 57,270 | 58,001 |
| 10 | 57,290 | 57,239 | 57,595 |

1. **Soft assignment makes little difference.** Soft and hard e-means are within 0.2% of each other at every budget. Soft is slightly worse at 1 to 3 epochs and slightly better at 5 and 10 (on all three seeds, by about 0.1%), which is too small to matter in practice. A larger temperature hurts: at $c_\tau = 0.1$ soft e-means was about 8% worse.
2. **Both e-means versions beat k-means at every budget.** After a single epoch, e-means is already better than k-means after ten. The gap is about 6% at 1 epoch and 0.5% at 10 epochs.

Hard e-means is slightly worse at 5 epochs than at 3. The scaling laws double the batch size between these budgets, so 5 epochs makes fewer updates (75) than 3 epochs (90).

## Sources
[k-means](https://en.wikipedia.org/wiki/K-means_clustering)  
[Lloyd's algorithm](https://en.wikipedia.org/wiki/Lloyd%27s_algorithm)  
[e-means website](https://e-means.github.io/)  
[e-means paper](https://arxiv.org/html/2611.09501v1#S2)  

