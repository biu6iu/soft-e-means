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
In this project, we will implement a soft assignment version of Meta's e-means. The hard assignment works as so. Each centroid $j$ keeps a running count $N_j$ and a running sum $S_j$, and its position is their ratio, $c_j = S_j / N_j$. For each random batch of $B$ points:

1. Assign each point to its nearest centroid. Let $n_j$ be the number of batch points assigned to centroid $j$, and $s_j$ their sum.
2. Blend the batch into the running totals with an EMA of step size $\alpha_t$, then move the centroid:
$$N_j \leftarrow (1-\alpha_t)\,N_j + \alpha_t\, n_j, \qquad S_j \leftarrow (1-\alpha_t)\,S_j + \alpha_t\, s_j, \qquad c_j = \frac{S_j}{N_j}.$$
3. Lower the step size along a cosine curve, from $\alpha_0$ at the first of the $M$ updates down to $0.1\,\alpha_0$ at the last:
$$\alpha_t = \alpha_0 \Big( 0.1 + 0.9 \cdot \tfrac{1}{2} \big( 1 + \cos(\pi t / M) \big) \Big).$$

The batch size $B$ and peak step $\alpha_0$ come from the paper's scaling laws. Every five batches, any dead centroid is revived by splitting a busy one, and the final centroids are the plain average of the points assigned to each centroid during the last epoch.

To extend this to soft assignment, we let each point be shared between centroids instead of belonging to just one. Point $x_i$ gives centroid $j$ a weight (its *responsibility*) that is larger the closer the centroid is, with $d_{ij} = \lVert x_i - c_j \rVert^2$:
$$r_{ij} = \frac{\exp(-d_{ij}/\tau)}{\sum_{l=1}^{k} \exp(-d_{il}/\tau)}, \qquad n_j = \sum_{i \in \text{batch}} r_{ij}, \qquad s_j = \sum_{i \in \text{batch}} r_{ij}\, x_i .$$
Each point's weights add up to 1, and everything else (the EMA, the schedule, revival) stays the same. The temperature $\tau$ controls how much sharing happens. We set $\tau = c_\tau\, m_0$, where $m_0$ is the median squared distance from a training point to its nearest initial centroid, so the scale $c_\tau$ does not depend on the units of the data. As $\tau \to 0$ all of a point's weight goes to its nearest centroid, so $c_\tau = 0$ is exactly the hard version above. A larger $\tau$ spreads each point across more centroids. Soft e-means is online EM for a Gaussian mixture with equal weights and a shared variance.

## Data
SIFT1M (Jégou, Douze and Schmid) from the [TEXMEX corpus](http://corpus-texmex.irisa.fr/). Unpack it into `data/sift/`.

## Results
We will compare this with Sklearn's k-means (industry standard) and the hard assignment version ($c_\tau = 0$). All three run on SIFT1M (1,000,000 training vectors and 10,000 held-out test vectors, each with 128 dimensions) with $k = 256$ centroids, for epoch budgets of 1, 2, 3, 5 and 10, over three seeds. For each seed, all three start from the same initial centroids. They are scored by MSE on the test set, to answer two questions:

1. Does soft assignment help e-means?
2. Does soft e-means match Sklearn's k-means in fewer epochs?

## Sources
[k-means](https://en.wikipedia.org/wiki/K-means_clustering)  
[Lloyd's algorithm](https://en.wikipedia.org/wiki/Lloyd%27s_algorithm)  
[e-means website](https://e-means.github.io/)  
[e-means paper](https://arxiv.org/html/2611.09501v1#S2)  

