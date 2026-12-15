# analysis

The Python side. Peparing the data, tuning, running comparisons and drawing the charts. Uses `numpy`, `scikit-learn` and `matplotlib`.


## `data.py`

`load_sift("base")` and `load_sift("query")` read the training set (1,000,000 vectors) and test set (10,000 vectors) straight from `data/sift/sift_base.fvecs` and `data/sift/sift_query.fvecs`, as one row of 128 numbers per vector.

## `softemeans.py`

Makes the C++ model usable like any scikit-learn model:

```python
model = SoftEMeans(k=256, T=10, tau_scale=0.03, seed=1).fit(X)
model.predict(X_test)
model.score(X_test)     
```

`fit` checks the settings, hands the data to the C++ library and copies the results back as numpy arrays: `centroids_`, `initial_centroids_`, `training_mse_`, `final_training_mse_`, `B_`, `alpha0_` and `tau_`. Because it follows scikit-learn's rules, it works with tools like `GridSearchCV`.

## `tune.py`

Chooses the temperature scale $c_\tau$ without touching the test set. It splits the training set 90/10 and uses `GridSearchCV` to fit each candidate on the 90% and score it on the 10%. Hard e-means is fitted on the same split for reference. It prints each value's validation MSE and the one chosen. It was run once; the choice (0.03) is written into `experiment.py`.

## `experiment.py`

For each seed (1, 2, 3) and epoch budget (1, 2, 3, 5, 10), it fits hard e-means, soft e-means and scikit-learn's `KMeans` on the full training set. All three start from the same initial centroids. Each is scored on the test set by the same function, and the results go into `results/scores.csv`.

## `plots.py`

Reads `results/scores.csv` and draws `results/figure1_mse_vs_epochs.png` (test MSE against epoch budget), `results/figure2_mse_at_T10.png` (test MSE at 10 epochs) and `results/figure3_soft_minus_hard.png` (soft minus hard test MSE on the same seed).
