from __future__ import annotations

import numpy as np


def two_means_variable_selection(beta_draws_by_parameter: np.ndarray, max_iter: int = 50) -> np.ndarray:
    p, nsave = beta_draws_by_parameter.shape
    h = np.zeros(nsave, dtype=int)

    for draw_index in range(nsave):
        labels = _kmeans_1d_abs(beta_draws_by_parameter[:, draw_index], max_iter=max_iter)
        cluster_sizes = np.bincount(labels, minlength=2)
        h[draw_index] = int(cluster_sizes.min())

    signal_count = int(np.bincount(h).argmax())
    beta_median = np.median(beta_draws_by_parameter, axis=1)
    top_indices = np.argsort(np.abs(beta_median))[::-1][:signal_count]

    selected = np.zeros(p)
    selected[top_indices] = beta_median[top_indices]
    return selected


def _kmeans_1d_abs(values: np.ndarray, max_iter: int) -> np.ndarray:
    x = np.abs(values)
    low = float(x.min())
    high = float(x.max())
    centroids = np.array([low, high], dtype=float)

    for _ in range(max_iter):
        distances = np.abs(x[:, None] - centroids[None, :])
        labels = distances.argmin(axis=1)

        new_centroids = centroids.copy()
        for idx in range(2):
            members = x[labels == idx]
            if members.size > 0:
                new_centroids[idx] = members.mean()

        if np.allclose(new_centroids, centroids):
            return labels
        centroids = new_centroids

    return labels
