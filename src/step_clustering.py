"""
step_clustering.py — K-means temporal step-label clustering.

Ported 1:1 from the from-scratch `kmeans()` / `median_smooth()` functions in
prepare_dataset_v2.py (no sklearn dependency, matching the production
pipeline exactly).

Paper reference: Section 4.3 "K-Means Temporal Step Clustering".

Pipeline for a single participant-pose recording:
  1. Downsample: keep every Nth frame (DOWNSAMPLE_EVERY).
  2. Extract 99-dim normalized landmark features per retained frame.
  3. Cluster: k-means (k = num_steps for that pose), k-means++ init.
  4. Chronological ordering: sort clusters by mean temporal index so
     cluster 0 = earliest ... cluster k-1 = latest.
  5. Median smoothing: 5-frame window median filter to suppress flicker.

This removes the need for manual frame-level step annotation entirely.
"""
from __future__ import annotations

import numpy as np

DOWNSAMPLE_EVERY = 2
SMOOTH_WINDOW = 5


def kmeans(X: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> np.ndarray:
    """From-scratch k-means with k-means++ initialization.

    Args:
        X: (n_samples, n_features) array.
        k: number of clusters.

    Returns:
        (n_samples,) int array of cluster assignments in [0, k).
    """
    n = X.shape[0]
    if n <= k:
        return np.arange(n) % k

    rng = np.random.RandomState(seed)
    centers = X[rng.choice(n, 1)]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1), axis=1)
        total = d2.sum()
        probs = d2 / total if total > 1e-12 else np.full(n, 1.0 / n)
        idx = rng.choice(n, 1, p=probs)
        centers = np.vstack([centers, X[idx]])

    labels = np.zeros(n, dtype=int)
    for i in range(iters):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels) and i > 0:
            labels = new_labels
            break
        labels = new_labels
        centers = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
            for j in range(k)
        ])
    return labels


def median_smooth(arr: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Temporal median filter over a sequence of integer step labels."""
    n = len(arr)
    out = np.array(arr, dtype=int)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        vals, counts = np.unique(out[lo:hi], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def kmeans_step_labels(
    normalized_features: np.ndarray, num_steps: int, smooth_window: int = SMOOTH_WINDOW
) -> np.ndarray:
    """Assign chronologically-ordered, smoothed step labels to a recording.

    Args:
        normalized_features: (n_frames, feature_dim) array — typically the
            99-dim normalized landmark vectors for each (downsampled) frame
            of a single participant-pose recording, in temporal order.
        num_steps: number of sub-phase steps for this pose (e.g. 6 for
            Tadasana, 7 for Trikonasana — see POSE_MAP in
            prepare_dataset_v2.py for the reference values).
        smooth_window: median-filter window size.

    Returns:
        (n_frames,) int array of step indices in [0, num_steps), assigned
        via unsupervised clustering — no manual annotation required.
    """
    X = np.asarray(normalized_features, dtype=np.float64)
    n = X.shape[0]
    k = min(num_steps, n)

    cluster_ids = kmeans(X, k)

    centroids_time = {}
    for c in range(k):
        idxs = np.where(cluster_ids == c)[0]
        centroids_time[c] = idxs.mean() if len(idxs) else 1e18
    order = sorted(range(k), key=lambda c: centroids_time[c])
    cluster_to_step = {c: step for step, c in enumerate(order)}
    step_seq = np.array([cluster_to_step[c] for c in cluster_ids], dtype=int)

    step_seq = median_smooth(step_seq, window=smooth_window)
    return np.clip(step_seq, 0, num_steps - 1)


def downsample_frames(frames: list, every: int = DOWNSAMPLE_EVERY) -> list:
    """Keep every Nth frame from a list of raw frame records."""
    return [f for i, f in enumerate(frames) if i % every == 0]
