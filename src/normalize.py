"""
normalize.py — Hip-centered, torso-scale landmark normalization.

Ported 1:1 from `normalize_landmarks()` in yoga-pose-correction-ai's
prepare_dataset_v2.py (offline dataset prep) and normalizeLandmarks() in
server.js (live inference). Both call sites MUST stay numerically identical
or the model sees a training/inference distribution mismatch — this module
is the single source of truth if you port the app to reuse it.

Paper reference: Section 4.1 "Hip-Centered Torso-Scale Landmark
Normalization".

    H = (P23 + P24) / 2                  # hip midpoint
    S = (P11 + P12) / 2                  # shoulder midpoint
    sigma = ||S - H||                    # torso scale
    P'_i = (P_i - H) / sigma             # normalized landmark i
"""
from __future__ import annotations

import numpy as np

LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

NUM_LANDMARKS = 33
LANDMARK_FEATURE_SIZE = NUM_LANDMARKS * 3  # 99


def normalize_landmarks(flat99: list[float] | np.ndarray) -> list[float]:
    """Hip-center and torso-scale-normalize a flat 33x3 landmark vector.

    Args:
        flat99: length-99 sequence of (x, y, z) values for MediaPipe Pose's
            33 landmarks, flattened in landmark-index order.

    Returns:
        A new length-99 list: each landmark translated so the hip midpoint
        is the origin, then scaled by the shoulder-to-hip distance (torso
        length). This removes camera-distance, body-height, and camera-angle
        confounds.
    """
    pts = np.asarray(flat99, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    if pts.size != LANDMARK_FEATURE_SIZE:
        raise ValueError(f"expected {LANDMARK_FEATURE_SIZE} floats, got {pts.size}")

    hip_mid = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2.0
    shoulder_mid = (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER]) / 2.0
    scale = float(np.linalg.norm(shoulder_mid - hip_mid))
    if scale < 1e-6:
        # Degenerate pose (hips/shoulders coincide) — avoid divide-by-zero,
        # matches the guard in prepare_dataset_v2.py.
        scale = 1.0

    normed = (pts - hip_mid) / scale
    return normed.flatten().tolist()
