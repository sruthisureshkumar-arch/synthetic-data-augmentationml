"""
mirror.py — Left-right mirror augmentation.

Ported 1:1 from `mirror_landmarks()` in prepare_dataset_v2.py.

Paper reference: Section 4.2 "Left-Right Mirror Augmentation".

    x'_i = -x_i                       for all i
    swap contralateral landmark pairs (left_shoulder <-> right_shoulder), ...

Doubles the effective dataset size at zero collection cost and prevents the
model from favouring whichever side participants happened to face the
camera with during recording.
"""
from __future__ import annotations

import numpy as np

from .normalize import NUM_LANDMARKS, LANDMARK_FEATURE_SIZE

# (left_index, right_index) pairs for the 33 MediaPipe Pose landmarks.
# Indices 0, 9, 10 (nose, mouth corners) have no contralateral pair and are
# left untouched aside from x-negation.
MIRROR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
    (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]


def mirror_landmarks(flat99: list[float] | np.ndarray) -> list[float]:
    """Mirror an already-normalized landmark vector left <-> right.

    Args:
        flat99: length-99 normalized landmark vector (output of
            `normalize_landmarks`).

    Returns:
        A new length-99 list with x negated and contralateral landmark
        pairs swapped.
    """
    pts = np.asarray(flat99, dtype=np.float64).reshape(NUM_LANDMARKS, 3).copy()
    if pts.size != LANDMARK_FEATURE_SIZE:
        raise ValueError(f"expected {LANDMARK_FEATURE_SIZE} floats, got {pts.size}")

    pts[:, 0] = -pts[:, 0]
    for a, b in MIRROR_PAIRS:
        pts[[a, b]] = pts[[b, a]]
    return pts.flatten().tolist()


def is_involution_consistent(flat99: list[float]) -> bool:
    """Sanity check: mirroring twice returns (numerically) the original."""
    twice = mirror_landmarks(mirror_landmarks(flat99))
    return np.allclose(twice, flat99, atol=1e-9)
