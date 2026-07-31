"""
imu_bridge.py — Zero-padded IMU channels + IMU-to-joint-angle prototype.

Two independent pieces, matching the paper's Section 4.4 and Section 5:

1. zero_imu_features() — the "synthetic modality dropout" strategy actually
   running in production today (see IMU_ENABLED = false in
   yoga-pose-correction-ai's train_model.js / server.js). All 6 IMU channels
   are zero-filled for every training sample and every live inference call,
   so the model architecture is IMU-ready without requiring paired
   video+sensor data.

2. quaternion_to_joint_angles() — a NEW implementation of the offline
   IMU-to-joint-angle prototype described in Section 5.1 of the paper. This
   was documented but not yet present as runnable code in
   yoga-pose-correction-ai (no quaternion-handling code exists there today —
   only the raw accel/gyro extraction in yoga-imu-sensor-ml). This module
   fills that gap: quaternion -> rotation matrix -> joint angle via the
   trace formula, so it can be dropped in once real sensor streams are
   available (see Section 7, incorporation plan, steps 1-3).
"""
from __future__ import annotations

import numpy as np

IMU_FEATURE_SIZE = 6  # bilateral elbow, knee, hip flexion


def zero_imu_features() -> list[float]:
    """The six zero-filled IMU channels used during all current training.

    Equivalent to a 100% IMU dropout rate (Section 2.5 / 4.4). Swap in real
    values here once paired video+IMU data is incorporated (Section 7).
    """
    return [0.0] * IMU_FEATURE_SIZE


def quaternion_to_rotation_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    """Convert a unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = q
    norm = (w * w + x * x + y * y + z * z) ** 0.5
    if norm < 1e-9:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def relative_joint_angle(r1: np.ndarray, r2: np.ndarray) -> float:
    """Angle (radians) between two segment orientations from the paper's
    Section 5.1 step 3:

        theta = arccos(clamp((trace(R1^T R2) - 1) / 2, -1, 1))
    """
    rel = r1.T @ r2
    cos_theta = (np.trace(rel) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.arccos(cos_theta))


# Bilateral limb-segment pairs whose relative rotation gives a joint angle,
# matching "six joint angles ... bilateral elbow, knee, and hip flexion"
# (Section 5.1 step 4).
JOINT_ANGLE_NAMES = [
    "left_elbow_flexion", "right_elbow_flexion",
    "left_knee_flexion", "right_knee_flexion",
    "left_hip_flexion", "right_hip_flexion",
]


def quaternion_to_joint_angles(segment_quaternions: dict[str, tuple[float, float, float, float]]) -> list[float]:
    """Convert IMU segment quaternions into the 6-dim joint-angle feature
    vector matching the video-derived joint-angle feature space.

    Args:
        segment_quaternions: dict mapping segment name -> (w, x, y, z)
            quaternion. Expected keys: "left_upper_arm", "left_forearm",
            "right_upper_arm", "right_forearm", "left_thigh", "left_shin",
            "right_thigh", "right_shin", "torso" (for hip flexion, the
            angle between thigh and torso).

    Returns:
        Length-6 list of joint angles (radians), in JOINT_ANGLE_NAMES order.
        Missing segment pairs fall back to 0.0 (matches the zero-padding
        convention used elsewhere for unavailable IMU data).
    """
    def R(name):
        q = segment_quaternions.get(name)
        return quaternion_to_rotation_matrix(q) if q is not None else None

    pairs = [
        ("left_upper_arm", "left_forearm"),
        ("right_upper_arm", "right_forearm"),
        ("left_thigh", "left_shin"),
        ("right_thigh", "right_shin"),
        ("torso", "left_thigh"),
        ("torso", "right_thigh"),
    ]

    angles = []
    for seg_a, seg_b in pairs:
        r_a, r_b = R(seg_a), R(seg_b)
        if r_a is None or r_b is None:
            angles.append(0.0)
        else:
            angles.append(relative_joint_angle(r_a, r_b))
    return angles
