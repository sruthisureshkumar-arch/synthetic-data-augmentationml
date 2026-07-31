"""
joint_angles.py — 12 video-derived joint-angle / posture-orientation features.

Ported from pose_features.mjs (computeJointAngles) in yoga-pose-correction-ai.
That module is used identically at training-set preprocessing time
(preprocess_for_training.mjs) and live inference time (server.js) so the
model sees the same representation in both places — this Python port
preserves that same set of 12 features for use in this standalone library.

These are computed deterministically from the normalized 99-dim landmark
vector — no new sensor data required — and sit between the 99 landmark
features and the 6 IMU features in the unified 117-dim vector.
"""
from __future__ import annotations

import numpy as np

NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_FOOT_INDEX, R_FOOT_INDEX = 31, 32

JOINT_ANGLE_FEATURE_SIZE = 12
JOINT_ANGLE_NAMES = [
    "leftElbowAngle", "rightElbowAngle",
    "leftKneeAngle", "rightKneeAngle",
    "leftHipAngle", "rightHipAngle",
    "leftShoulderAngle", "rightShoulderAngle",
    "leftAnkleAngle", "rightAnkleAngle",
    "spineTiltAngle", "shoulderLineTiltAngle",
]


def _pt(flat99: np.ndarray, idx: int) -> np.ndarray:
    return flat99[idx * 3: idx * 3 + 3]


def _angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle (radians, 0..pi) at vertex b formed by points a-b-c."""
    ba, bc = a - b, c - b
    nba, nbc = np.linalg.norm(ba), np.linalg.norm(bc)
    if nba < 1e-9 or nbc < 1e-9:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / (nba * nbc), -1.0, 1.0)
    return float(np.arccos(cos))


def _angle_between(v: np.ndarray, ref: np.ndarray) -> float:
    """Angle (radians, 0..pi) between vector v and a reference direction."""
    nv, nr = np.linalg.norm(v), np.linalg.norm(ref)
    if nv < 1e-9 or nr < 1e-9:
        return 0.0
    cos = np.clip(np.dot(v, ref) / (nv * nr), -1.0, 1.0)
    return float(np.arccos(cos))


def compute_joint_angles(flat99: list[float]) -> list[float]:
    """Compute the 12 joint-angle features from a normalized 99-dim vector
    (hip-centered + torso-scale-normalized — apply `normalize_landmarks`
    first).
    """
    p = np.asarray(flat99, dtype=np.float64)

    l_shoulder, r_shoulder = _pt(p, L_SHOULDER), _pt(p, R_SHOULDER)
    l_elbow, r_elbow = _pt(p, L_ELBOW), _pt(p, R_ELBOW)
    l_wrist, r_wrist = _pt(p, L_WRIST), _pt(p, R_WRIST)
    l_hip, r_hip = _pt(p, L_HIP), _pt(p, R_HIP)
    l_knee, r_knee = _pt(p, L_KNEE), _pt(p, R_KNEE)
    l_ankle, r_ankle = _pt(p, L_ANKLE), _pt(p, R_ANKLE)
    l_foot, r_foot = _pt(p, L_FOOT_INDEX), _pt(p, R_FOOT_INDEX)

    left_elbow = _angle_at(l_shoulder, l_elbow, l_wrist)
    right_elbow = _angle_at(r_shoulder, r_elbow, r_wrist)

    left_knee = _angle_at(l_hip, l_knee, l_ankle)
    right_knee = _angle_at(r_hip, r_knee, r_ankle)

    left_hip = _angle_at(l_shoulder, l_hip, l_knee)
    right_hip = _angle_at(r_shoulder, r_hip, r_knee)

    left_shoulder_angle = _angle_at(l_elbow, l_shoulder, l_hip)
    right_shoulder_angle = _angle_at(r_elbow, r_shoulder, r_hip)

    left_ankle = _angle_at(l_knee, l_ankle, l_foot)
    right_ankle = _angle_at(r_knee, r_ankle, r_foot)

    shoulder_mid = (l_shoulder + r_shoulder) / 2.0
    spine_tilt = _angle_between(shoulder_mid, np.array([0.0, -1.0, 0.0]))

    shoulder_line = r_shoulder - l_shoulder
    shoulder_line_tilt = _angle_between(shoulder_line, np.array([1.0, 0.0, 0.0]))

    return [
        left_elbow, right_elbow,
        left_knee, right_knee,
        left_hip, right_hip,
        left_shoulder_angle, right_shoulder_angle,
        left_ankle, right_ankle,
        spine_tilt, shoulder_line_tilt,
    ]
