"""
feature_vector.py — Assembles the unified 117-dim model input vector.

    117 = 99 (normalized landmarks) + 12 (joint-angle features) + 6 (IMU,
          zero-filled today)

Matches TOTAL_FEATURE_SIZE in yoga-pose-correction-ai's train_model.js /
server.js (LANDMARK_FEATURE_SIZE + ANGLE_FEATURE_SIZE + IMU_FEATURE_SIZE).
"""
from __future__ import annotations

from .normalize import normalize_landmarks, LANDMARK_FEATURE_SIZE
from .joint_angles import compute_joint_angles, JOINT_ANGLE_FEATURE_SIZE
from .imu_bridge import zero_imu_features, IMU_FEATURE_SIZE

FEATURE_VECTOR_SIZE = LANDMARK_FEATURE_SIZE + JOINT_ANGLE_FEATURE_SIZE + IMU_FEATURE_SIZE  # 117


def build_feature_vector(raw_flat99: list[float], imu_features: list[float] | None = None) -> list[float]:
    """Build the 117-dim unified feature vector from raw (un-normalized)
    MediaPipe landmarks.

    Args:
        raw_flat99: length-99 raw landmark vector straight from MediaPipe
            (not yet normalized).
        imu_features: optional length-6 real IMU joint-angle features (see
            imu_bridge.quaternion_to_joint_angles). Defaults to zero-filled,
            matching the current production "modality dropout" setting.

    Returns:
        Length-117 feature vector: [99 normalized landmarks] +
        [12 joint angles] + [6 IMU features].
    """
    normalized = normalize_landmarks(raw_flat99)
    angles = compute_joint_angles(normalized)
    imu = list(imu_features) if imu_features is not None else zero_imu_features()

    if len(imu) != IMU_FEATURE_SIZE:
        raise ValueError(f"expected {IMU_FEATURE_SIZE} IMU features, got {len(imu)}")

    vector = normalized + angles + imu
    assert len(vector) == FEATURE_VECTOR_SIZE
    return vector
