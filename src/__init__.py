"""
yoga-synthetic-augmentation
============================

A standalone, reusable implementation of the synthetic data augmentation
pipeline described in "Synthetic Data Augmentation for Multimodal Yoga Pose
Correction" (Sruthi Sureshkumar, June 2026).

This package extracts the four core techniques from the production
`yoga-pose-correction-ai` app (prepare_dataset_v2.py / server.js) into a
documented, tested, framework-agnostic library:

  1. normalize    — hip-centered, torso-scale landmark normalization
  2. mirror        — left-right mirror augmentation
  3. step_clustering — K-means temporal step-label clustering
  4. imu_bridge     — zero-padded IMU channels + quaternion-to-joint-angle
                        prototype (IMU -> joint-angle feature bridge)

feature_vector.py combines all of the above into the 117-dim unified
feature vector (99 landmark + 12 joint-angle + 6 IMU) used by the
production model.
"""

from .normalize import normalize_landmarks
from .mirror import mirror_landmarks
from .step_clustering import kmeans_step_labels
from .imu_bridge import zero_imu_features, quaternion_to_joint_angles
from .feature_vector import build_feature_vector, FEATURE_VECTOR_SIZE

__all__ = [
    "normalize_landmarks",
    "mirror_landmarks",
    "kmeans_step_labels",
    "zero_imu_features",
    "quaternion_to_joint_angles",
    "build_feature_vector",
    "FEATURE_VECTOR_SIZE",
]
