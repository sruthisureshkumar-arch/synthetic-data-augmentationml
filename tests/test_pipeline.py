"""
Correctness tests for the synthetic data augmentation library.
Run with: pytest tests/ -v   (or: python -m pytest tests/)
"""
import numpy as np
import pytest

from src.normalize import normalize_landmarks, LEFT_HIP, RIGHT_HIP
from src.mirror import mirror_landmarks, is_involution_consistent, MIRROR_PAIRS
from src.step_clustering import kmeans_step_labels, median_smooth
from src.imu_bridge import (
    zero_imu_features,
    quaternion_to_rotation_matrix,
    relative_joint_angle,
    quaternion_to_joint_angles,
    IMU_FEATURE_SIZE,
)
from src.joint_angles import compute_joint_angles, JOINT_ANGLE_FEATURE_SIZE
from src.feature_vector import build_feature_vector, FEATURE_VECTOR_SIZE


def _fake_landmarks(seed=0):
    """A plausible-ish standing-pose landmark vector (33 x 3), randomized
    but with hips/shoulders positioned sanely so torso_scale > 0."""
    rng = np.random.RandomState(seed)
    pts = rng.uniform(0.3, 0.7, size=(33, 3))
    pts[11] = [0.4, 0.3, 0.0]  # L_SHOULDER
    pts[12] = [0.6, 0.3, 0.0]  # R_SHOULDER
    pts[23] = [0.42, 0.6, 0.0]  # L_HIP
    pts[24] = [0.58, 0.6, 0.0]  # R_HIP
    return pts.flatten().tolist()


class TestNormalize:
    def test_output_length(self):
        assert len(normalize_landmarks(_fake_landmarks())) == 99

    def test_hip_midpoint_is_origin(self):
        normed = np.array(normalize_landmarks(_fake_landmarks())).reshape(33, 3)
        hip_mid = (normed[LEFT_HIP] + normed[RIGHT_HIP]) / 2.0
        assert np.allclose(hip_mid, 0.0, atol=1e-9)

    def test_degenerate_pose_no_crash(self):
        # hips == shoulders -> scale would be 0, should fall back to 1.0
        flat = [0.5, 0.5, 0.0] * 33
        result = normalize_landmarks(flat)
        assert len(result) == 99
        assert all(np.isfinite(v) for v in result)

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError):
            normalize_landmarks([0.0] * 50)


class TestMirror:
    def test_output_length(self):
        normed = normalize_landmarks(_fake_landmarks())
        assert len(mirror_landmarks(normed)) == 99

    def test_involution(self):
        normed = normalize_landmarks(_fake_landmarks())
        assert is_involution_consistent(normed)

    def test_x_negated(self):
        normed = np.array(normalize_landmarks(_fake_landmarks())).reshape(33, 3)
        mirrored = np.array(mirror_landmarks(normed.flatten())).reshape(33, 3)
        # After swapping pairs, x of mirrored[a] == -x of original[b]
        for a, b in MIRROR_PAIRS:
            assert np.isclose(mirrored[a][0], -normed[b][0])

    def test_all_33_landmarks_covered_or_symmetric(self):
        touched = {i for pair in MIRROR_PAIRS for i in pair}
        untouched = set(range(33)) - touched
        # only the nose (index 0) has no contralateral pair; mouth corners
        # (9, 10) are themselves a left/right pair and ARE in MIRROR_PAIRS
        assert untouched == {0}


class TestStepClustering:
    def test_cluster_count_matches_k(self):
        rng = np.random.RandomState(1)
        # 6 well-separated temporal blobs simulating 6 pose steps
        blocks = [rng.normal(loc=i * 5, scale=0.2, size=(10, 8)) for i in range(6)]
        X = np.vstack(blocks)
        labels = kmeans_step_labels(X, num_steps=6)
        assert set(labels.tolist()) <= set(range(6))
        assert len(labels) == len(X)

    def test_chronological_ordering(self):
        rng = np.random.RandomState(2)
        blocks = [rng.normal(loc=i * 10, scale=0.1, size=(15, 4)) for i in range(4)]
        X = np.vstack(blocks)
        labels = kmeans_step_labels(X, num_steps=4)
        # early frames should mostly get low step indices, late frames high
        assert labels[:15].mean() < labels[-15:].mean()

    def test_median_smooth_removes_single_frame_flicker(self):
        noisy = np.array([0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1])
        smoothed = median_smooth(noisy, window=5)
        # the single-frame flip at index 3 should be smoothed away
        assert smoothed[3] == 0


class TestImuBridge:
    def test_zero_imu_features(self):
        z = zero_imu_features()
        assert z == [0.0] * IMU_FEATURE_SIZE

    def test_identity_quaternion_gives_identity_rotation(self):
        R = quaternion_to_rotation_matrix((1.0, 0.0, 0.0, 0.0))
        assert np.allclose(R, np.eye(3), atol=1e-9)

    def test_relative_angle_zero_for_identical_orientation(self):
        R = quaternion_to_rotation_matrix((0.9, 0.1, 0.2, 0.3))
        assert np.isclose(relative_joint_angle(R, R), 0.0, atol=1e-6)

    def test_90_degree_rotation_gives_pi_over_2(self):
        identity = quaternion_to_rotation_matrix((1.0, 0.0, 0.0, 0.0))
        # 90-degree rotation about z: w=cos(45deg), z=sin(45deg)
        import math
        half = math.pi / 4
        q90 = (math.cos(half), 0.0, 0.0, math.sin(half))
        R90 = quaternion_to_rotation_matrix(q90)
        angle = relative_joint_angle(identity, R90)
        assert np.isclose(angle, math.pi / 2, atol=1e-6)

    def test_quaternion_to_joint_angles_missing_segments_zero_fill(self):
        angles = quaternion_to_joint_angles({})
        assert angles == [0.0] * IMU_FEATURE_SIZE

    def test_quaternion_to_joint_angles_length(self):
        segs = {
            "left_upper_arm": (1, 0, 0, 0), "left_forearm": (1, 0, 0, 0),
            "torso": (1, 0, 0, 0), "left_thigh": (1, 0, 0, 0),
        }
        angles = quaternion_to_joint_angles(segs)
        assert len(angles) == IMU_FEATURE_SIZE


class TestFeatureVector:
    def test_total_size_is_117(self):
        assert FEATURE_VECTOR_SIZE == 117

    def test_build_feature_vector_default_zero_imu(self):
        vec = build_feature_vector(_fake_landmarks())
        assert len(vec) == 117
        assert vec[-6:] == [0.0] * 6  # IMU channels zero-filled by default

    def test_build_feature_vector_with_real_imu(self):
        vec = build_feature_vector(_fake_landmarks(), imu_features=[0.1] * 6)
        assert vec[-6:] == [0.1] * 6

    def test_wrong_imu_length_raises(self):
        with pytest.raises(ValueError):
            build_feature_vector(_fake_landmarks(), imu_features=[0.1] * 3)

    def test_joint_angle_segment_length(self):
        normed = normalize_landmarks(_fake_landmarks())
        angles = compute_joint_angles(normed)
        assert len(angles) == JOINT_ANGLE_FEATURE_SIZE
        assert all(0.0 <= a <= np.pi + 1e-6 for a in angles)
