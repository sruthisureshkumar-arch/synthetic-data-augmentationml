import numpy as np
from src.augment import AugmentConfig, augment_dataset, augment_features, validate_row, LANDMARK_FEATURES
from src.normalize import normalize_landmarks


def _row(label="Tadasana_Step0", seed=0):
    rng = np.random.RandomState(seed)
    pts = rng.uniform(0.3, 0.7, (33, 3))
    pts[11] = [0.4, 0.3, 0]; pts[12] = [0.6, 0.3, 0]; pts[23] = [0.42, 0.6, 0]; pts[24] = [0.58, 0.6, 0]
    return {"poseName": "Tadasana", "stepIndex": 0, "label": label,
            "features": [round(v, 6) for v in normalize_landmarks(pts.flatten().tolist())],
            "imuFeatures": [0.0] * 6}


def test_row_shape_and_label_preserved():
    new, rep = augment_dataset([_row(), _row(seed=1)], AugmentConfig(copies_per_sample=3))
    assert len(new) == 6 and all(validate_row(r) for r in new)
    assert {r["label"] for r in new} == {"Tadasana_Step0"}
    assert all(len(r["imuFeatures"]) == 6 for r in new)


def test_perturbation_is_small():
    r = _row()
    out = augment_features(r["features"], AugmentConfig(), np.random.RandomState(0))
    d = np.abs(np.array(out) - np.array(r["features"]))
    assert d.mean() < 0.15 and d.max() < 0.6 and d.max() > 0


def test_zero_config_is_identity():
    cfg = AugmentConfig(jitter_std=0, z_jitter_std=0, max_rotation_deg=0, scale_range=0, limb_stretch=0)
    r = _row()
    assert np.allclose(augment_features(r["features"], cfg, np.random.RandomState(0)), r["features"], atol=1e-6)


def test_target_per_label_balances_only_rare():
    rows = [_row("A_Step0", i) for i in range(10)] + [_row("B_Step1", 99)]
    new, rep = augment_dataset(rows, AugmentConfig(target_per_label=10))
    assert rep["per_label_new"] == {"A_Step0": 0, "B_Step1": 9}
    assert len(new) == 9


def test_deterministic_and_sources_untouched():
    rows = [_row()]
    snap = [list(r["features"]) for r in rows]
    a, _ = augment_dataset(rows, AugmentConfig(seed=5))
    b, _ = augment_dataset(rows, AugmentConfig(seed=5))
    assert a == b and [r["features"] for r in rows] == snap


def test_invalid_rows_skipped_and_mirror_and_marker():
    rows = [_row(), {"label": "x", "features": [1, 2]}]
    new, rep = augment_dataset(rows, AugmentConfig(include_mirror=True, mark_synthetic=True))
    assert rep["skipped_invalid"] == 1 and len(new) == 2 and all(r["synthetic"] for r in new)


def test_synth_imu_matches_video_angles_when_noise_off():
    from src.imu_synth import ImuSynthConfig, synthesize_imu_features, video_angles6
    r = _row()
    cfg = ImuSynthConfig(noise_std_deg=0, offset_std_deg=0)
    assert np.allclose(synthesize_imu_features(r["features"], cfg, np.random.RandomState(0)),
                       video_angles6(r["features"]), atol=1e-5)


def test_synth_imu_in_dataset_and_dropout_and_fill():
    from src.augment import fill_zero_imu
    from src.imu_synth import ImuSynthConfig
    rows = [_row(seed=i) for i in range(20)]
    new, _ = augment_dataset(rows, AugmentConfig(synth_imu=True))
    assert all(any(r["imuFeatures"]) and len(r["imuFeatures"]) == 6 for r in new)
    new, _ = augment_dataset(rows, AugmentConfig(synth_imu=True, imu=ImuSynthConfig(dropout=1.0)))
    assert all(r["imuFeatures"] == [0.0] * 6 for r in new)
    filled = fill_zero_imu(rows, AugmentConfig(synth_imu=True))
    assert all(any(r["imuFeatures"]) for r in filled) and not any(rows[0]["imuFeatures"])


def test_fit_calibration_recovers_gain_bias():
    from src.imu_synth import fit_calibration
    rng = np.random.RandomState(0)
    v = rng.uniform(0.5, 2.5, (200, 6))
    s = 0.9 * v + np.radians(3.0) + rng.normal(0, 0.01, v.shape)
    c = fit_calibration(v, s)
    assert abs(c["gain"][0] - 0.9) < 0.02 and abs(c["bias_deg"][0] - 3.0) < 1.0


def test_poses_filter_and_multiplier_cap():
    rows = [_row("Tadasana_Step0", i) for i in range(10)] + [dict(_row("Savasana_Step1", 50), poseName="Savasana")]
    new, rep = augment_dataset(rows, AugmentConfig(target_per_label=100, poses=["savasana"], max_multiplier=3))
    assert rep["per_label_new"] == {"Savasana_Step1": 3, "Tadasana_Step0": 0}


def test_synthetic_rows_never_used_as_sources():
    rows = [_row("A_Step0", 1), dict(_row("A_Step0", 2), synthetic=True)]
    new, rep = augment_dataset(rows, AugmentConfig(copies_per_sample=2))
    assert rep["skipped_invalid"] == 1 and len(new) == 2
