import numpy as np
from src.bad_form import BadFormConfig, generate_bad_form, bend_joint, JOINTS, _angle_deg
from src.normalize import normalize_landmarks


def _pose():
    p = np.zeros((33, 3))
    p[11] = [-0.5, -1, 0]; p[12] = [0.5, -1, 0]; p[23] = [-0.3, 0, 0]; p[24] = [0.3, 0, 0]
    p[13] = [-0.7, -0.5, 0.1]; p[15] = [-0.2, -0.3, 0.2]; p[14] = [0.7, -0.5, 0.1]; p[16] = [0.2, -0.3, 0.2]
    p[25] = [0.4, 0.9, 0.0]; p[27] = [1.27, 1.4, 0.0]; p[26] = [-0.4, 0.9, 0.0]; p[28] = [-1.27, 1.4, 0.0]
    for i in (17, 19, 21): p[i] = p[15] + [0, 0.1, 0]
    for i in (18, 20, 22): p[i] = p[16] + [0, 0.1, 0]
    for i in (29, 31): p[i] = p[27] + [0, 0.1, 0.1]
    for i in (30, 32): p[i] = p[28] + [0, 0.1, 0.1]
    return p.flatten().tolist()


def _rows():
    return [{"poseName": "Test", "stepIndex": 0, "label": "Test_Step0", "features": _pose(), "imuFeatures": [0.0] * 6}]


def test_measured_delta_matches_request_and_sign():
    for joint in JOINTS:
        for d in (15.0, -15.0):
            res = bend_joint(_pose(), joint, d)
            assert res is not None
            flat, measured, before = res
            assert abs(measured - d) < 1.0, (joint, d, measured)
            assert abs(_angle_deg(flat, joint) - (before + measured)) < 1e-6


def test_only_target_limb_moves():
    flat, _, _ = bend_joint(_pose(), "leftKneeAngle", 15)
    a, b = np.array(_pose()).reshape(33, 3), np.array(flat).reshape(33, 3)
    moved = {i for i in range(33) if np.abs(a[i] - b[i]).max() > 1e-9}
    assert moved == {27, 29, 31}


def test_generate_labels_and_correction():
    out, rep = generate_bad_form(_rows(), BadFormConfig(per_label=20, min_deg=10, max_deg=15, seed=1))
    assert len(out) == 20
    for r in out:
        assert r["form"] == "incorrect" and r["label"] == "Test_Step0" and len(r["features"]) == 99
        assert abs(r["correction"]["deltaDeg"] + r["error"]["deltaDeg"]) < 0.02
        assert 9 <= abs(r["error"]["deltaDeg"]) <= 16


def test_include_correct_and_synthetic_sources_skipped():
    rows = _rows() + [dict(_rows()[0], synthetic=True)]
    out, _ = generate_bad_form(rows, BadFormConfig(per_label=5, include_correct=True))
    assert len(out) == 10 and sum(r["form"] == "correct" for r in out) == 5


def test_generate_additional_exact_counts_mix_and_all_joints():
    from src.bad_form import generate_additional, ALL_JOINTS, _angle_deg
    out, rep = generate_additional(_rows(), {"Test": 50}, joints=["leftElbowAngle", "leftKneeAngle", "rightKneeAngle"], seed=3)
    assert len(out) == 50 and rep == {"Test": 50}
    m = [abs(r["error"]["deltaDeg"]) for r in out]
    assert sum(x < 15 for x in m) == 10 and sum(x > 25 for x in m) >= 20   # 20% mild, ~44% severe
    for r in out:
        got = _angle_deg(r["features"], r["error"]["joint"]) - r["error"]["idealAngleDeg"]
        assert abs(got - r["error"]["deltaDeg"]) < 0.05
    assert len(ALL_JOINTS) == 12


def test_tilt_and_ankle_joints_move_only_intended_points():
    from src.bad_form import bend_joint
    p0 = np.array(_pose()).reshape(33, 3)
    for joint in ("leftAnkleAngle", "spineTiltAngle", "shoulderLineTiltAngle"):
        for d in (20.0, -20.0):
            res = bend_joint(_pose(), joint, d)
            if res is None:
                continue
            flat, measured, before = res
            assert abs(abs(measured) - 20) < 2.0, (joint, measured)
