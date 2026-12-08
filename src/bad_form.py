"""
bad_form.py — Generate labeled "incorrect form" samples with a KNOWN, measured error.

Takes correct-step landmark rows and bends one joint by a chosen number of
degrees (rotating the distal limb about the joint, in the plane of the joint),
then records exactly how far off it is and what correction fixes it:

    {"poseName", "stepIndex", "label",            # the step this row belongs to (unchanged)
     "features": [99],  "imuFeatures": [6],
     "form": "incorrect",
     "error": {"joint": "leftKneeAngle", "deltaDeg": +23.4,   # measured, not just requested
               "direction": "increase", "idealAngleDeg": 171.2},
     "correction": {"joint": "leftKneeAngle", "deltaDeg": -23.4}}

IMPORTANT: this teaches a model to detect the perturbations generated here. It
does not capture how real people actually get a pose wrong; validate against
real mistakes labelled by an instructor before trusting it.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .joint_angles import compute_joint_angles, JOINT_ANGLE_NAMES

# joint name -> (point a, vertex b, point c, landmarks that move with c)
JOINTS = {
    "leftElbowAngle":     (11, 13, 15, [15, 17, 19, 21]),
    "rightElbowAngle":    (12, 14, 16, [16, 18, 20, 22]),
    "leftKneeAngle":      (23, 25, 27, [27, 29, 31]),
    "rightKneeAngle":     (24, 26, 28, [28, 30, 32]),
    "leftHipAngle":       (11, 23, 25, [25, 27, 29, 31]),
    "rightHipAngle":      (12, 24, 26, [26, 28, 30, 32]),
    "leftShoulderAngle":  (13, 11, 23, [13, 15, 17, 19, 21]),
    "rightShoulderAngle": (14, 12, 24, [14, 16, 18, 20, 22]),
}


# Extra joints (not in the original 8). ankle = vertex joints; the two tilts rotate the upper body.
EXTRA_JOINTS = {
    "leftAnkleAngle":  (25, 27, 31, [29, 31]),
    "rightAnkleAngle": (26, 28, 32, [30, 32]),
    "spineTiltAngle": None,          # upper body (0-22) about the hip midpoint (origin)
    "shoulderLineTiltAngle": None,   # upper body (0-22) about the shoulder midpoint
}
ALL_JOINTS = list(JOINTS) + list(EXTRA_JOINTS)
_TILT = ("spineTiltAngle", "shoulderLineTiltAngle")
_UPPER = list(range(0, 23))


def _spec(joint, p):
    """(origin, axis, moving_idx) for rotating `joint`."""
    if joint in JOINTS or (joint in EXTRA_JOINTS and EXTRA_JOINTS[joint] is not None):
        a, b, c, moving = JOINTS.get(joint) or EXTRA_JOINTS[joint]
        return p[b], np.cross(p[a] - p[b], p[c] - p[b]), moving
    if joint == "spineTiltAngle":
        sm = (p[11] + p[12]) / 2.0
        return np.zeros(3), np.cross(sm, np.array([0.0, -1.0, 0.0])), _UPPER
    sm = (p[11] + p[12]) / 2.0
    return sm, np.cross(p[12] - p[11], np.array([1.0, 0.0, 0.0])), _UPPER


@dataclass
class BadFormConfig:
    per_label: int = 200            # incorrect samples generated per step label
    min_deg: float = 10.0
    max_deg: float = 40.0
    joints: list = field(default_factory=lambda: list(JOINTS))
    poses: list = field(default_factory=list)   # substring filter, empty = all
    include_correct: bool = False   # also emit an unmodified "correct" copy per bad one
    tol_deg: float = 1.0            # discard if measured |delta| < min_deg - tol
    seed: int = 0


def _rotate(points, origin, axis, theta):
    k = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = math.cos(theta), math.sin(theta)
    v = points - origin
    return origin + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)


def _angle_deg(flat, name):
    return math.degrees(compute_joint_angles(list(flat))[JOINT_ANGLE_NAMES.index(name)])


def bend_joint(flat99, joint, delta_deg):
    """Return (new_flat99, measured_delta_deg, before_deg) after bending `joint` by ~delta_deg
    (sign = increase/decrease of the joint angle). None if it can't be done."""
    p = np.asarray(flat99, float).reshape(33, 3)
    origin, axis, moving = _spec(joint, p)
    if np.linalg.norm(axis) < 1e-6:
        axis = np.array([0.0, 0.0, 1.0])
    before = _angle_deg(flat99, joint)
    for sign in (1.0, -1.0):
        q = p.copy()
        q[moving] = _rotate(p[moving], origin, axis, sign * math.radians(abs(delta_deg)))
        flat = q.flatten()
        d = _angle_deg(flat, joint) - before
        if (d > 0) == (delta_deg > 0) and abs(d) > 1e-3:
            return flat.tolist(), d, before
    return None


def generate_bad_form(rows, cfg: BadFormConfig):
    rng = np.random.RandomState(cfg.seed)
    by_label = defaultdict(list)
    for r in rows:
        if r.get("synthetic") or len(r.get("features", [])) != 99:
            continue
        if cfg.poses and not any(p.lower() in str(r.get("poseName", "")).lower() for p in cfg.poses):
            continue
        by_label[r["label"]].append(r)

    out, tried, dropped = [], 0, 0
    for label, src in by_label.items():
        made = 0
        while made < cfg.per_label and tried < cfg.per_label * len(by_label) * 5:
            tried += 1
            base = src[rng.randint(len(src))]
            joint = cfg.joints[rng.randint(len(cfg.joints))]
            mag = rng.uniform(cfg.min_deg, cfg.max_deg) * (1 if rng.rand() < 0.5 else -1)
            res = bend_joint(base["features"], joint, mag)
            if res is None:
                dropped += 1
                continue
            flat, measured, before = res
            after = before + measured
            if after < 5 or after > 175 or abs(measured) < cfg.min_deg - cfg.tol_deg:
                dropped += 1
                continue
            row = {
                "poseName": base["poseName"], "stepIndex": base["stepIndex"], "label": label,
                "features": [round(v, 6) for v in flat],
                "imuFeatures": list(base.get("imuFeatures", [0.0] * 6)),
                "form": "incorrect",
                "error": {"joint": joint, "deltaDeg": round(measured, 2),
                          "direction": "increase" if measured > 0 else "decrease",
                          "idealAngleDeg": round(before, 2)},
                "correction": {"joint": joint, "deltaDeg": round(-measured, 2)},
                "synthetic": True,
            }
            out.append(row)
            if cfg.include_correct:
                out.append({**{k: base[k] for k in ("poseName", "stepIndex", "label", "features")},
                            "imuFeatures": list(base.get("imuFeatures", [0.0] * 6)),
                            "form": "correct", "error": None, "correction": None, "synthetic": True})
            made += 1
    report = {"labels": len(by_label), "rows": len(out), "dropped": dropped, "config": cfg.__dict__}
    return out, report


# magnitude mix: (probability, low_deg, high_deg)  mild <15, moderate 15-25, severe >25
DEFAULT_MIX = ((0.20, 10.0, 15.0), (0.36, 15.0, 25.0), (0.44, 25.0, 40.0))


def _bucket_quotas(n, mix):
    """Largest-remainder split of n rows across the mix buckets."""
    raw = [n * m[0] for m in mix]
    q = [int(x) for x in raw]
    for i in sorted(range(len(mix)), key=lambda i: raw[i] - q[i], reverse=True)[: n - sum(q)]:
        q[i] += 1
    return q


def generate_additional(rows, extra_per_pose, joints=None, mix=DEFAULT_MIX, seed=0, max_tries_factor=200):
    """Generate EXACTLY `extra_per_pose[pose_substring]` new incorrect rows per pose, spread evenly
    across that pose's step labels. Severity mix (default 20% mild <15 deg, 36% moderate 15-25,
    44% severe >25) is enforced on the MEASURED error, per step label. A random joint from `joints`
    (default: all 12) is perturbed. Only real rows (no synthetic) are used as sources."""
    rng = np.random.RandomState(seed)
    joints = joints or ALL_JOINTS
    by_pose = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("synthetic") or len(r.get("features", [])) != 99:
            continue
        by_pose[r["poseName"]][r["label"]].append(r)

    out, report = [], {}
    for sub, n_new in extra_per_pose.items():
        poses = [k for k in by_pose if sub.lower() in k.lower()]
        assert len(poses) == 1, f"'{sub}' matched {poses}"
        labels = sorted(by_pose[poses[0]])
        quota = {l: n_new // len(labels) + (1 if i < n_new % len(labels) else 0) for i, l in enumerate(labels)}
        made_pose = 0
        for label in labels:
            src = by_pose[poses[0]][label]
            left = _bucket_quotas(quota[label], mix)
            tries = 0
            while sum(left) > 0:
                tries += 1
                if tries > max_tries_factor * max(quota[label], 1):
                    raise RuntimeError(f"could not reach quota for {label}")
                open_b = [i for i, c in enumerate(left) if c > 0]
                b = open_b[rng.randint(len(open_b))]
                _, lo, hi = mix[b]
                base = src[rng.randint(len(src))]
                joint = joints[rng.randint(len(joints))]
                res = bend_joint(base["features"], joint, rng.uniform(lo, hi) * (1 if rng.rand() < 0.5 else -1))
                if res is None:
                    continue
                flat, measured, before = res
                lo_b, hi_b = (0.5, 179.5) if joint in _TILT else (5.0, 175.0)
                if not (lo_b <= before + measured <= hi_b):
                    continue
                mag = abs(measured)
                if not ((9.0 if b == 0 else lo) <= mag < (hi if b < len(mix) - 1 else 1e9)):
                    continue            # measured size must land in the bucket we asked for
                left[b] -= 1
                out.append({
                    "poseName": base["poseName"], "stepIndex": base["stepIndex"], "label": label,
                    "features": [round(v, 6) for v in flat],
                    "imuFeatures": list(base.get("imuFeatures", [0.0] * 6)),
                    "form": "incorrect",
                    "error": {"joint": joint, "deltaDeg": round(measured, 2),
                              "direction": "increase" if measured > 0 else "decrease",
                              "idealAngleDeg": round(before, 2)},
                    "correction": {"joint": joint, "deltaDeg": round(-measured, 2)},
                    "synthetic": True,
                })
                made_pose += 1
        report[poses[0]] = made_pose
    return out, report
