"""
augment.py — Generate new synthetic training rows for yoga-pose-correction-ai.

Operates on the app's training_data.json format (a JSON list of):

    {"poseName": str, "stepIndex": int, "label": "<pose>_Step<k>",
     "features": [99 floats]   # hip-centered, torso-scaled landmarks (x,y,z * 33)
     "imuFeatures": [6 floats]}

The 12 joint angles are derived from `features` downstream (pose_features.mjs),
so perturbing the 99 landmark values is enough — angles follow automatically.

Every augmentation keeps the SAME label as its source row: the perturbations
are small enough that a human would still call it the same step. Magnitudes are
all configurable (see AugmentConfig) and default to conservative values.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, asdict

import numpy as np

from .mirror import mirror_landmarks
from .imu_synth import ImuSynthConfig, synthesize_imu_features

N_LANDMARKS = 33
LANDMARK_FEATURES = N_LANDMARKS * 3


@dataclass
class AugmentConfig:
    # Number of new rows generated per source row (ignored if target_per_label set)
    copies_per_sample: int = 1
    # Instead of a fixed multiplier, top every label up to this many rows
    # (rare steps get more copies, abundant steps get none). 0 = off.
    target_per_label: int = 0
    # Gaussian noise added to every coordinate (torso-normalised units; 1.0 = torso length)
    jitter_std: float = 0.01
    # Extra noise on z only (MediaPipe depth is the noisiest axis)
    z_jitter_std: float = 0.02
    # Max in-plane (camera-facing) rotation, degrees, uniform in [-x, +x]
    max_rotation_deg: float = 6.0
    # Uniform scale range: s ~ U(1-x, 1+x)
    scale_range: float = 0.05
    # Per-limb length stretch: each landmark's offset from its parent joint scaled by U(1-x,1+x)
    limb_stretch: float = 0.04
    # Also emit a mirrored copy of each augmented row (source data is usually already mirrored)
    include_mirror: bool = False
    # Add "synthetic": true to generated rows (off by default so rows are byte-compatible)
    mark_synthetic: bool = False
    # Synthesize the 6 IMU slots of NEW rows from their (perturbed) landmarks
    synth_imu: bool = False
    # Also fill ORIGINAL rows whose imuFeatures are all zero (copies; sources untouched)
    fill_imu_originals: bool = False
    imu: ImuSynthConfig = field(default_factory=ImuSynthConfig)
    # Only augment poses whose name contains one of these substrings (empty = all)
    poses: list = field(default_factory=list)
    # Cap new rows per label at (max_multiplier x its real rows) so tiny labels aren't cloned endlessly. 0 = no cap
    max_multiplier: int = 0
    seed: int = 0

    def to_dict(self):
        return asdict(self)


# (child, parent) chains used for limb-length stretch (MediaPipe Pose indices)
_LIMBS = [
    (13, 11), (15, 13), (14, 12), (16, 14),      # arms
    (25, 23), (27, 25), (26, 24), (28, 26),      # legs
]


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def augment_features(flat99, cfg: AugmentConfig, rng: np.random.RandomState):
    """Return one perturbed copy of a normalised 99-float landmark vector."""
    pts = np.asarray(flat99, dtype=np.float64).reshape(N_LANDMARKS, 3).copy()

    # limb stretch (children first so chains compound naturally, wrist after elbow)
    if cfg.limb_stretch > 0:
        for child, parent in _LIMBS:
            k = 1.0 + rng.uniform(-cfg.limb_stretch, cfg.limb_stretch)
            pts[child] = pts[parent] + (pts[child] - pts[parent]) * k

    # in-plane rotation + uniform scale about the hip-midpoint (origin)
    if cfg.max_rotation_deg > 0:
        pts = pts @ _rot_z(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg)).T
    if cfg.scale_range > 0:
        pts *= 1.0 + rng.uniform(-cfg.scale_range, cfg.scale_range)

    # sensor-style noise
    if cfg.jitter_std > 0:
        pts += rng.normal(0.0, cfg.jitter_std, pts.shape)
    if cfg.z_jitter_std > 0:
        pts[:, 2] += rng.normal(0.0, cfg.z_jitter_std, N_LANDMARKS)

    return [round(float(v), 6) for v in pts.flatten()]


def validate_row(row) -> bool:
    f = row.get("features")
    return (
        isinstance(f, list) and len(f) == LANDMARK_FEATURES
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in f)
        and isinstance(row.get("label"), str)
    )


def augment_dataset(rows, cfg: AugmentConfig):
    """Return (new_rows, report). `rows` is the parsed training_data.json list.

    Source rows are never modified; only new rows are returned.
    """
    rng = np.random.RandomState(cfg.seed)
    # never use previously generated synthetic rows as sources (no augmenting augmentations)
    valid = [r for r in rows if validate_row(r) and not r.get("synthetic")]
    skipped = len(rows) - len(valid)

    by_label = defaultdict(list)
    for r in valid:
        by_label[r["label"]].append(r)

    # how many new rows per label
    plan = {}
    for label, src in by_label.items():
        if cfg.poses and not any(p.lower() in str(src[0].get("poseName", "")).lower() for p in cfg.poses):
            plan[label] = 0
            continue
        if cfg.target_per_label > 0:
            plan[label] = max(0, cfg.target_per_label - len(src))
        else:
            plan[label] = len(src) * cfg.copies_per_sample
        if cfg.max_multiplier > 0:
            plan[label] = min(plan[label], len(src) * cfg.max_multiplier)

    new_rows = []
    for label, n_new in plan.items():
        src = by_label[label]
        for i in range(n_new):
            base = src[rng.randint(len(src))]
            feats = augment_features(base["features"], cfg, rng)
            variants = [feats]
            if cfg.include_mirror:
                variants.append([round(v, 6) for v in mirror_landmarks(feats)])
            for v in variants:
                row = {
                    "poseName": base.get("poseName"),
                    "stepIndex": base.get("stepIndex"),
                    "label": label,
                    "features": v,
                    "imuFeatures": (synthesize_imu_features(v, cfg.imu, rng) if cfg.synth_imu
                                    else list(base.get("imuFeatures", [0.0] * 6))),
                }
                if cfg.mark_synthetic:
                    row["synthetic"] = True
                new_rows.append(row)

    report = {
        "source_rows": len(rows),
        "skipped_invalid": skipped,
        "labels": len(by_label),
        "new_rows": len(new_rows),
        "per_label_before": {k: len(v) for k, v in sorted(by_label.items())},
        "per_label_new": {k: v for k, v in sorted(plan.items())},
        "config": cfg.to_dict(),
    }
    return new_rows, report


def fill_zero_imu(rows, cfg: AugmentConfig):
    """Copies of rows whose imuFeatures are all zero, with synthetic IMU filled in."""
    rng = np.random.RandomState(cfg.seed + 1)
    out = []
    for r in rows:
        if validate_row(r) and not any(r.get("imuFeatures", [0.0] * 6)):
            r = dict(r, imuFeatures=synthesize_imu_features(r["features"], cfg.imu, rng))
            if cfg.mark_synthetic:
                r["imuSynthetic"] = True
        out.append(r)
    return out
