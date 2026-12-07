"""
imu_synth.py — Synthesize the 6 IMU feature slots from video landmarks.

The 6 IMU slots are bilateral elbow / knee / hip flexion (radians), the same
joints a wearable sensor pair would give via imu_bridge.quaternion_to_joint_angles.
Here they are generated from the video landmarks instead, then passed through a
simple SENSOR MODEL so they look like wearable output rather than a copy of the
video angles:

    imu = gain * video_angle + bias + per-sample offset + noise      (per channel)
    then, with probability `dropout`, the whole vector is zeroed (modality dropout,
    same convention as the zero-padded IMU channel).

Defaults are conservative ASSUMPTIONS, not measurements. Fit real values from
paired video+IMU recordings with `fit_calibration()` and pass the result in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .joint_angles import compute_joint_angles
from .imu_bridge import IMU_FEATURE_SIZE, JOINT_ANGLE_NAMES

# first 6 of the 12 video angles are exactly the 6 IMU channels
# (leftElbow, rightElbow, leftKnee, rightKnee, leftHip, rightHip)
_N = IMU_FEATURE_SIZE


@dataclass
class ImuSynthConfig:
    noise_std_deg: float = 1.5      # white sensor/fusion noise per sample
    offset_std_deg: float = 2.0     # slow offset (mounting/drift) drawn once per sample
    dropout: float = 0.0            # prob. of zeroing all 6 slots
    gain: list = field(default_factory=lambda: [1.0] * _N)
    bias_deg: list = field(default_factory=lambda: [0.0] * _N)


def video_angles6(flat99) -> np.ndarray:
    return np.asarray(compute_joint_angles(list(flat99))[:_N], dtype=np.float64)


def synthesize_imu_features(flat99, cfg: ImuSynthConfig, rng: np.random.RandomState):
    """6 synthetic IMU joint angles (radians) for one normalised landmark vector."""
    if cfg.dropout > 0 and rng.rand() < cfg.dropout:
        return [0.0] * _N
    a = video_angles6(flat99)
    a = a * np.asarray(cfg.gain) + np.radians(np.asarray(cfg.bias_deg))
    a = a + np.radians(rng.normal(0.0, cfg.offset_std_deg, _N)) \
          + np.radians(rng.normal(0.0, cfg.noise_std_deg, _N))
    return [round(float(v), 6) for v in np.clip(a, 0.0, math.pi)]


def fit_calibration(video_angles, imu_angles) -> dict:
    """Fit per-channel gain/bias/residual-std from PAIRED data.

    video_angles, imu_angles: arrays (n, 6) radians, rows aligned in time.
    Returns kwargs for ImuSynthConfig: gain, bias_deg, noise_std_deg (mean residual std),
    so synthetic IMU inherits the real video-vs-sensor disagreement.
    """
    v, s = np.asarray(video_angles, float), np.asarray(imu_angles, float)
    assert v.shape == s.shape and v.shape[1] == _N and len(v) > 10
    gain, bias, resid = [], [], []
    for j in range(_N):
        A = np.vstack([v[:, j], np.ones(len(v))]).T
        (g, b), *_ = np.linalg.lstsq(A, s[:, j], rcond=None)
        gain.append(float(g)); bias.append(float(math.degrees(b)))
        resid.append(float(np.std(s[:, j] - (g * v[:, j] + b))))
    return {"gain": gain, "bias_deg": bias,
            "noise_std_deg": float(math.degrees(np.mean(resid))), "offset_std_deg": 0.0,
            "channels": JOINT_ANGLE_NAMES[:_N]}
