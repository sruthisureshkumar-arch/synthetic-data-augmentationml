# yoga-synthetic-augmentation

A standalone, tested, reusable implementation of the synthetic data
augmentation pipeline described in *"Synthetic Data Augmentation for
Multimodal Yoga Pose Correction: Bridging Video Landmark Features and IMU
Sensor Mapping"* (Sruthi Sureshkumar, June 2026).

This library extracts the four core techniques from the production
[`yoga-pose-correction-ai`](https://github.com/ShadyVoxx/yoga-pose-correction-ai)
app — where they currently live inline in `prepare_dataset_v2.py` /
`server.js` — into a documented, independently-testable package you can
reuse, extend, or drop into a different project.

## What's here

| Module | Paper section | Ported from |
|---|---|---|
| `src/normalize.py` | 4.1 Hip-Centered Torso-Scale Normalization | `normalize_landmarks()` in `prepare_dataset_v2.py` / `normalizeLandmarks()` in `server.js` |
| `src/mirror.py` | 4.2 Left-Right Mirror Augmentation | `mirror_landmarks()` in `prepare_dataset_v2.py` |
| `src/step_clustering.py` | 4.3 K-Means Temporal Step Clustering | `kmeans()` / `median_smooth()` in `prepare_dataset_v2.py` |
| `src/imu_bridge.py` | 4.4 Zero-Padded IMU Channel + 5. IMU-to-Joint-Angle Mapping | `IMU_ENABLED = false` zero-fill logic in `train_model.js`/`server.js`; quaternion-to-joint-angle math is a **new implementation** of the prototype described in the paper (no quaternion-handling code existed yet in the app) |
| `src/joint_angles.py` | Section 3 (117-dim vector, 12 joint-angle features) | `computeJointAngles()` in `pose_features.mjs` |
| `src/feature_vector.py` | Section 3 (unified 117-dim vector) | Assembles the above into `TOTAL_FEATURE_SIZE` from `train_model.js` |

All ported functions are numerically identical to the production code —
same formulas, same landmark indices, same k-means implementation (no
sklearn dependency, matching the sandboxed environment `yoga-pose-correction-ai`
was built in).

## Why a separate repo

`yoga-pose-correction-ai` bundles this logic together with the Express
server, TensorFlow.js training scripts, and the Unreal-Engine-facing
frontend. Pulling the augmentation math out here makes it:

- independently testable (see `tests/`)
- reusable in a different training stack or language port
- easier to read/cite alongside the paper, section by section

It is not a replacement for the production app — `yoga-pose-correction-ai`
remains the source of truth for what's actually deployed. Bug fixes here
should be back-ported there (and vice versa) until the two are unified.

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
from src import normalize_landmarks, mirror_landmarks, kmeans_step_labels, build_feature_vector

# raw_landmarks: flat list of 99 floats from MediaPipe Pose (33 landmarks x xyz)
normalized = normalize_landmarks(raw_landmarks)
mirrored = mirror_landmarks(normalized)

# 117-dim vector ready for the model, IMU channels zero-filled by default
vector = build_feature_vector(raw_landmarks)
assert len(vector) == 117
```

Run the full end-to-end demo (generates synthetic sample data, no real
dataset required):

```bash
python examples/generate_sample_recording.py
python examples/run_pipeline.py
```

## Tests

```bash
python -m pytest tests/ -v
```

## Incorporation plan (Section 7 of the paper)

`imu_bridge.quaternion_to_joint_angles()` is ready to receive real IMU
segment quaternions once matched video+IMU recordings are collected. Swap
`zero_imu_features()` for real values in `feature_vector.build_feature_vector()`
and fine-tune the existing model on the mixed dataset — see Section 7 for
the full six-step plan.

## Reference

Sureshkumar, S. (2026). *Synthetic Data Augmentation for Multimodal Yoga
Pose Correction: Bridging Video Landmark Features and IMU Sensor Mapping.*
IoT-Driven Yoga Posture Monitoring & Corrective Feedback System.
