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

## Adding synthetic samples to yoga-pose-correction-ai

`augment_training_data.py` reads the app's `training_data.json`, generates new
rows (same format, same labels) and writes them back so `node train_model.js`
trains on them. Expects the app as a sibling folder (`../yoga-pose-correction-ai`);
override with `--app-dir` / `--input`.

```bash
python augment_training_data.py --dry-run                       # preview counts only
python augment_training_data.py --copies 1                      # -> training_data_augmented.json (app untouched)
python augment_training_data.py --target-per-label 3000 --in-place   # balance rare steps, update the app (makes a .bak)
python augment_training_data.py --jitter 0.02 --rotation 10 --scale 0.08 --in-place
```

Each new row is a small perturbation of a real row: limb-length stretch, in-plane
rotation, scale, and coordinate/depth jitter (all tunable; `--mirror` adds flipped
copies). Labels are kept; the 12 joint angles are re-derived from the landmarks
downstream. `--target-per-label` only tops up under-represented steps.

**Caveat:** synthetic rows help robustness/class balance but don't add new real
poses. Keep validation on real, held-out participants only — never augment
validation data, and split by participant *before* augmenting to avoid leakage.

## Synthesizing IMU (sensor) samples from video landmarks

For recordings with no wearable data, `--synth-imu` generates the 6 IMU slots
(L/R elbow, knee, hip flexion, radians) from the landmarks, then applies a sensor
model (gain/bias, per-sample offset, white noise, optional dropout):

```bash
python augment_training_data.py --copies 2 --synth-imu --mark-synthetic       # new rows get synthetic IMU
python augment_training_data.py --copies 2 --synth-imu --fill-imu --out aug.json  # also fill zero-IMU originals
python augment_training_data.py --synth-imu --imu-noise 2 --imu-offset 3 --imu-dropout 0.2 --in-place
python augment_training_data.py --synth-imu --imu-calibration calib.json ...   # real gain/bias/noise
```

**Limits.** These angles come from the same landmarks as the 12 video joint-angle
features, so by default they are *redundant* with them, and the noise/offset
defaults are assumptions. Real value comes from `src.imu_synth.fit_calibration()`:
give it paired (video angle, real IMU angle) arrays from recordings that have both
and it fits per-channel gain/bias/noise so synthetic IMU carries the real
video-vs-sensor disagreement. Also set `imuEnabled: true` in the app's training
config, or the model will ignore these slots.

## Improvement loop (real-only base, fair comparison)

Always augment from the REAL-only file, never from a file that already contains
synthetic rows (the generator now ignores rows flagged `"synthetic": true`).

```bash
# 1. regenerate synthetic rows from the clean base (training_data_real.json)
python augment_training_data.py --poses "Half Camel" "Cobra" --target-per-label 1400 --max-multiplier 10 \
       --jitter 0.015 --mark-synthetic --out training_data_augmented.json --seed 1
# 2. in the app: baseline and augmented on the SAME seeded real validation split
node train_model_aug.js --no-synth --seed 42      # -> model_config_base.json
node train_model_aug.js --seed 42                 # -> model_config_aug.json
# add --imu to both to train with IMU slots on
```
Compare `valAccuracy` and `perPoseAccuracy` in the two configs; tweak `--jitter`,
`--rotation`, `--target-per-label`, rerun step 1-2. Synthetic rows are train-only.

## Bad-form samples for a corrective model

`generate_bad_form.py` bends one joint of a correct-step row by a chosen number of
degrees (elbow, knee, hip, shoulder; left/right) and records the measured error and
the correction that fixes it. Output: `bad_form_samples.json` (for the corrective
model only — keep out of step-classifier training and out of reference medians).

```bash
python generate_bad_form.py --app-dir ~/yoga-pose-correction-ai --per-label 200 --include-correct
python generate_bad_form.py --poses Triangle --joints leftKneeAngle rightKneeAngle --min-deg 15 --max-deg 45
```
It teaches detection of *these* perturbations, not real-world mistakes — validate on
instructor-labelled real errors before trusting it.

## Sync the data and train (for anyone)

```bash
git clone https://github.com/sruthisureshkumar-arch/synthetic-data-augmentationml.git && cd synthetic-data-augmentationml
pip install -r requirements.txt
python scripts/fetch_data.py            # download + verify real data from the data-v1 release
python scripts/build_dataset.py         # regenerate synthetic + bad-form data (≈1 min, deterministic)
cd training && npm install
npm run train:base                      # real rows only      -> model_config_base.json
npm run train:aug                       # real + synthetic    -> model_config_aug.json
```
Compare `valAccuracy` / `perPoseAccuracy` in the two configs. Add real data by appending rows to
`data/training_data_real.json`, then rerun `build_dataset.py`. Change what is generated in
`data/dataset_config.json`. See `data/README.md` for formats and privacy notes.
