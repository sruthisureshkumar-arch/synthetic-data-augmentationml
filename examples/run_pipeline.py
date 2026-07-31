#!/usr/bin/env python3
"""
run_pipeline.py — End-to-end demo of the synthetic data augmentation
pipeline on a synthetic sample recording.

Mirrors the flow of process_zip() in yoga-pose-correction-ai's
prepare_dataset_v2.py, but runs against generated sample data
(examples/sample_recording.json) so it's runnable standalone with no
real dataset required.

Usage:
    python examples/run_pipeline.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.normalize import normalize_landmarks
from src.mirror import mirror_landmarks
from src.step_clustering import kmeans_step_labels, downsample_frames
from src.imu_bridge import zero_imu_features, quaternion_to_joint_angles
from src.feature_vector import FEATURE_VECTOR_SIZE

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "sample_recording.json")


def main():
    with open(SAMPLE_PATH) as f:
        recording = json.load(f)

    pose_name = recording["poseName"]
    num_steps = recording["numSteps"]
    frames = recording["frames"]  # list of {landmarks: [99 floats]}

    print(f"Recording: {pose_name}  ({len(frames)} raw frames, {num_steps} steps)")

    # 1. Downsample
    sampled = downsample_frames(frames, every=2)
    print(f"After downsampling: {len(sampled)} frames")

    # 2. Normalize each frame
    normalized = [normalize_landmarks(f["landmarks"]) for f in sampled]

    # 3. K-means step clustering (no manual annotation needed)
    step_labels = kmeans_step_labels(np.array(normalized), num_steps=num_steps)
    print(f"Assigned step labels (first 20): {step_labels[:20].tolist()}")

    # 4. Mirror augmentation + zero-padded IMU + 117-dim feature vector
    #    (norm_flat is already normalized, so assemble the vector directly
    #    from its parts rather than re-normalizing via build_feature_vector,
    #    which expects raw un-normalized landmarks as input)
    from src.joint_angles import compute_joint_angles
    dataset = []
    for norm_flat, step in zip(normalized, step_labels):
        angles = compute_joint_angles(norm_flat)
        vector = norm_flat + angles + zero_imu_features()
        assert len(vector) == FEATURE_VECTOR_SIZE
        dataset.append({"poseName": pose_name, "stepIndex": int(step), "features": vector})

        # Mirror augmentation doubles the sample
        mirrored = mirror_landmarks(norm_flat)
        mirrored_angles = compute_joint_angles(mirrored)
        mirrored_vector = mirrored + mirrored_angles + zero_imu_features()
        dataset.append({"poseName": pose_name, "stepIndex": int(step), "features": mirrored_vector})

    print(f"\nFinal dataset: {len(dataset)} samples "
          f"({len(sampled)} original + {len(sampled)} mirrored)")
    print(f"Feature vector size: {len(dataset[0]['features'])} "
          f"(should be {FEATURE_VECTOR_SIZE})")

    # 5. IMU-to-joint-angle prototype demo (Section 5) — independent of the
    #    zero-padded training path; shows how real sensor data would be
    #    converted once incorporated.
    print("\n--- IMU-to-joint-angle prototype demo ---")
    example_quaternions = {
        "left_upper_arm": (0.98, 0.0, 0.0, 0.17),
        "left_forearm": (0.87, 0.0, 0.0, 0.5),
        "torso": (1.0, 0.0, 0.0, 0.0),
        "left_thigh": (0.92, 0.0, 0.38, 0.0),
    }
    imu_angles = quaternion_to_joint_angles(example_quaternions)
    print(f"IMU-derived joint angles (radians): {[round(a, 3) for a in imu_angles]}")

    out_path = os.path.join(os.path.dirname(__file__), "output_dataset.json")
    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
