#!/usr/bin/env python3
"""
generate_sample_recording.py — Generates a synthetic sample_recording.json
so run_pipeline.py works out of the box with no real dataset.

Simulates a 6-step standing pose (~Tadasana) as 6 temporally-separated
"blobs" of landmark motion, similar in spirit to a real recording where a
participant moves through distinct sub-phases.
"""
import json
import os

import numpy as np

OUT_PATH = os.path.join(os.path.dirname(__file__), "sample_recording.json")

NUM_STEPS = 6
FRAMES_PER_STEP = 20


def make_frame(step_idx, rng):
    """A 33x3 landmark frame perturbed around a per-step base pose."""
    base = rng.uniform(0.3, 0.7, size=(33, 3))
    # Nudge shoulders/hips per step so clustering has real structure to find
    drift = step_idx * 0.03
    base[11] = [0.4 + drift, 0.3, 0.0]   # L_SHOULDER
    base[12] = [0.6 + drift, 0.3, 0.0]   # R_SHOULDER
    base[23] = [0.42 + drift, 0.6, 0.0]  # L_HIP
    base[24] = [0.58 + drift, 0.6, 0.0]  # R_HIP
    noise = rng.normal(0, 0.01, size=(33, 3))
    return (base + noise).flatten().tolist()


def main():
    rng = np.random.RandomState(42)
    frames = []
    for step in range(NUM_STEPS):
        for _ in range(FRAMES_PER_STEP):
            frames.append({"landmarks": make_frame(step, rng)})

    recording = {
        "poseName": "Tadasana (Mountain Pose)",
        "numSteps": NUM_STEPS,
        "frames": frames,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(recording, f)
    print(f"Wrote {len(frames)} frames to {OUT_PATH}")


if __name__ == "__main__":
    main()
