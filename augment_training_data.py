#!/usr/bin/env python3
"""
augment_training_data.py — Add synthetic samples to yoga-pose-correction-ai's training data.

Examples
--------
  # preview only, nothing written
  python augment_training_data.py --dry-run

  # write augmented rows (originals + new) to a NEW file, leaving the app untouched
  python augment_training_data.py --copies 1 --out augmented_training_data.json

  # balance rare steps up to 3000 rows each, and update the app's file in place (backup made)
  python augment_training_data.py --target-per-label 3000 --in-place

  # stronger perturbations
  python augment_training_data.py --jitter 0.02 --rotation 10 --scale 0.08 --in-place

Defaults point at ../yoga-pose-correction-ai/training_data.json; override with --app-dir or --input.
"""
import argparse, json, os, shutil, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.augment import AugmentConfig, augment_dataset, fill_zero_imu
from src.imu_synth import ImuSynthConfig


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app-dir", default=os.path.join(here, "..", "yoga-pose-correction-ai"),
                    help="yoga-pose-correction-ai folder (default: sibling directory)")
    ap.add_argument("--input", help="training_data.json to read (default: <app-dir>/training_data.json)")
    ap.add_argument("--out", help="write originals+new rows here (default: <app-dir>/training_data_augmented.json)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the input file (a timestamped .bak copy is made first)")
    ap.add_argument("--new-only", action="store_true", help="write ONLY the new rows, not the originals")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")

    ap.add_argument("--copies", type=int, default=1, help="new rows per source row (default 1)")
    ap.add_argument("--target-per-label", type=int, default=0,
                    help="top every step label up to N rows instead of a fixed multiplier")
    ap.add_argument("--jitter", type=float, default=0.01, help="gaussian noise std (default 0.01)")
    ap.add_argument("--z-jitter", type=float, default=0.02, help="extra depth noise std (default 0.02)")
    ap.add_argument("--rotation", type=float, default=6.0, help="max in-plane rotation, degrees (default 6)")
    ap.add_argument("--scale", type=float, default=0.05, help="scale range +-x (default 0.05)")
    ap.add_argument("--limb-stretch", type=float, default=0.04, help="limb length variation +-x (default 0.04)")
    ap.add_argument("--mirror", action="store_true", help="also add a mirrored copy of each new row")
    ap.add_argument("--mark-synthetic", action="store_true", help='tag new rows with "synthetic": true')
    ap.add_argument("--synth-imu", action="store_true",
                    help="synthesize the 6 IMU slots of new rows from their landmarks (sensor model)")
    ap.add_argument("--fill-imu", action="store_true",
                    help="also fill IMU slots of ORIGINAL rows that are all zeros (needs --synth-imu)")
    ap.add_argument("--imu-noise", type=float, default=1.5, help="IMU white noise std, degrees (default 1.5)")
    ap.add_argument("--imu-offset", type=float, default=2.0, help="IMU per-sample offset std, degrees (default 2.0)")
    ap.add_argument("--imu-dropout", type=float, default=0.0, help="prob. of zeroing IMU slots (default 0)")
    ap.add_argument("--imu-calibration", help="JSON from fit_calibration() (gain/bias_deg/noise_std_deg)")
    ap.add_argument("--poses", nargs="+", default=[], help="only augment poses whose name contains any of these")
    ap.add_argument("--max-multiplier", type=int, default=0, help="cap new rows per label at N x its real rows")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    real = os.path.join(a.app_dir, "training_data_real.json")
    src = a.input or (real if os.path.exists(real) else os.path.join(a.app_dir, "training_data.json"))
    if not os.path.exists(src):
        sys.exit(f"❌ {src} not found. Build it first with prepare_dataset_v2.py / retrain.sh in the app, "
                 f"or pass --input.")
    print(f"📂 Reading {src}")
    with open(src) as f:
        rows = json.load(f)

    cfg = AugmentConfig(copies_per_sample=a.copies, target_per_label=a.target_per_label,
                        jitter_std=a.jitter, z_jitter_std=a.z_jitter, max_rotation_deg=a.rotation,
                        scale_range=a.scale, limb_stretch=a.limb_stretch, include_mirror=a.mirror,
                        mark_synthetic=a.mark_synthetic, poses=a.poses, max_multiplier=a.max_multiplier, seed=a.seed)
    icfg = ImuSynthConfig(noise_std_deg=a.imu_noise, offset_std_deg=a.imu_offset, dropout=a.imu_dropout)
    if a.imu_calibration:
        for k, v in json.load(open(a.imu_calibration)).items():
            if hasattr(icfg, k):
                setattr(icfg, k, v)
    cfg.imu, cfg.synth_imu, cfg.fill_imu_originals = icfg, a.synth_imu or a.fill_imu, a.fill_imu
    new_rows, rep = augment_dataset(rows, cfg)
    if cfg.fill_imu_originals:
        rows = fill_zero_imu(rows, cfg)

    if rep["skipped_invalid"]:
        print("   (skipped rows are invalid or already-synthetic; sources are real rows only)")
    print(f"   source rows: {rep['source_rows']}  (invalid skipped: {rep['skipped_invalid']})")
    print(f"   step labels: {rep['labels']}")
    print(f"   NEW rows:    {rep['new_rows']}")
    final = len(new_rows) if a.new_only else rep["source_rows"] + len(new_rows)
    print(f"   output size: {final}")

    if a.dry_run:
        print("🧪 dry run — nothing written.")
        return
    if not new_rows:
        print("Nothing to add.")
        return

    payload = new_rows if a.new_only else rows + new_rows
    if a.in_place:
        out = src
        bak = f"{src}.{time.strftime('%Y%m%d-%H%M%S')}.bak"
        shutil.copy2(src, bak)
        print(f"🛟 Backup: {bak}")
    else:
        out = a.out or os.path.join(a.app_dir, "training_data_augmented.json")
    with open(out, "w") as f:
        json.dump(payload, f)
    with open(out + ".augment_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"💾 Wrote {len(payload)} rows to {out}")
    print("➡️  Retrain in the app with:  node train_model.js   (it reads training_data.json)")


if __name__ == "__main__":
    main()
