#!/usr/bin/env python3
"""
generate_bad_form.py — Build labeled incorrect-form samples for the corrective-feedback model.

  python generate_bad_form.py --app-dir ~/yoga-pose-correction-ai --per-label 200 --dry-run
  python generate_bad_form.py --app-dir ~/yoga-pose-correction-ai --per-label 200 --include-correct
  python generate_bad_form.py --poses Triangle --joints leftKneeAngle rightKneeAngle --min-deg 15 --max-deg 45

Reads training_data_real.json (falls back to training_data.json, ignoring synthetic rows)
and writes bad_form_samples.json. These rows are for the CORRECTIVE model only — keep them
out of the step-classifier training file and out of the reference-median computation.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.bad_form import BadFormConfig, generate_bad_form, JOINTS


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app-dir", default=os.path.join(here, "..", "yoga-pose-correction-ai"))
    ap.add_argument("--input"); ap.add_argument("--out")
    ap.add_argument("--per-label", type=int, default=200)
    ap.add_argument("--min-deg", type=float, default=10); ap.add_argument("--max-deg", type=float, default=40)
    ap.add_argument("--joints", nargs="+", default=list(JOINTS), choices=list(JOINTS))
    ap.add_argument("--poses", nargs="+", default=[])
    ap.add_argument("--include-correct", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    real = os.path.join(a.app_dir, "training_data_real.json")
    src = a.input or (real if os.path.exists(real) else os.path.join(a.app_dir, "training_data.json"))
    if not os.path.exists(src):
        sys.exit(f"❌ {src} not found (use --input or --app-dir)")
    print(f"📂 Reading {src}")
    rows = json.load(open(src))
    cfg = BadFormConfig(per_label=a.per_label, min_deg=a.min_deg, max_deg=a.max_deg, joints=a.joints,
                        poses=a.poses, include_correct=a.include_correct, seed=a.seed)
    if a.dry_run:
        cfg.per_label = min(cfg.per_label, 3)
    out, rep = generate_bad_form(rows, cfg)
    print(f"   labels: {rep['labels']}  rows: {rep['rows']}  discarded attempts: {rep['dropped']}")
    if a.dry_run:
        print("🧪 dry run (3 per label) — nothing written."); return
    path = a.out or os.path.join(a.app_dir, "bad_form_samples.json")
    json.dump(out, open(path, "w")); json.dump(rep, open(path + ".report.json", "w"), indent=2, default=str)
    print(f"💾 Wrote {len(out)} rows to {path}")


if __name__ == "__main__":
    main()
