#!/usr/bin/env python3
"""
build_dataset.py — Rebuild the synthetic + bad-form datasets from the REAL-only file.
Deterministic: same input + same data/dataset_config.json => same output rows.

  python scripts/build_dataset.py --data-dir data            # expects data/training_data_real.json
Writes into --data-dir:  training_data_augmented.json, synthetic_samples_only.json, bad_form_samples.json
Edit data/dataset_config.json (targets, jitter, seeds) to change what gets generated.
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.augment import AugmentConfig, augment_dataset
from src.bad_form import BadFormConfig, generate_bad_form, generate_additional


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--config", default=os.path.join(ROOT, "data", "dataset_config.json"))
    ap.add_argument("--skip-bad-form", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    real_path = os.path.join(a.data_dir, "training_data_real.json")
    if not os.path.exists(real_path):
        sys.exit(f"❌ {real_path} missing — run scripts/fetch_data.py first")
    rows = json.load(open(real_path))
    rows = [r for r in rows if not r.get("synthetic")]
    print(f"📂 {len(rows)} real rows")

    new = []
    common = cfg["augmentation"]["common"]
    for p in cfg["augmentation"]["per_pose"]:
        n, rep = augment_dataset(rows, AugmentConfig(
            poses=[p["pose"]], target_per_label=p["target_per_label"], max_multiplier=p["max_multiplier"],
            jitter_std=common["jitter_std"], mark_synthetic=common["mark_synthetic"], seed=p["seed"]))
        print(f"   {p['pose']:12s} +{len(n)} synthetic")
        new += n
    json.dump(new, open(os.path.join(a.data_dir, "synthetic_samples_only.json"), "w"))
    json.dump(rows + new, open(os.path.join(a.data_dir, "training_data_augmented.json"), "w"))
    print(f"💾 synthetic_samples_only.json ({len(new)}) + training_data_augmented.json ({len(rows) + len(new)})")

    if not a.skip_bad_form:
        b = cfg["bad_form"]
        out, rep = generate_bad_form(rows, BadFormConfig(per_label=b["per_label"], min_deg=b["min_deg"],
                                     max_deg=b["max_deg"], include_correct=b["include_correct"], seed=b["seed"]))
        json.dump(out, open(os.path.join(a.data_dir, "bad_form_samples.json"), "w"))
        print(f"💾 bad_form_samples.json ({len(out)})")

        extra = cfg.get("bad_form_additional")
        if extra:
            add, rep = generate_additional(rows, extra["extra_per_pose"], seed=extra["seed"])
            json.dump(add, open(os.path.join(a.data_dir, "bad_form_additional.json"), "w"))
            json.dump(out + add, open(os.path.join(a.data_dir, "bad_form_samples_v2.json"), "w"))
            print(f"💾 bad_form_additional.json ({len(add)}) + bad_form_samples_v2.json ({len(out) + len(add)})")


if __name__ == "__main__":
    main()
