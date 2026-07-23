"""
Usage:
    python3 calibrate_on_dataset.py --root "path/to/mst-e_data" --out mst_calibration.json
"""

import argparse
import csv
import os
import cv2

from skindetector import SkinToneDetectionPipeline
from calibratebias import BiasCalibrator


def build_csv_from_mst_e_metadata(root_dir: str, out_csv: str,
                                   exclude_masked: bool = True):

    meta_path = os.path.join(root_dir, "mst-e_image_details.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Expected metadata file not found at {meta_path}. "
            "Check --root points at the folder that directly contains "
            "'mst-e_image_details.csv' and the subject_* folders."
        )

    rows_out = []
    skipped_missing_file = 0
    skipped_masked = 0

    with open(meta_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if exclude_masked and row.get("mask", "0").strip() == "1":
                skipped_masked += 1
                continue

            img_path = os.path.join(root_dir, row["subject_name"], row["image_ID"])
            if not os.path.exists(img_path):
                skipped_missing_file += 1
                continue

            rows_out.append((img_path, row["MST"], row.get("lighting", ""), row.get("pose", "")))

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "mst_label", "lighting", "pose"])
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} rows to {out_csv} "
          f"(skipped {skipped_masked} masked, {skipped_missing_file} missing files)")


def run_dataset(csv_path: str):
    pipeline = SkinToneDetectionPipeline()  # defaults to sclera_then_grayworld

    predicted, true, lighting, skipped = [], [], [], []

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows):
        img_path = row["image_path"]
        true_label = int(row["mst_label"])

        img = cv2.imread(img_path)
        if img is None:
            skipped.append((img_path, "could not read file"))
            continue

        result = pipeline.run(img)
        if result is None:
            skipped.append((img_path, "no face/skin detected"))
            continue

        predicted.append(result.mst_index)
        true.append(true_label)
        lighting.append(row.get("lighting", ""))

        if (i + 1) % 25 == 0:
            print(f"  processed {i + 1}/{len(rows)} images...")

    print(f"\nUsable pairs: {len(predicted)}  |  skipped: {len(skipped)}")
    if skipped:
        print("First few skipped:")
        for path, reason in skipped[:10]:
            print(f"  {path}: {reason}")

    return predicted, true, lighting


def per_lighting_breakdown(predicted, true, lighting, calibrator=None):
    """Print exact-match and within-1-bin accuracy grouped by lighting
    condition -- directly answers 'is this consistent across lighting?'"""
    import numpy as np
    predicted = np.array(predicted, dtype = float)
    true = np.array(true, dtype = float)
    lighting = np.array(lighting)

    print(f"\n{'lighting':20s} {'n':>5s} {'raw_exact':>10s} {'raw_within1':>12s}"
          + ("  cal_exact  cal_within1" if calibrator else ""))
    for cond in sorted(set(lighting)):
        m = lighting == cond
        n = m.sum()
        if n == 0:
            continue
        raw_exact = np.mean(predicted[m] == true[m])
        raw_within1 = np.mean(np.abs(predicted[m] - true[m]) <= 1)
        line = f"{cond:20s} {n:5d} {raw_exact:10.2%} {raw_within1:12.2%}"
        if calibrator:
            corrected = np.array([calibrator.apply(p) for p in predicted[m]])
            cal_exact = np.mean(corrected == true[m])
            cal_within1 = np.mean(np.abs(corrected - true[m]) <= 1)
            line += f"  {cal_exact:9.2%}  {cal_within1:11.2%}"
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True,
                         help="Path to the mst-e_data folder (containing "
                              "mst-e_image_details.csv and subject_* folders)")
    parser.add_argument("--csv", type=str, default="labels.csv",
                         help="Where to write the generated image_path,mst_label CSV")
    parser.add_argument("--out", type=str, default="mst_calibration.json",
                         help="Where to save the fitted calibration curve")
    parser.add_argument("--val-split", type=float, default=0.2,
                         help="Fraction of data held out to report honest "
                              "before/after accuracy (not used for fitting)")
    parser.add_argument("--include-masked", action="store_true",
                         help="Include images where the subject is wearing a face mask")
    args = parser.parse_args()

    build_csv_from_mst_e_metadata(args.root, args.csv, exclude_masked=not args.include_masked)

    predicted, true, lighting = run_dataset(args.csv)
    if len(predicted) < 20:
        raise RuntimeError(
            f"Only {len(predicted)} usable (predicted, true) pairs -- "
            "too few to fit and validate a calibration curve reliably. "
            "Check the 'skipped' reasons printed above."
        )

    n_val = max(5, int(len(predicted) * args.val_split))
    fit_pred, fit_true = predicted[:-n_val], true[:-n_val]
    val_pred, val_true, val_lighting = predicted[-n_val:], true[-n_val:], lighting[-n_val:]

    cal = BiasCalibrator().fit(fit_pred, fit_true)

    print("\n--- Held-out validation (data NOT used to fit the curve) ---")
    print(cal.report(val_pred, val_true))

    print("\n--- Held-out validation, broken down by lighting condition ---")
    per_lighting_breakdown(val_pred, val_true, val_lighting, calibrator=cal)

    cal.save(args.out)
    print(f"\nSaved calibration to {args.out}")

    print(type(val_pred[0]), val_pred[:5])
    print(type(val_true[0]), val_true[:5])

if __name__ == "__main__":
    main()