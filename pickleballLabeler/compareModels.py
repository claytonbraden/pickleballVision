
#!/usr/bin/env python3
"""
Compare multiple YOLO models on the same held-out validation frames.

Expected layout:
    pickleballLabeler/
    ├── evalYolo.py
    ├── compareModels.py
    ├── val_frames.txt
    ├── labels/
    │   ├── labels_Johns-Tardio.csv
    │   ├── labels_Sock-Hovenir.csv
    │   ├── labels_Waters-Bright.csv
    │   └── labels_Johns-Tardio_testSet.csv
    ├── frames_out/
    │   ├── frames_out_Johns-Tardio/
    │   ├── frames_out_Sock-Hovenir/
    │   ├── frames_out_Waters-Bright/
    │   └── frames_out_Johns-Tardio_testSet/
    └── runs/

The _testSet dataset is excluded from validation comparison.

Validation-list format:
    Johns-Tardio/frame_000496_seg009_f0004665_t155.500.jpg
    Sock-Hovenir/frame_000812_seg006_f0008410_t140.167.jpg

Runs every model on the same positive and no_ball validation frames.
Writes comparison.csv.
"""

import argparse
import copy
from pathlib import Path

import pandas as pd
import evalYOLO as ev


ROOT = Path(__file__).resolve().parent

VAL_FILE = ROOT / "val_frames.txt"
OUTPUT_FILE = ROOT / "comparison.csv"

FIXED_CONF = 0.25

# (model name, weights path, class ID, image size)
MODELS = [
    (
        "baseline",
        ROOT / "yolo_data_and_models" / "yolo_models" / "yolov8x.pt",
        32,
        1920,
    ),
        (
        "v1.0",
        ROOT / "runs" / "detect" / "models" / "v1.0" / "weights" / "best.pt",
        0,
        1920,
    ),
    (
        "v1.1",
        ROOT / "runs" / "detect" / "models" / "v1.1_adjustedParameters" / "weights" / "best.pt",
        0,
        1920,
    ),
    (
        "v1.2",
        ROOT / "runs" / "detect" / "models" / "v1.2_negativesAdded" / "weights" / "best.pt",
        0,
        1920,
    ),
]


def score_model(recs, negs, model_name):
    """Calculate positive and negative validation metrics."""

    results = []

    ap, _, _ = ev.pr_curve(
        recs,
        ev.PRIMARY,
    )

    best_threshold = ev.best_f1_threshold(
        recs,
        ev.PRIMARY,
    )

    thresholds = [
        ("fixed", FIXED_CONF),
        ("best_f1", best_threshold),
    ]

    for threshold_type, threshold in thresholds:
        positive = ev.evaluate(
            recs,
            ev.PRIMARY,
            threshold,
        )

        negative = ev.evaluate_negs(
            negs,
            threshold,
        )

        total_false_positives = (
            positive["FP"] + negative["FP"]
        )

        total_detections = (
            positive["TP"] + total_false_positives
        )

        overall_precision = (
            positive["TP"] / total_detections
            if total_detections else 0.0
        )

        row = {
            "model": model_name,
            "match_mode": ev.PRIMARY,
            "threshold_type": threshold_type,
            "confidence_threshold": threshold,

            "positive_images": positive["n_images"],
            "negative_images": negative["n_images"],

            "TP": positive["TP"],
            "FN": positive["FN"],

            "FP_positive_frames": positive["FP"],
            "FP_negative_frames": negative["FP"],
            "FP_total": total_false_positives,

            "precision_positive_only": positive["precision"],
            "precision_including_negatives": overall_precision,
            "recall": positive["recall"],
            "f1_positive_only": positive["f1"],

            "fp_per_positive_image": positive["fp_per_image"],
            "frac_positive_images_with_fp": (
                positive["frac_images_with_fp"]
            ),

            "fp_per_negative_image": negative["fp_per_image"],
            "frac_negative_images_with_fp": (
                negative["frac_images_with_fp"]
            ),

            "mean_conf_tp": positive["mean_conf_tp"],
            "mean_conf_fp_positive": positive["mean_conf_fp"],
            "mean_conf_fp_negative": negative["mean_conf_fp"],

            "mean_center_err_px": positive["mean_center_err_px"],
            "mean_iou_tp": positive["mean_iou_tp"],
            "AP": ap,
        }

        results.append(row)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare YOLO models on validation frames."
    )

    parser.add_argument(
        "--root",
        default=str(ROOT),
        help="Project root directory.",
    )

    parser.add_argument(
        "--val-file",
        default=str(VAL_FILE),
        help="Validation frame list.",
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT_FILE),
        help="Output comparison CSV.",
    )

    parser.add_argument(
        "--fixed-conf",
        type=float,
        default=FIXED_CONF,
        help="Fixed confidence threshold for comparison.",
    )

    parser.add_argument(
        "--primary",
        default=ev.PRIMARY,
        choices=list(ev.MODES),
        help="Primary matching mode.",
    )

    args = parser.parse_args()

    ev.PRIMARY = args.primary

    root = Path(args.root).resolve()
    val_file = Path(args.val_file).resolve()
    output_file = Path(args.output).resolve()

    # ---- load validation list ----

    val_frames = ev.load_validation_list(val_file)

    total_validation_frames = sum(
        len(frames)
        for frames in val_frames.values()
    )

    print(
        f"Validation list contains {total_validation_frames} frames "
        f"across {len(val_frames)} matches."
    )

    # ---- discover datasets ----

    # include_test=False is intentional.
    # The held-out test dataset must not be used for model comparison.
    sets = ev.discover_sets(
        root,
        include_test=False,
    )

    if not sets:
        raise SystemExit(
            f"No validation datasets found under {root}."
        )

    # Check that every match named in val_frames.txt has a matching
    # labels CSV and image directory.
    discovered_names = {
        name for name, csv_path, frames_dir in sets
    }

    missing_matches = (
        set(val_frames.keys()) - discovered_names
    )

    if missing_matches:
        raise SystemExit(
            "These matches appear in val_frames.txt but do not have "
            "a matching labels CSV and frames directory:\n"
            + "\n".join(sorted(missing_matches))
        )

    print("\nValidation datasets:")

    for name, csv_path, frames_dir in sets:
        if name in val_frames:
            print(f"  {name}")
            print(f"    CSV:    {csv_path}")
            print(f"    Frames: {frames_dir}")

    # ---- load validation ground truth ----

    base_recs, base_negs = ev.load_gt(
        sets,
        val_frames,
    )

    if not base_recs:
        raise SystemExit(
            "No positive validation frames were loaded. "
            "Check that val_frames.txt entries match the frame_file "
            "values in the corresponding CSV files."
        )

    if not base_negs:
        print(
            "\n[warning] No no_ball validation frames were loaded. "
            "Negative-frame false-positive metrics will be zero."
        )

    print()
    print(f"Loaded {len(base_recs)} positive frames")
    print(f"Loaded {len(base_negs)} no_ball frames")
    print()

    # ---- evaluate each model ----

    all_results = []

    for model_name, weights, class_id, imgsz in MODELS:
        weights = Path(weights)

        if not weights.is_file():
            print(f"[skip] Model weights not found: {weights}")
            continue

        print("=" * 70)
        print(f"Evaluating: {model_name}")
        print(f"Weights:    {weights}")
        print(f"Class ID:   {class_id}")
        print(f"Image size: {imgsz}")
        print("=" * 70)

        # Fresh records prevent one model's detections from affecting
        # the evaluation of another model.
        recs = copy.deepcopy(base_recs)
        negs = copy.deepcopy(base_negs)

        model_args = argparse.Namespace(
            model=str(weights),
            imgsz=imgsz,
            batch=8,
            device=None,
            min_conf=0.001,
            class_id=class_id,
        )

        # Run detection on both positive and negative validation frames.
        ev.run_detection(
            recs + negs,
            model_args,
        )

        ev.annotate_matches(recs)
        ev.annotate_negs(negs)

        model_results = score_model(
            recs,
            negs,
            model_name,
        )

        all_results.extend(model_results)

        print(f"Finished evaluating {model_name}")
        print()

    if not all_results:
        raise SystemExit(
            "No models were successfully evaluated. "
            "Check the weights paths in MODELS."
        )

    # ---- save comparison CSV ----

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.DataFrame(all_results)

    df.to_csv(
        output_file,
        index=False,
    )

    # ---- print compact comparison ----

    display_columns = [
        "model",
        "threshold_type",
        "confidence_threshold",
        "TP",
        "FN",
        "FP_positive_frames",
        "FP_negative_frames",
        "FP_total",
        "precision_including_negatives",
        "recall",
        "f1_positive_only",
        "AP",
    ]

    print("\n=== Model Comparison ===")

    print(
        df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
