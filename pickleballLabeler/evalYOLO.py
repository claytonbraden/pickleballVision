
#!/usr/bin/env python3
"""
Evaluate YOLOv8 on hand-labeled pickleball frames.

Expected multi-match layout:
    pickleballLabeler/
    ├── evalYolo.py
    ├── labels/
    │   ├── labels_Johns-Tardio.csv
    │   ├── labels_Sock-Hovenir.csv
    │   ├── labels_Waters-Bright.csv
    │   └── labels_Johns-Tardio_testSet.csv
    └── frames_out/
        ├── frames_out_Johns-Tardio/
        ├── frames_out_Sock-Hovenir/
        ├── frames_out_Waters-Bright/
        └── frames_out_Johns-Tardio_testSet/

Validation list format:
    Johns-Tardio/frame_000496_seg009_f0004665_t155.500.jpg
    Sock-Hovenir/frame_000812_seg006_f0008410_t140.167.jpg

Labels:
    ball     = positive frame with one labeled ball
    no_ball  = negative frame; every detection is a false positive

Frames without a label row are ignored.

Examples:
    # Evaluate all automatically discovered non-test datasets:
    python evalYolo.py --only-list val_frames.txt

    # Evaluate the held-out test set:
    python evalYolo.py --csv labels/labels_Johns-Tardio_testSet.csv \
        --frames frames_out/frames_out_Johns-Tardio_testSet \
        --model runs/detect/pickleball/v1-2_negativesAdded/weights/best.pt \
        --class-id 0 --imgsz 1280 --fixed-conf 0.25 --fixed-only \
        --primary ctr_r12 --out eval_test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- settings

BALL_CLASS = 32

MODES = {
    "iou0.3": ("iou", 0.3),
    "iou0.5": ("iou", 0.5),
    "center10px": ("dist", 10.0),
    "ctr_r12": ("distr", 12.0),
}

PRIMARY = "iou0.3"


# ---------------------------------------------------------------- 1. loading

def discover_sets(root, include_test=False):
    """
    Discover labels_<match>.csv and pair each with:
        frames_out/frames_out_<match>/

    Test datasets ending in _testSet are excluded by default.
    """

    labels_dir = root / "labels"
    frames_root = root / "frames_out"

    if not labels_dir.is_dir():
        raise SystemExit(f"Labels directory not found: {labels_dir}")

    if not frames_root.is_dir():
        raise SystemExit(f"Frames directory not found: {frames_root}")

    sets = []

    for csv_path in sorted(labels_dir.glob("labels_*.csv")):
        name = csv_path.stem.removeprefix("labels_")

        if not include_test and name.lower().endswith("_testset"):
            print(f"[skip] Excluding test dataset: {name}")
            continue

        frames_dir = frames_root / f"frames_out_{name}"

        if not frames_dir.is_dir():
            print(
                f"[warning] Missing frames directory for {name}: "
                f"{frames_dir}"
            )
            continue

        sets.append((name, csv_path, frames_dir))

    return sets


def load_validation_list(path):
    """
    Load validation list into a dictionary:

        {
            "Johns-Tardio": {"frame_....jpg", ...},
            "Sock-Hovenir": {"frame_....jpg", ...}
        }

    Each line must be:
        MatchName/filename.jpg

    Windows separators are supported.
    """

    path = Path(path)

    if not path.is_file():
        raise SystemExit(f"Validation list not found: {path}")

    validation_frames = {}

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        line = line.strip().replace("\\", "/")

        if not line or line.startswith("#"):
            continue

        if "/" not in line:
            print(f"[warning] Invalid validation entry: {line}")
            continue

        match_name, filename = line.split("/", 1)

        match_name = match_name.strip()
        filename = Path(filename).name

        if not match_name or not filename:
            print(f"[warning] Invalid validation entry: {line}")
            continue

        validation_frames.setdefault(match_name, set()).add(filename)

    return validation_frames


def read_labels_csv(csv_path):
    """Read a labeled CSV, supporting header and headerless formats."""

    df = pd.read_csv(csv_path)

    required = {"frame_file", "label", "x1", "y1", "x2", "y2"}

    if not required.issubset(df.columns):
        df = pd.read_csv(
            csv_path,
            header=None,
            names=[
                "frame_file",
                "timestamp_sec",
                "label",
                "x1",
                "y1",
                "x2",
                "y2",
                "cx",
                "cy",
                "box_size",
            ],
        )

    if "timestamp_sec" not in df.columns:
        df["timestamp_sec"] = np.nan

    if "box_size" not in df.columns:
        df["box_size"] = np.nan

    return df


def find_frame_path(folder, frame_file):
    """Find a frame using its CSV filename, including nested paths."""

    raw_path = Path(str(frame_file))

    candidates = [
        folder / raw_path,
        folder / raw_path.name,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def is_validation_frame(match_name, frame_file, only):
    """Check whether a frame is in the validation list."""

    if only is None:
        return True

    # New format: dictionary keyed by match name.
    if isinstance(only, dict):
        allowed = only.get(match_name, set())
        return Path(str(frame_file)).name in allowed

    # Backward compatibility with a flat set of names.
    normalized = str(frame_file).replace("\\", "/")

    valid_names = {
        normalized,
        Path(normalized).name,
        f"{match_name}/{Path(normalized).name}",
    }

    return bool(valid_names.intersection(only))


def load_gt(sets, only=None):
    """
    Read labeled datasets and return (recs, negs).

    recs = positive ball frames.
    negs = no_ball frames.

    `only` can be the dictionary returned by load_validation_list().
    """

    recs = []
    negs = []

    for name, csv_path, folder in sets:
        df = read_labels_csv(csv_path)

        df["label"] = (
            df["label"].astype(str).str.strip().str.lower()
        )

        df["frame_file"] = df["frame_file"].astype(str)

        balls = df[df["label"] == "ball"].drop_duplicates(
            "frame_file"
        )

        nob = df[df["label"] == "no_ball"].drop_duplicates(
            "frame_file"
        )

        # A frame labeled ball is never also treated as negative.
        nob = nob[
            ~nob["frame_file"].isin(balls["frame_file"])
        ]

        missing = 0
        n_pos = 0
        n_neg = 0

        for r in balls.itertuples():
            if not is_validation_frame(name, r.frame_file, only):
                continue

            frame_path = find_frame_path(folder, r.frame_file)

            if frame_path is None:
                missing += 1
                continue

            coords = [
                pd.to_numeric(getattr(r, col), errors="coerce")
                for col in ("x1", "y1", "x2", "y2")
            ]

            if not np.all(np.isfinite(coords)):
                print(
                    f"[warning] Invalid bounding box: "
                    f"{name}/{r.frame_file}"
                )
                continue

            timestamp = pd.to_numeric(
                r.timestamp_sec,
                errors="coerce",
            )

            box_size = pd.to_numeric(
                r.box_size,
                errors="coerce",
            )

            if pd.isna(box_size):
                box_size = max(
                    coords[2] - coords[0],
                    coords[3] - coords[1],
                )

            recs.append({
                "name": name,
                "frame_file": r.frame_file,
                "path": str(frame_path),
                "gt": np.array(coords, dtype=float),
                "box_size": float(box_size),
                "t": float(timestamp) if pd.notna(timestamp) else np.nan,
            })

            n_pos += 1

        for r in nob.itertuples():
            if not is_validation_frame(name, r.frame_file, only):
                continue

            frame_path = find_frame_path(folder, r.frame_file)

            if frame_path is None:
                missing += 1
                continue

            negs.append({
                "name": name,
                "frame_file": r.frame_file,
                "path": str(frame_path),
                "gt": None,
            })

            n_neg += 1

        print(
            f"{name}: {n_pos} positive frames, "
            f"{n_neg} no_ball frames"
            + (f" ({missing} files missing)" if missing else "")
        )

    return recs, negs


# ---------------------------------------------------------------- 2. detection

def run_detection(recs, args):
    """Run YOLO detection and store boxes in each record's dets field."""

    if not recs:
        return

    from ultralytics import YOLO
    import torch

    device = args.device or (
        0 if torch.cuda.is_available() else "cpu"
    )

    model = YOLO(args.model)

    half = device != "cpu"
    classes = None if args.class_id < 0 else [args.class_id]

    n = len(recs)

    for i in range(0, n, args.batch):
        chunk = recs[i:i + args.batch]

        results = model.predict(
            [r["path"] for r in chunk],
            imgsz=args.imgsz,
            conf=args.min_conf,
            iou=0.7,
            classes=classes,
            batch=args.batch,
            device=device,
            half=half,
            max_det=100,
            verbose=False,
        )

        for r, res in zip(chunk, results):
            boxes = res.boxes

            if len(boxes):
                detections = np.concatenate(
                    [
                        boxes.xyxy.cpu().numpy(),
                        boxes.conf.cpu().numpy()[:, None],
                    ],
                    axis=1,
                )
            else:
                detections = np.zeros((0, 5))

            detections = detections[
                np.argsort(-detections[:, 4])
            ]

            r["dets"] = detections

        print(
            f"\rdetected {min(i + args.batch, n)}/{n}",
            end="",
            flush=True,
        )

    print()


# ---------------------------------------------------------------- 3. matching

def iou_xyxy(a, b):
    """Calculate intersection over union for two xyxy boxes."""

    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    inter = ix * iy

    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )

    return inter / union if union > 0 else 0.0


def annotate_matches(recs):
    """Calculate IoU, center distance, and matching status."""

    for r in recs:
        detections = r["dets"]
        gt = r["gt"]

        r["conf"] = detections[:, 4]

        if len(detections) == 0:
            r["iou"] = np.zeros(0)
            r["dist"] = np.zeros(0)
        else:
            r["iou"] = np.array([
                iou_xyxy(d[:4], gt)
                for d in detections
            ])

            gcx = (gt[0] + gt[2]) / 2
            gcy = (gt[1] + gt[3]) / 2

            r["dist"] = np.hypot(
                (detections[:, 0] + detections[:, 2]) / 2 - gcx,
                (detections[:, 1] + detections[:, 3]) / 2 - gcy,
            )

        radius = max(
            gt[2] - gt[0],
            gt[3] - gt[1],
        ) / 2

        r["match"] = {}

        for mode, (kind, threshold) in MODES.items():
            if kind == "iou":
                r["match"][mode] = r["iou"] >= threshold

            elif kind == "dist":
                r["match"][mode] = r["dist"] <= threshold

            else:
                r["match"][mode] = (
                    r["dist"] <= max(threshold, radius)
                )


def annotate_negs(negs):
    """For negative frames, every detection is a false positive."""

    for r in negs:
        r["conf"] = r["dets"][:, 4]


# ---------------------------------------------------------------- 4. metrics

def evaluate(recs, mode, T):
    """Calculate positive-frame TP, FP, FN, precision, recall, and F1."""

    tp = 0
    fp = 0
    fp_imgs = 0

    tp_conf = []
    fp_conf = []
    errors = []
    ious = []

    for r in recs:
        keep = r["conf"] >= T

        matches = r["match"][mode][keep]
        confidences = r["conf"][keep]

        if matches.any():
            tp += 1

            k = int(np.argmax(matches))

            tp_conf.append(confidences[k])
            errors.append(r["dist"][keep][k])
            ious.append(r["iou"][keep][k])

        n_fp = int((~matches).sum())

        fp += n_fp
        fp_imgs += n_fp > 0

        fp_conf.extend(confidences[~matches])

    n = len(recs)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n if n else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "n_images": n,
        "conf_thr": T,
        "TP": tp,
        "FN": n - tp,
        "FP": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": 1 - recall if n else 0.0,
        "fp_per_image": fp / n if n else 0.0,
        "frac_images_with_fp": fp_imgs / n if n else 0.0,
        "mean_conf_tp": float(np.mean(tp_conf)) if tp_conf else np.nan,
        "mean_conf_fp": float(np.mean(fp_conf)) if fp_conf else np.nan,
        "mean_center_err_px": float(np.mean(errors)) if errors else np.nan,
        "mean_iou_tp": float(np.mean(ious)) if ious else np.nan,
    }


def evaluate_negs(negs, T):
    """Score no_ball frames. Every kept detection is a false positive."""

    kept = [
        r["conf"][r["conf"] >= T]
        for r in negs
    ]

    fp = int(sum(len(k) for k in kept))
    fp_imgs = int(sum(len(k) > 0 for k in kept))

    n = len(negs)

    all_conf = (
        np.concatenate(kept)
        if kept
        else np.zeros(0)
    )

    return {
        "n_images": n,
        "conf_thr": T,
        "FP": fp,
        "fp_per_image": fp / n if n else 0.0,
        "frac_images_with_fp": fp_imgs / n if n else 0.0,
        "mean_conf_fp": (
            float(all_conf.mean()) if len(all_conf) else np.nan
        ),
    }


def pr_curve(recs, mode):
    """Calculate precision-recall curve and average precision."""

    rows = []

    for r in recs:
        matches = r["match"][mode]
        first = int(np.argmax(matches)) if matches.any() else -1

        for i, confidence in enumerate(r["conf"]):
            if matches[i] and i != first:
                continue

            rows.append((confidence, i == first))

    rows.sort(key=lambda x: -x[0])

    if not rows or not recs:
        return 0.0, np.array([]), np.array([])

    tp = np.cumsum([row[1] for row in rows])

    precision = tp / np.arange(1, len(rows) + 1)
    recall = tp / len(recs)

    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[1], precision, [0]])

    mpre = np.maximum.accumulate(mpre[::-1])[::-1]

    idx = np.where(mrec[1:] != mrec[:-1])[0]

    ap = float(
        np.sum(
            (mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]
        )
    )

    return ap, precision, recall


def best_f1_threshold(recs, mode):
    """Find confidence threshold with highest positive-frame F1."""

    best = (0.0, 0.25)

    for threshold in np.round(np.arange(0.01, 0.96, 0.01), 2):
        f1 = evaluate(recs, mode, threshold)["f1"]

        if f1 > best[0]:
            best = (f1, float(threshold))

    return best[1]


# ---------------------------------------------------------------- 5. main

def main():
    global PRIMARY

    parser = argparse.ArgumentParser()

    parser.add_argument("--root", default=".")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--only-list", default=None)
    parser.add_argument("--include-test", action="store_true")

    parser.add_argument("--model", default="yolov8x.pt")
    parser.add_argument("--class-id", type=int, default=BALL_CLASS)

    parser.add_argument(
        "--primary",
        default=PRIMARY,
        choices=list(MODES),
    )

    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-conf", type=float, default=0.001)
    parser.add_argument("--fixed-conf", type=float, default=0.25)

    # When enabled, only the fixed threshold is reported.
    # This prevents selecting a threshold based on held-out test data.
    parser.add_argument("--fixed-only", action="store_true")

    parser.add_argument("--out", default="yolo_evaluation_out")

    args = parser.parse_args()

    PRIMARY = args.primary

    root = Path(args.root).resolve()
    out = Path(args.out).resolve()

    out.mkdir(parents=True, exist_ok=True)

    # ---- discover datasets ----

    if args.csv:
        if not args.frames:
            raise SystemExit("--csv requires --frames")

        csv_path = Path(args.csv).resolve()
        name = (
            args.name
            or csv_path.stem.removeprefix("labels_")
        )

        sets = [
            (name, csv_path, Path(args.frames).resolve())
        ]

    else:
        sets = discover_sets(
            root,
            include_test=args.include_test,
        )

        if not sets:
            raise SystemExit(
                f"No labeled datasets found under {root}. "
                "Check labels/ and frames_out/."
            )

    # ---- validation-list filtering ----

    only = None

    if args.only_list:
        only = load_validation_list(args.only_list)

        print(
            f"Restricting evaluation to "
            f"{sum(len(v) for v in only.values())} listed frames "
            f"across {len(only)} matches."
        )

    # ---- load ground truth ----

    recs, negs = load_gt(sets, only)

    if not recs:
        raise SystemExit(
            "No positive labeled frames found. "
            "Check CSV filenames, frame paths, and validation-list entries."
        )

    print(f"\nPositive frames: {len(recs)}")
    print(f"Negative frames: {len(negs)}")

    # ---- detection ----

    run_detection(recs + negs, args)

    annotate_matches(recs)
    annotate_negs(negs)

    # ---- group frames ----

    groups = {"ALL": recs}

    for r in recs:
        groups.setdefault(r["name"], [])

    for name in list(groups):
        if name != "ALL":
            groups[name] = [
                r for r in recs
                if r["name"] == name
            ]

    # ---- confidence thresholds ----

    fixed_threshold = args.fixed_conf

    if args.fixed_only:
        best_thresholds = {
            mode: fixed_threshold
            for mode in MODES
        }
        print(
            "\n[fixed-only] Using only the supplied confidence threshold. "
            "No best-F1 threshold will be selected from this dataset."
        )
    else:
        best_thresholds = {
            mode: best_f1_threshold(recs, mode)
            for mode in MODES
        }

    best_primary = best_thresholds[PRIMARY]

    # ---- per-image and detection tables ----

    img_rows = []
    det_rows = []

    threshold_pairs = [
        (fixed_threshold, f"@{fixed_threshold}")
    ]

    if not args.fixed_only:
        threshold_pairs.append(
            (best_primary, f"@best{best_primary}")
        )

    for r in recs:
        row = {
            "name": r["name"],
            "frame_file": r["frame_file"],
            "box_size": r["box_size"],
            "gt_x1": r["gt"][0],
            "gt_y1": r["gt"][1],
            "gt_x2": r["gt"][2],
            "gt_y2": r["gt"][3],
            "n_dets_total": len(r["conf"]),
            "top_conf": (
                r["conf"][0] if len(r["conf"]) else 0.0
            ),
        }

        for threshold, tag in threshold_pairs:
            keep = r["conf"] >= threshold
            matches = r["match"][PRIMARY][keep]
            confidences = r["conf"][keep]

            row[f"detected_{tag}"] = bool(matches.any())
            row[f"n_false_{tag}"] = int((~matches).sum())

            row[f"match_conf_{tag}"] = (
                confidences[int(np.argmax(matches))]
                if matches.any() else np.nan
            )

            row[f"center_err_px_{tag}"] = (
                r["dist"][keep][int(np.argmax(matches))]
                if matches.any() else np.nan
            )

        img_rows.append(row)

        for i, detection in enumerate(r["dets"]):
            det_rows.append({
                "name": r["name"],
                "frame_file": r["frame_file"],
                "negative": False,
                "x1": detection[0],
                "y1": detection[1],
                "x2": detection[2],
                "y2": detection[3],
                "conf": detection[4],
                "iou_with_gt": r["iou"][i],
                "center_dist_px": r["dist"][i],
            })

    for r in negs:
        for detection in r["dets"]:
            det_rows.append({
                "name": r["name"],
                "frame_file": r["frame_file"],
                "negative": True,
                "x1": detection[0],
                "y1": detection[1],
                "x2": detection[2],
                "y2": detection[3],
                "conf": detection[4],
                "iou_with_gt": np.nan,
                "center_dist_px": np.nan,
            })

    pd.DataFrame(img_rows).to_csv(
        out / "per_image.csv",
        index=False,
    )

    pd.DataFrame(det_rows).to_csv(
        out / "all_detections.csv",
        index=False,
    )

    # ---- summary table ----

    summary_rows = []

    for group_name, group_recs in groups.items():
        for mode in MODES:
            ap_value, _, _ = pr_curve(group_recs, mode)

            thresholds = [
                (fixed_threshold, "fixed")
            ]

            if not args.fixed_only:
                thresholds.append(
                    (best_thresholds[mode], "best_f1")
                )

            for threshold, tag in thresholds:
                result = evaluate(
                    group_recs,
                    mode,
                    threshold,
                )

                result.update({
                    "group": group_name,
                    "match_mode": mode,
                    "thr_type": tag,
                    "AP": ap_value,
                })

                summary_rows.append(result)

    columns = [
        "group", "match_mode", "thr_type", "conf_thr",
        "n_images", "TP", "FN", "FP",
        "precision", "recall", "f1", "miss_rate",
        "fp_per_image", "frac_images_with_fp",
        "mean_conf_tp", "mean_conf_fp",
        "mean_center_err_px", "mean_iou_tp", "AP",
    ]

    summary_df = pd.DataFrame(summary_rows)[columns]

    summary_df.to_csv(
        out / "summary.csv",
        index=False,
    )

    # ---- negative-frame summary ----

    negative_df = None

    if negs:
        thresholds = {
            round(float(fixed_threshold), 3),
            0.10, 0.25, 0.50, 0.75,
        }

        if not args.fixed_only:
            thresholds.add(round(float(best_primary), 3))

        negative_rows = []

        negative_groups = ["ALL"] + sorted({
            r["name"] for r in negs
        })

        for group_name in negative_groups:
            group_negs = (
                negs
                if group_name == "ALL"
                else [
                    r for r in negs
                    if r["name"] == group_name
                ]
            )

            for threshold in sorted(thresholds):
                result = evaluate_negs(
                    group_negs,
                    threshold,
                )

                result["group"] = group_name
                negative_rows.append(result)

        negative_df = pd.DataFrame(negative_rows)[[
            "group", "conf_thr", "n_images", "FP",
            "fp_per_image", "frac_images_with_fp",
            "mean_conf_fp",
        ]]

        negative_df.to_csv(
            out / "neg_summary.csv",
            index=False,
        )

    # ---- recall by ball size ----

    size_df = pd.DataFrame([
        {
            "box_size": r["box_size"],
            "hit": bool(
                (
                    (r["conf"] >= fixed_threshold)
                    & r["match"][PRIMARY]
                ).any()
            ),
        }
        for r in recs
    ])

    bysize = (
        size_df.groupby("box_size")["hit"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "recall"})
    )

    bysize.to_csv(
        out / "recall_by_box_size.csv"
    )

    # ---- plots ----

    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))

    for mode in MODES:
        ap_value, precision, recall = pr_curve(recs, mode)

        ax.plot(
            recall,
            precision,
            label=f"{mode} (AP={ap_value:.3f})",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR curve (all selected matches)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=150)
    plt.close(fig)

    thresholds = np.round(
        np.arange(0.01, 0.96, 0.01),
        2,
    )

    evaluation_results = [
        evaluate(recs, PRIMARY, threshold)
        for threshold in thresholds
    ]

    fig, ax = plt.subplots(figsize=(6, 5))

    for key in ("precision", "recall", "f1"):
        ax.plot(
            thresholds,
            [result[key] for result in evaluation_results],
            label=key,
        )

    if not args.fixed_only:
        ax.axvline(
            best_primary,
            linestyle="--",
            color="gray",
            label=f"best F1 @ {best_primary}",
        )

    ax.axvline(
        fixed_threshold,
        linestyle=":",
        color="black",
        label=f"fixed @ {fixed_threshold}",
    )

    ax.set_xlabel("Confidence threshold")
    ax.set_title(f"Metrics vs threshold ({PRIMARY})")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out / "metrics_vs_conf.png", dpi=150)
    plt.close(fig)

    # ---- terminal summary ----

    pd.set_option("display.width", 200)

    display_df = summary_df[
        summary_df.match_mode == PRIMARY
    ][[
        "group", "thr_type", "conf_thr",
        "precision", "recall", "f1",
        "fp_per_image", "mean_conf_tp",
        "mean_conf_fp", "mean_center_err_px", "AP",
    ]]

    print(f"\n=== Summary (match mode: {PRIMARY}) ===")
    print(display_df.round(3).to_string(index=False))

    print(f"\nRecall by ball box size @{fixed_threshold:.2f}:")
    print(bysize.round(3).to_string())

    if negative_df is not None:
        print(
            f"\n=== no_ball frames ({len(negs)}): "
            "every detection is a false positive ==="
        )

        print(
            negative_df[negative_df.group == "ALL"]
            .drop(columns="group")
            .round(3)
            .to_string(index=False)
        )

        thresholds_to_report = [fixed_threshold]

        if not args.fixed_only:
            thresholds_to_report.append(best_primary)

        for threshold in thresholds_to_report:
            positive = evaluate(
                recs,
                PRIMARY,
                threshold,
            )

            negative = evaluate_negs(
                negs,
                threshold,
            )

            total = (
                positive["TP"]
                + positive["FP"]
                + negative["FP"]
            )

            combined_precision = (
                positive["TP"] / total
                if total else 0.0
            )

            print(
                f"precision @{threshold} including no_ball "
                f"false positives: {combined_precision:.3f} "
                f"(positive-only: {positive['precision']:.3f})"
            )

    print(f"\nAll files written to {out.resolve()}")


if __name__ == "__main__":
    main()
