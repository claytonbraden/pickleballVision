#!/usr/bin/env python3
"""
Baseline evaluation of pretrained COCO YOLOv8 ('sports ball', class 32) on hand-labeled
pickleball frames.

HOW THE SCRIPT WORKS (big picture)
    1. LOAD     read the labeled CSVs -> one "record" (a Python dict) per labeled frame, this is the ground truth box and associated metadata
    2. DETECT   run YOLOv8 on every labeled frame, keep all 'sports ball' boxes it finds
    3. MATCH    for each frame, compare YOLO's boxes to "ground truth" hand-drawn box. If some overlap, okay,
    4. SCORE    count hits / misses / false boxes -> precision, recall, F1, AP, etc.
    5. SAVE     write CSV tables and plots to an output folder

Layout expected under --root (run from pickleballLabeler/):
    labels_<match>.csv        frame_file,timestamp_sec,label,x1,y1,x2,y2,cx,cy,box_size
    frames_out_<match>/       the jpg frames for that match

Every labeled frame contains exactly one ball. Frames without a label row were skipped
during labeling (ball not visible / too hard), so they are NOT treated as negatives.
"False positives" here = detections that do not match the labeled ball in a labeled frame.

Usage:
    pip install ultralytics pandas matplotlib
    python evalYolo.py --root . --model yolov8x.pt --imgsz 1920
Outputs go to ./yolo_baseline_out/
"""
import argparse            # reads command-line options like --model and --imgsz
from pathlib import Path   # Path objects make folder/file handling easy (see load_gt)

import numpy as np         # math and array operations
import pandas as pd        # data (csv) tables and summary statistics

# ---------------------------------------------------------------- settings
# COCO is the dataset the pretrained YOLO was trained on; class id 32 means "sports ball".
BALL_CLASS = 32

# The ways we decide "this YOLO box found your ball". Each entry is
#   name: (kind, threshold)
#   "iou"  -> boxes must overlap enough. IoU = overlap area / combined area (0 = none, 1 = identical).
#   "dist" -> the box CENTERS must be within this many pixels.
# IoU is harsh for tiny 12 px balls (being off by 3 px ruins it), so report several.
MODES = {"iou0.3": ("iou", 0.3), "iou0.5": ("iou", 0.5), "center10px": ("dist", 10.0)}

# Which matching rule is used for the headline numbers, plots and per_image.csv.
PRIMARY = "iou0.3"


# ---------------------------------------------------------------- 1. loading
def load_gt(root: Path):
    """Read every labels_<match>.csv under `root` and return a list of records.
b
    "gt" = ground truth = boxes labeled by hand
    `root` is a Path object (from pathlib): a folder location that supports
    handy operations such as root.glob(...) and root / "name" (joins paths).
    Each record is a dict: match name, frame file name, full image path, your box, etc.
    """
    recs = []

    # root.glob("labels_*.csv") finds every file in the folder whose name starts with
    # "labels_" and ends in ".csv" ("*" is a wildcard). sorted() keeps a stable order.
    for csv in sorted(root.glob("labels_*.csv")):
        # csv.stem = file name without ".csv", e.g. "labels_Sock-Hovenir".
        # Slicing off the first len("labels_") characters leaves the match name "Sock-Hovenir".
        name = csv.stem[len("labels_"):]

        # The frames for that match live in frames_out_<match>/ next to the CSV.
        # The "/" operator on a Path joins path pieces (works on Windows too).
        folder = root / f"frames_out_{name}"
        if not folder.is_dir():
            print(f"[skip] no folder {folder.name} for {csv.name}")
            continue

        df = pd.read_csv(csv)  # df = DataFrame, i.e. the CSV as a table
        if "frame_file" not in df.columns:  # no header row -> re-read and supply column names
            df = pd.read_csv(csv, header=None, names=[
                "frame_file", "timestamp_sec", "label", "x1", "y1", "x2", "y2",
                "cx", "cy", "box_size"])

        # Keep only rows labeled "ball" (case-insensitive) and at most one row per frame.
        df = df[df["label"].astype(str).str.lower() == "ball"]
        df = df.drop_duplicates("frame_file")

        missing = 0  # count label rows whose image file isn't on disk
        for r in df.itertuples():  # itertuples gives each CSV row as r.frame_file, r.x1, ...
            p = folder / r.frame_file  # full path to this frame's image
            if not p.exists():
                missing += 1
                continue
            recs.append(dict(name=name, frame_file=r.frame_file, path=str(p),
                             # gt = your box as [x1, y1, x2, y2] (top-left and bottom-right corners)
                             gt=np.array([r.x1, r.y1, r.x2, r.y2], float),
                             box_size=float(r.box_size), t=float(r.timestamp_sec)))
        print(f"{name}: {len(df) - missing} labeled frames" +
              (f" ({missing} files missing)" if missing else ""))
    return recs


# ---------------------------------------------------------------- 2. detection
# 2.1 Run YOLOv8 detection on labeled frames and store the results in each record's "dets" field.
def run_detection(recs, args):
    """Run YOLOv8 on every labeled frame and store its boxes in rec["dets"].

    Each detection row is [x1, y1, x2, y2, confidence], sorted best-confidence first.
    We keep even very low-confidence boxes (min_conf=0.001) so we can try different
    confidence thresholds later without re-running the model.
    """
    from ultralytics import YOLO   # imported here so loading labels works without YOLO installed
    import torch

    # Use the NVIDIA GPU (device 0) if available, otherwise fall back to CPU.
    device = args.device or (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)       # downloads the pretrained weights the first time
    half = device != "cpu"         # half precision (fp16) is faster on a GPU
    n = len(recs)

    # Process images in batches of args.batch to use the GPU efficiently.
    for i in range(0, n, args.batch):
        chunk = recs[i:i + args.batch]
        results = model.predict([r["path"] for r in chunk],
                                imgsz=args.imgsz,      # resize so the long side = this many px
                                conf=args.min_conf,    # drop boxes below this confidence
                                iou=0.7,               # NMS: merge duplicate boxes overlapping > 0.7
                                classes=[BALL_CLASS],  # only report "sports ball"
                                device=device, half=half,
                                max_det=100, verbose=False)
        # results holds one result per input image, in the same order as `chunk`.
        for r, res in zip(chunk, results):
            b = res.boxes
            # Stack boxes (N x 4) and confidences (N x 1) into one N x 5 array.
            # If YOLO found nothing, use an empty 0 x 5 array.
            d = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1) \
                if len(b) else np.zeros((0, 5))
            d = d[np.argsort(-d[:, 4])]   # sort so the most confident box is first
            r["dets"] = d
        print(f"\rdetected {min(i + args.batch, n)}/{n}", end="", flush=True)  # progress counter
    print()


# ---------------------------------------------------------------- 3. matching
# 3.1 IoU and distance calculations for matching detections to ground truth
#IoU (Intersection over Union) calculation for two bounding boxes (ground truth vs detection)
def iou_xyxy(a, b):
    """Intersection-over-Union of two boxes in [x1, y1, x2, y2] form.
    = (area where they overlap) / (area covered by either). 0 = no overlap, 1 = identical."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))   # overlap width  (0 if they don't touch)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))   # overlap height
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

# 3.2 Annotate each detection with its IoU and distance to the ground truth, and determine matches
def annotate_matches(recs):
    """For every detection in every frame, measure how close it is to your labeled ball,
    then decide hit/miss under each rule in MODES. Results are stored on the record:
        r["conf"]  confidences of the detections (best first)
        r["iou"]   IoU of each detection with your box
        r["dist"]  center-to-center distance in px of each detection from your box
        r["match"] {mode_name: boolean array, True where a detection counts as the ball}
    """
    for r in recs:
        d, gt = r["dets"], r["gt"]
        r["conf"] = d[:, 4]                      # last column of dets is the confidence
        if len(d) == 0:                          # YOLO found nothing in this frame
            r["iou"] = r["dist"] = np.zeros(0)
        else:
            r["iou"] = np.array([iou_xyxy(x[:4], gt) for x in d])
            gcx, gcy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2          # center of your box
            # Euclidean distance between each detection's center and your box's center
            r["dist"] = np.hypot((d[:, 0] + d[:, 2]) / 2 - gcx, (d[:, 1] + d[:, 3]) / 2 - gcy)
        r["match"] = {}
        for m, (kind, thr) in MODES.items():
            # Hit if IoU is high enough ("iou" modes) or center is close enough ("dist" mode).
            r["match"][m] = (r["iou"] >= thr) if kind == "iou" else (r["dist"] <= thr)


# ---------------------------------------------------------------- 4. metrics
def evaluate(recs, mode, T):
    """Score a set of frames using match rule `mode` and confidence threshold `T`
    (detections below T are ignored, as if the detector never reported them).

    Counting rules (one ball per frame):
        TP (true positive)  frame where some kept detection matches your ball
        FN (false negative) frame where none does -> the ball was missed
        FP (false positive) every kept detection that does NOT match your ball
    """
    tp = fp = fp_imgs = 0
    tp_conf, fp_conf, errs, ious = [], [], [], []   # collected to average at the end
    for r in recs:
        keep = r["conf"] >= T                        # which detections survive the threshold
        m, c = r["match"][mode][keep], r["conf"][keep]
        if m.any():                                  # at least one kept box hit the ball
            tp += 1
            k = int(np.argmax(m))                    # dets are sorted by conf, so first True = best match
            tp_conf.append(c[k]); errs.append(r["dist"][keep][k]); ious.append(r["iou"][keep][k])
        n_fp = int((~m).sum())                       # boxes that did NOT hit the ball (~ flips True/False)
        # (extra duplicate boxes sitting on the ball are not counted as false positives)
        fp += n_fp; fp_imgs += n_fp > 0
        fp_conf.extend(c[~m])
    n = len(recs)
    prec = tp / (tp + fp) if tp + fp else 0.0   # of everything detected, how much was right
    rec = tp / n if n else 0.0                  # of all labeled balls, how many were found
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0   # single balanced score
    return dict(n_images=n, conf_thr=T, TP=tp, FN=n - tp, FP=fp, precision=prec, recall=rec,
                f1=f1, miss_rate=1 - rec,
                fp_per_image=fp / n if n else 0.0,              # avg false boxes per frame
                frac_images_with_fp=fp_imgs / n if n else 0.0,  # share of frames with any false box
                mean_conf_tp=float(np.mean(tp_conf)) if tp_conf else np.nan,   # confidence when right
                mean_conf_fp=float(np.mean(fp_conf)) if fp_conf else np.nan,   # confidence when wrong
                mean_center_err_px=float(np.mean(errs)) if errs else np.nan,   # how far off the hits are
                mean_iou_tp=float(np.mean(ious)) if ious else np.nan)


def pr_curve(recs, mode):
    """Build the precision-recall curve and AP (average precision) for match rule `mode`.

    Idea: pool every detection from every frame, sort by confidence (high -> low), and walk
    down the list. After each detection, precision = hits so far / detections so far, and
    recall = hits so far / total labeled balls. AP is the area under that curve.
    Returns (ap, precision_array, recall_array).
    """
    rows = []   # (confidence, is_hit) for every counted detection
    for r in recs:
        m = r["match"][mode]
        first = int(np.argmax(m)) if m.any() else -1   # index of the best hit in this frame, if any
        for i, c in enumerate(r["conf"]):
            if m[i] and i != first:
                continue                               # skip duplicate boxes on the same ball
            rows.append((c, i == first))
    rows.sort(key=lambda x: -x[0])                     # highest confidence first
    if not rows:
        return 0.0, np.array([]), np.array([])
    tp = np.cumsum([x[1] for x in rows])               # running count of hits
    prec = tp / np.arange(1, len(rows) + 1)            # running precision
    rec = tp / len(recs)                               # running recall
    # Standard AP calculation: make precision monotonically non-increasing, then integrate.
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, prec, rec


def best_f1_threshold(recs, mode):
    """Try confidence thresholds 0.01 ... 0.95 and return the one with the highest F1."""
    best = (0.0, 0.25)   # (best F1 so far, its threshold)
    for T in np.round(np.arange(0.01, 0.96, 0.01), 2):
        f1 = evaluate(recs, mode, T)["f1"]
        if f1 > best[0]:
            best = (f1, float(T))
    return best[1]


# ---------------------------------------------------------------- 5. main
def main():
    # ---- command-line options (all have defaults; override like: --imgsz 1280) ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")                 # folder holding labels_*.csv and frames_out_*
    ap.add_argument("--model", default="yolov8x.pt")       # model size: n, s, m, l, x (x = biggest/best)
    ap.add_argument("--imgsz", type=int, default=1920)     # inference resolution (big, since balls are tiny)
    ap.add_argument("--batch", type=int, default=8)        # images per GPU batch; lower if out of memory
    ap.add_argument("--device", default=None)              # force "cpu" or a GPU id; default = auto
    ap.add_argument("--min-conf", type=float, default=0.001)    # lowest confidence YOLO reports
    ap.add_argument("--fixed-conf", type=float, default=0.25)   # the "standard" threshold we report at
    ap.add_argument("--out", default="yolo_baseline_out")       # output folder name
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)   # turn the text paths into Path objects
    out.mkdir(exist_ok=True)                      # create the output folder if needed

    # ---- run the pipeline: load labels -> detect -> match ----
    recs = load_gt(root)
    if not recs:
        raise SystemExit("No labeled frames found - check --root.")
    run_detection(recs, args)
    annotate_matches(recs)

    # ---- group frames so we can score each match separately and all together ----
    groups = {"ALL": recs}
    for r in recs:
        groups.setdefault(r["name"], [])   # make an empty list for each match name
    for name in groups:
        if name != "ALL":
            groups[name] = [r for r in recs if r["name"] == name]

    # ---- per-image and per-detection tables ----
    # Best threshold for each matching rule, chosen on ALL data (so it's slightly optimistic).
    best_T = {m: best_f1_threshold(recs, m) for m in MODES}
    Tf, Tb = args.fixed_conf, best_T[PRIMARY]   # Tf = fixed threshold, Tb = best-F1 threshold
    img_rows, det_rows = [], []
    for r in recs:
        row = dict(name=r["name"], frame_file=r["frame_file"], box_size=r["box_size"],
                   gt_x1=r["gt"][0], gt_y1=r["gt"][1], gt_x2=r["gt"][2], gt_y2=r["gt"][3],
                   n_dets_total=len(r["conf"]),                          # boxes YOLO found at min conf
                   top_conf=r["conf"][0] if len(r["conf"]) else 0.0)     # its most confident box
        # Repeat the per-image stats at both the fixed and the best-F1 threshold.
        for T, tag in ((Tf, f"@{Tf}"), (Tb, f"@best{Tb}")):
            keep = r["conf"] >= T
            m = r["match"][PRIMARY][keep]
            row[f"detected_{tag}"] = bool(m.any())      # did YOLO find the ball?
            row[f"n_false_{tag}"] = int((~m).sum())     # how many false boxes in this frame
            row[f"match_conf_{tag}"] = r["conf"][keep][int(np.argmax(m))] if m.any() else np.nan
            row[f"center_err_px_{tag}"] = r["dist"][keep][int(np.argmax(m))] if m.any() else np.nan
        img_rows.append(row)
        # One row per individual detection (useful for inspecting false positives).
        for i, d in enumerate(r["dets"]):
            det_rows.append(dict(name=r["name"], frame_file=r["frame_file"], x1=d[0], y1=d[1],
                                 x2=d[2], y2=d[3], conf=d[4], iou_with_gt=r["iou"][i],
                                 center_dist_px=r["dist"][i]))
    pd.DataFrame(img_rows).to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(det_rows).to_csv(out / "all_detections.csv", index=False)

    # ---- summary table: every group x matching rule x threshold type ----
    summ = []
    for gname, g in groups.items():
        for m in MODES:
            ap_val, _, _ = pr_curve(g, m)
            for T, tag in ((Tf, "fixed"), (best_T[m], "best_f1")):
                s = evaluate(g, m, T)
                s.update(group=gname, match_mode=m, thr_type=tag, AP=ap_val)
                summ.append(s)
    cols = ["group", "match_mode", "thr_type", "conf_thr", "n_images", "TP", "FN", "FP",
            "precision", "recall", "f1", "miss_rate", "fp_per_image", "frac_images_with_fp",
            "mean_conf_tp", "mean_conf_fp", "mean_center_err_px", "mean_iou_tp", "AP"]
    sdf = pd.DataFrame(summ)[cols]
    sdf.to_csv(out / "summary.csv", index=False)

    # ---- recall broken down by labeled ball size (do small balls get missed more?) ----
    sz = pd.DataFrame([dict(box_size=r["box_size"],
                            hit=bool(((r["conf"] >= Tf) & r["match"][PRIMARY]).any()))
                       for r in recs])
    bysize = sz.groupby("box_size")["hit"].agg(["count", "mean"]).rename(columns={"mean": "recall"})
    bysize.to_csv(out / "recall_by_box_size.csv")

    # ---- plots ----
    import matplotlib
    matplotlib.use("Agg")            # draw to files only (no pop-up window)
    import matplotlib.pyplot as plt

    # Plot 1: precision-recall curve for each matching rule.
    fig, ax = plt.subplots(figsize=(6, 5))
    for m in MODES:
        a, p, rcl = pr_curve(recs, m)
        ax.plot(rcl, p, label=f"{m} (AP={a:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR curve (all matches)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "pr_curve.png", dpi=150); plt.close(fig)

    # Plot 2: precision / recall / F1 as the confidence threshold changes.
    Ts = np.round(np.arange(0.01, 0.96, 0.01), 2)
    ev = [evaluate(recs, PRIMARY, T) for T in Ts]
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in ("precision", "recall", "f1"):
        ax.plot(Ts, [e[k] for e in ev], label=k)
    ax.axvline(Tb, ls="--", c="gray", label=f"best F1 @ {Tb}")   # dashed line at best threshold
    ax.set_xlabel("Confidence threshold"); ax.set_title(f"Metrics vs threshold ({PRIMARY})")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "metrics_vs_conf.png", dpi=150); plt.close(fig)

    # ---- print a short summary to the terminal ----
    pd.set_option("display.width", 200)
    show = sdf[(sdf.match_mode == PRIMARY)][
        ["group", "thr_type", "conf_thr", "precision", "recall", "f1", "fp_per_image",
         "mean_conf_tp", "mean_conf_fp", "mean_center_err_px", "AP"]]
    print("\n=== Summary (match mode: %s) ===" % PRIMARY)
    print(show.round(3).to_string(index=False))
    print("\nRecall by ball box size @%.2f:\n%s" % (Tf, bysize.round(3).to_string()))
    print(f"\nAll files written to {out.resolve()}")


# Runs main() only when you execute this file directly (python evalYolo.py),
# not when it is imported from another script.
if __name__ == "__main__":
    main()