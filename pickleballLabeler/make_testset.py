#!/usr/bin/env python3
"""
make_testset.py
===============
SUMMARY
-------
Converts a labeled, never-trained-on video (CSV + extracted frames) into a
test set in the same YOLO layout the other scripts use:

  yolo_testset/
    images/test    <- every frame labeled "ball" or "no_ball"
    labels/test    <- ball: "0 xc yc w h" (normalized); no_ball: EMPTY file
    data.yaml      <- lets Ultralytics' model.val() score it (val: images/test)

CSV rows are read by their `label` column:
  ball     -> positive; needs x1,y1,x2,y2
  no_ball  -> explicit negative (you pressed the no-ball key); coordinates blank
Anything else is skipped and counted. The timestamp_sec column is NOT needed
(timestamps are read from the frame filenames when required).

Frames with no CSV row at all are ignored by default: you never judged them.
Add --infer-negatives to also use unlabeled frames that are far from any
labeled ball (same rule as make_dataset.py), if you want more negatives.

Nothing is split: every frame here is test data. NEVER train on this folder,
and don't use it to pick thresholds or stop training; choose those on val.

Usage (run from the pickleballLabeler folder):
  python make_testset.py
  python make_testset.py --csv labels/labels_Johns-Tardio_testSet.csv ^
      --frames frames_out_Johns-Tardio_testSet --out yolo_testset
"""

import argparse
import csv
import re
import shutil
import statistics
from bisect import bisect_left
from pathlib import Path

from PIL import Image


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def frame_time(name):
    """Seconds from a frame filename, e.g. ..._t1.168.jpg -> 1.168"""
    return float(re.search(r"_t(\d+(?:\.\d+)?)\.\w+$", name).group(1))


def dist_to_nearest(t, sorted_times):
    if not sorted_times:
        return float("inf")
    i = bisect_left(sorted_times, t)
    near = []
    if i > 0:
        near.append(abs(t - sorted_times[i - 1]))
    if i < len(sorted_times):
        near.append(abs(t - sorted_times[i]))
    return min(near)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="labels/labels_Johns-Tardio_testSet.csv")
    ap.add_argument("--frames", default="frames_out/frames_out_Johns-Tardio_testSet")
    ap.add_argument("--out", default="yolo_data_and_models/yolo_testset")
    ap.add_argument("--infer-negatives", action="store_true",
                    help="also use frames with no CSV row that are far from any labeled ball")
    ap.add_argument("--neg-min-dist-sec", type=float, default=0.3,
                    help="only used with --infer-negatives")
    args = ap.parse_args()

    csv_path, frames_dir, out = Path(args.csv), Path(args.frames), Path(args.out)
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")
    if not frames_dir.is_dir():
        raise SystemExit(f"Frames folder not found: {frames_dir}")

    # fresh output every run
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    img_out, lbl_out = out / "images" / "test", out / "labels" / "test"
    img_out.mkdir(parents=True)
    lbl_out.mkdir(parents=True)

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    csv_names = {r["frame_file"] for r in rows}

    n_pos = n_neg = n_inferred = n_missing = n_unknown = 0
    ball_times, ball_sizes, img_size = [], [], None

    for row in rows:
        label = (row.get("label") or "").strip().lower()
        if label not in ("ball", "no_ball"):
            n_unknown += 1
            continue
        src = frames_dir / row["frame_file"]
        if not src.exists():
            print("missing:", src)
            n_missing += 1
            continue
        W, H = Image.open(src).size
        img_size = (W, H)

        if label == "no_ball":
            shutil.copy(src, img_out / src.name)
            (lbl_out / f"{src.stem}.txt").write_text("")          # empty = no ball
            n_neg += 1
            continue

        try:
            x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        except (TypeError, ValueError):
            print("ball row without coordinates, skipped:", row["frame_file"])
            n_unknown += 1
            continue
        xc = clamp(((x1 + x2) / 2) / W)
        yc = clamp(((y1 + y2) / 2) / H)
        w = clamp((x2 - x1) / W)
        h = clamp((y2 - y1) / H)
        shutil.copy(src, img_out / src.name)
        (lbl_out / f"{src.stem}.txt").write_text(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        n_pos += 1
        ball_times.append(frame_time(src.name))
        ball_sizes.append(max(x2 - x1, y2 - y1))

    if args.infer_negatives:
        ball_times.sort()
        for img in sorted(frames_dir.glob("frame_*.jpg")):
            if img.name in csv_names:
                continue                                           # you already judged it
            if dist_to_nearest(frame_time(img.name), ball_times) < args.neg_min_dist_sec - 1e-6:
                continue                                           # too close to a labeled ball
            shutil.copy(img, img_out / img.name)
            (lbl_out / f"{img.stem}.txt").write_text("")
            n_inferred += 1

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/test\n"          # placeholder; never train on this
        f"val: images/test\n"            # so model.val(data=...) scores the test set
        f"names:\n  0: ball\n"
    )

    print(f"ball (positives):        {n_pos}")
    print(f"no_ball (negatives):     {n_neg}")
    if args.infer_negatives:
        print(f"inferred negatives:      {n_inferred}")
    print(f"skipped (bad/unknown):   {n_unknown}   missing images: {n_missing}")
    if img_size:
        print(f"image size: {img_size[0]}x{img_size[1]}")
    if ball_sizes:
        print(f"ball box size (px): median {statistics.median(ball_sizes):.0f}, "
              f"min {min(ball_sizes):.0f}, max {max(ball_sizes):.0f}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
