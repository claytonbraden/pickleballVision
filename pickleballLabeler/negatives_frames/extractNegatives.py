#!/usr/bin/env python3
"""
extractNegatives.py
===================
SUMMARY
-------
Extracts likely ball-free frames from the dead time BETWEEN rallies
(NOT_IN_PLAY stretches) so they can be used as negative images, especially
for the val split.

How it decides where to sample:
  1. In-play intervals come from your annotations JSON (same cleaning logic
     as frameExtract.py) OR from a frames_out manifest.csv (it already stores
     segment_start / segment_end for every extracted frame). Use --manifest if
     you no longer have the annotations file for a video.
  2. Dead time = the video span covered by your labels (first to last labeled
     timestamp) minus the in-play intervals. Sampling stays inside the labeled
     span so negatives come from the same stretch of footage the model was
     labeled on.
  3. Each dead interval is shrunk by --margin-sec on both ends (annotation
     timestamps are hand-clicked, so the edges often still contain a live ball).
  4. Frames are sampled every --step-sec seconds inside what is left.
  5. Using the labels CSV, it computes the same train/val cut point as
     make_dataset.py and prints how many frames land in train, val, or the
     dropped buffer zone. Tune --step-sec until val has enough.

Output:
  <out-dir>/frame_<n>_neg<k>_f<frameidx>_t<seconds>.jpg
  The names end in _t<seconds>.jpg on purpose: make_dataset.py reads the
  timestamp from the filename to decide train vs val.
  Re-running clears old frame_*.jpg files in <out-dir> first.

IMPORTANT: dead time is NOT guaranteed ball-free (server bouncing the ball,
a ball rolling away, a neighboring court). Review the output before training.

Usage (one run per video):
  python extractNegatives.py --video Johns-Tardio.mp4 ^
      --labels labels_Johns-Tardio.csv ^
      --manifest frames_out_Johns-Tardio/manifest.csv ^
      --out-dir frames_neg_Johns-Tardio

  python extractNegatives.py --video Sock-Hovenir.mp4 ^
      --labels labels_Sock-Hovenir.csv ^
      --annotations annotations_Sock.json ^
      --out-dir frames_neg_Sock-Hovenir
"""

import argparse
import csv
import glob
import os
import sys

import cv2

# reuse the exact annotation parsing used for the original extraction
from pickleballLabeler.video_manipulation_scripts.video_timeStamp_app.frameExtract import load_and_clean_annotations, build_segments


def inplay_from_annotations(path, video_duration):
    segs = build_segments(load_and_clean_annotations(path))
    out = []
    for s in segs:
        end = s["end"] if s["end"] is not None else video_duration
        out.append((s["start"], end))
    return out


def inplay_from_manifest(path):
    seen = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            seen.add((float(r["segment_start"]), float(r["segment_end"])))
    return sorted(seen)


def dead_intervals(t_min, t_max, inplay):
    """Span [t_min, t_max] minus the in-play intervals."""
    dead, cursor = [], t_min
    for s, e in sorted(inplay):
        if s > cursor:
            dead.append((cursor, min(s, t_max)))
        cursor = max(cursor, e)
        if cursor >= t_max:
            break
    if cursor < t_max:
        dead.append((cursor, t_max))
    return [(a, b) for a, b in dead if b > a]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", required=True, help="labels CSV for this video")
    ap.add_argument("--annotations", help="annotations JSON (IN_PLAY / NOT_IN_PLAY)")
    ap.add_argument("--manifest", help="frames_out manifest.csv (alternative to --annotations)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--step-sec", type=float, default=0.25,
                    help="seconds between sampled frames (don't go much below 0.2: near-duplicates)")
    ap.add_argument("--margin-sec", type=float, default=1.0,
                    help="seconds trimmed from each end of every dead interval")
    ap.add_argument("--train-frac", type=float, default=0.80, help="must match make_dataset.py")
    ap.add_argument("--gap-sec", type=float, default=2.0, help="must match make_dataset.py")
    ap.add_argument("--jpg-quality", type=int, default=95)
    args = ap.parse_args()

    if not (args.annotations or args.manifest):
        sys.exit("ERROR: give --annotations or --manifest")
    if not os.path.isfile(args.video):
        sys.exit(f"ERROR: video not found: {args.video}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"ERROR: could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        sys.exit("ERROR: could not determine FPS")
    duration = total_frames / fps

    # labels -> labeled span and the same cut point make_dataset.py uses
    with open(args.labels, newline="") as f:
        times = sorted(float(r["timestamp_sec"]) for r in csv.DictReader(f))
    t_min, t_max = times[0], times[-1]
    cut_t = times[int(args.train_frac * len(times))]

    inplay = (inplay_from_manifest(args.manifest) if args.manifest
              else inplay_from_annotations(args.annotations, duration))
    dead = dead_intervals(t_min, t_max, inplay)

    os.makedirs(args.out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(args.out_dir, "frame_*.jpg")):
        os.remove(old)

    print(f"FPS {fps:.3f} | labeled span {t_min:.1f}s-{t_max:.1f}s | cut at {cut_t:.1f}s")
    print(f"{len(inplay)} in-play interval(s), {len(dead)} dead interval(s) in span")

    n = 0
    split_counts = {"train": 0, "val": 0, "buffer (dropped later)": 0}

    for k, (a, b) in enumerate(dead):
        lo, hi = a + args.margin_sec, b - args.margin_sec
        if hi <= lo:
            continue
        t = lo
        while t <= hi:
            idx = int(round(t * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                ts = idx / fps
                name = f"frame_{n:06d}_neg{k:03d}_f{idx:07d}_t{ts:.3f}.jpg"
                cv2.imwrite(os.path.join(args.out_dir, name), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])
                n += 1
                if ts >= cut_t:
                    split_counts["val"] += 1
                elif ts >= cut_t - args.gap_sec:
                    split_counts["buffer (dropped later)"] += 1
                else:
                    split_counts["train"] += 1
            t += args.step_sec

    cap.release()
    print(f"\nWrote {n} frames to '{args.out_dir}'")
    for k_, v_ in split_counts.items():
        print(f"  {k_}: {v_}")
    print("Review them for visible balls before training.")


if __name__ == "__main__":
    main()