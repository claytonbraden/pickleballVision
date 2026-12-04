#!/usr/bin/env python3
"""
makeFinalVideo.py
=================
SUMMARY
-------
Builds the final presentation video for ONE clip:

    [ the clip, court lines projected on it ]  |  [ top-down court with the ball trail ]
              [ RALLY COUNT k | LAST DETECTED HIT #k  t=... ]  <- box on top (and a TIME / VIEW box at top left)

It redraws everything from files that already exist, so no detection is re-run:
  * the clip itself (mp4)
  * tracks\\<clip>\\ball_track.csv, written by plotBall.py (the UPDATED plotBall.py, which also saves
    each frame's camera-to-court mapping; re-run plotBall.py on the clip once if yours is older)
  * the detected hit frames: by default this script runs countHits.py on the track and uses its
    hits_detail.csv; or pass --hits to use a hits_detail.csv you already have

The RALLY COUNT starts at 0 and goes up by one at the moment each hit is detected (1 at the
first detected hit, 2 at the second, ...), so the number you see at any time in the video is
the number of hits detected so far. When the video ends it shows the same total that
countHits.py / scoreHits.py report. The box border flashes gold when a hit is
detected, and the right half shows the number and time of the latest detected hit.
Both boxes (this one and the TIME / VIEW box) use the same font, text sizes and colors.

Your hand count is NOT shown unless you ask: pass --hand-count N (or --show-hand-count to
look it up in --truth). It appears as a small static line under the box.

Usage (from the hit_counter folder):
    python ..\\ballPlotting\\makeFinalVideo.py --video ..\\video_manipulation_scripts\\Johns-Tardio_segment_videos\\clip_032.mp4 ^
        --track tracks\\clip_032\\ball_track.csv --out clip_032_final.mp4
    add --hand-count 39 to also show your own count under the box.
"""

import argparse
import csv
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "ballPlotting", HERE.parent / "hit_counter"):
    if d.is_dir() and str(d) not in sys.path:
        sys.path.append(str(d))
from courtMap import (BORDER_FLASH, BORDER_NORMAL, CourtCanvas, draw_info_box,   # noqa: E402
                      info_box_size)
from plotBall import render_video                # noqa: E402

def load_rows(track_csv):
    """Rebuild the row dicts plotBall.render_video expects from ball_track.csv."""
    with open(track_csv, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        if "H00" not in (rd.fieldnames or []):
            raise SystemExit(f"{track_csv} has no camera mapping (H00..H22): it was written by an older plotBall.py.\n"
                             "Copy the updated plotBall.py over the old one and run it on this clip again.")
        raw = list(rd)
    names, rows = [], []
    for r in raw:
        view = r["view"]
        if view and view not in names:
            names.append(view)
        H = None if r["H00"] == "" else np.array([[float(r[f"H{i}{j}"]) for j in range(3)] for i in range(3)])
        px = None if r["px_x"] == "" else np.array([float(r["px_x"]), float(r["px_y"])])
        court = None if r["court_x_ft"] == "" else np.array([float(r["court_x_ft"]), float(r["court_y_ft"])])
        rows.append(dict(frame=int(r["frame"]), t=float(r["time_sec"]), view=names.index(view) if view else -1,
                         px=px, court=court, H=H, spike=r["spike"] == "1", bounce=r["bounce"] == "1"))
    if not rows:
        raise SystemExit(f"{track_csv} is empty")
    return rows, [dict(name=n) for n in names]


def find_count_script(explicit):
    options = [Path(explicit)] if explicit else [HERE / "countHits.py", HERE.parent / "hit_counter" / "countHits.py",
                                                  Path.cwd() / "countHits.py"]
    found = next((c for c in options if c.exists()), None)
    if found is None:
        raise SystemExit("could not find countHits.py. Looked in:\n  " + "\n  ".join(str(c) for c in options)
                         + "\nPass it with --count-script, or pass --hits")
    return found.resolve()


def hits_from(hits_csv, fps):
    """[(frame, time_sec)] of the detected hits, in order, from a countHits.py hits_detail.csv."""
    with open(hits_csv, newline="", encoding="utf-8-sig") as f:
        out = [(int(r["frame"]), float(r["time_sec"]) if r.get("time_sec") else int(r["frame"]) / fps)
               for r in csv.DictReader(f)]
    return sorted(out)


def hand_count_for(clip, truth_csv):
    if truth_csv and Path(truth_csv).exists():
        with open(truth_csv, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("clip") == clip and (r.get("hits") or "").strip():
                    return int(r["hits"])
    return None


def make_hud(hits, hand_count, hand_label, fps):
    """Returns a function that draws the counter box on a finished video frame.
    hits = [(frame, time_sec)]. hand_count=None hides the hand-count cell."""
    frames = [f for f, _ in hits]

    def hud(img, r):
        n = bisect_right(frames, r["frame"])                               # hits detected so far
        flash = n > 0 and (r["frame"] - frames[n - 1]) / fps < 0.4         # a hit was just detected
        ui = img.shape[0] / 720.0
        cells = [("RALLY COUNT", str(n), 100),
                 ("LAST DETECTED HIT", f"#{n}  t = {hits[n - 1][1]:.1f} s" if n else "none yet", 190)]
        if hand_count is not None:
            cells.append((hand_label.upper(), str(hand_count), 90))
        bw, _ = info_box_size(cells, ui)
        draw_info_box(img, (img.shape[1] - bw) // 2, int(10 * ui), cells, ui,
                      border=BORDER_FLASH if flash else BORDER_NORMAL)

    return hud


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="the clip, e.g. clip_032.mp4")
    ap.add_argument("--track", default=None, help="ball_track.csv (default: tracks\\<clip>\\ball_track.csv)")
    ap.add_argument("--out", default=None, help="output mp4 (default: <clip>_final.mp4)")
    ap.add_argument("--hand-count", type=int, default=None, help="also show this hand count under the box")
    ap.add_argument("--show-hand-count", action="store_true", help="show the hand count looked up in --truth")
    ap.add_argument("--truth", default="hand_counts.csv", help="clip,hits file used by --show-hand-count")
    ap.add_argument("--hand-label", default="hand count", help="label for the hand-count line")
    ap.add_argument("--hits", default=None, help="a hits_detail.csv to use (default: run countHits.py on the track)")
    ap.add_argument("--count-script", default=None, help="path to countHits.py (default: searched for)")
    ap.add_argument("--skip-first", action="store_true", help="do not count the first hit (when running countHits.py)")
    ap.add_argument("--trail-sec", type=float, default=1.0)
    ap.add_argument("--ppf", type=int, default=16, help="pixels per foot on the court picture")
    ap.add_argument("--video-height", type=int, default=720)
    args = ap.parse_args()

    video = Path(args.video)
    clip = video.stem
    track = Path(args.track) if args.track else Path("tracks") / clip / "ball_track.csv"
    out = Path(args.out) if args.out else Path(f"{clip}_final.mp4")
    if not video.exists():
        raise SystemExit(f"video not found: {video}")
    if not track.exists():
        raise SystemExit(f"track not found: {track}   (run plotBall.py on this clip first)")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, views = load_rows(track)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    frames = [r["frame"] for r in rows]
    step = max(1, min(b - a for a, b in zip(frames, frames[1:]))) if len(frames) > 1 else 1

    # ---- detected hits
    if args.hits:
        hits_csv = Path(args.hits)
    else:
        hits_dir = out.with_name(out.stem + "_hits")
        cmd = [sys.executable, str(find_count_script(args.count_script)), "--tracks", str(track), "--out-dir", str(hits_dir)]
        if args.skip_first:
            cmd.append("--skip-first")
        print("running countHits.py ...")
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit("countHits.py failed")
        hits_csv = hits_dir / "hits_detail.csv"
    hits = hits_from(hits_csv, fps) if hits_csv.exists() else []
    hand = args.hand_count
    if hand is None and args.show_hand_count:
        hand = hand_count_for(clip, args.truth)
    print(f"{clip}: {len(hits)} hits detected (this is the number the counter ends on)")
    print("   " + "  ".join(f"#{i}@{t:.1f}s" for i, (_, t) in enumerate(hits, 1)))
    if hand is not None:
        print(f"{clip}: hand count {hand}   difference {len(hits) - hand:+d}")

    # ---- render
    canvas = CourtCanvas(ppf=args.ppf)
    ns = argparse.Namespace(video=str(video), step=step, trail_sec=args.trail_sec, video_height=args.video_height)
    print("rendering video ...")
    render_video(ns, rows, views, canvas, fps, frames[0], frames[-1] + 1, out,
                 hud=make_hud(hits, hand, args.hand_label, fps))
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
