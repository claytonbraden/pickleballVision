#!/usr/bin/env python3
""" 
plotBall.py
===========

PURPOSE
-------
Run the fine-tuned YOLO model on a pickleball video, map each detected ball
position onto a top-down court, and save the tracking results.

PROCESSING PIPELINE
-------------------
For each selected video frame:

1. VIEW REGISTRATION
   Match the current camera image to one of the calibrated reference views
   created by calibrateCourt.py. This lets the mapping follow camera pans and
   zooms. Frames that cannot be matched are marked as uncalibrated.

2. BALL DETECTION
   Run YOLO and keep the highest-confidence detection for the ball class.

3. COURT MAPPING
   Convert the detected image position into reference-view coordinates, then
   into court coordinates (feet) using the calibrated homography.

4. TRACK CLEANUP
   Flag isolated detections that jump away from their neighbouring points.
   These points are treated as likely one-frame false detections.

5. BOUNCE ESTIMATION
   Mark local low points in the ball's image-space path. This is a heuristic,
   not a guaranteed bounce classifier.

6. OUTPUT / VISUALIZATION
   Save:
     - ball_map.png: all usable mapped positions on a top-down court.
     - ball_map.mp4: camera footage and top-down court shown side by side.
     - ball_track.csv: per-frame detections, mapped coordinates, and the
       camera-to-court homography needed to render the video again later.

IMPORTANT LIMITATIONS
---------------------
- The court mapping is geometrically accurate for points on the floor. When
  the ball is airborne, its camera ray is projected onto the floor plane, so
  the displayed court position is displaced away from the camera. Bounce
  markers are generally the most useful points for judging the mapping.
- Bounce detection is based on the ball's apparent vertical movement in the
  image. A low paddle hit can resemble a bounce, and skipping frames can cause
  real bounces to be missed. Use --step 1 or 2 for bounce analysis.
- If the projected yellow court lines do not align with the painted court
  lines in the video, the registration/calibration is inaccurate for that
  section. Recalibrate the affected view or add calibration points.

EXAMPLES
--------
    python plotBall.py --video Johns-Tardio.mp4 --model runs\\detect\\models\\v1.3_negativesAdded\\weights\\best.pt
    python plotBall.py --video clip.mp4 --model best.pt --start 20 --end 45 --step 2
    python plotBall.py --video clip.mp4 --model best.pt --no-register

By default, output files are written to ./ball_map_out/. Use --out-dir to
choose another output directory.
"""


import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from courtMap import (CourtCanvas, ViewRegistrar, draw_court_on_frame, load_calib, project,
                      put_text)


def usable(r):
    """A row we are willing to plot: ball mapped onto the court and not flagged as a spike."""
    return r["court"] is not None and not r["spike"]


# ---------------------------------------------------------------- cleaning

import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from courtMap import (CourtCanvas, ViewRegistrar, draw_court_on_frame, load_calib, project,
                      put_text, draw_info_box, BORDER_NORMAL, BORDER_ALERT)


def usable(r):
    """A row we are willing to plot: ball mapped onto the court and not flagged as a spike."""
    return r["court"] is not None and not r["spike"]


# ---------------------------------------------------------------- cleaning
def despike(rows, step, max_jump):
    """Flag a point as a spike if it is far from BOTH its neighbours while the neighbours are
    close to each other (a one-frame false detection). Works in reference-view pixels."""
    pts = [r for r in rows if r["ref"] is not None]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if not (a["view"] == b["view"] == c["view"]) or c["frame"] - a["frame"] > 6 * step:
            continue
        d_ab = np.linalg.norm(b["ref"] - a["ref"])
        d_bc = np.linalg.norm(c["ref"] - b["ref"])
        d_ac = np.linalg.norm(c["ref"] - a["ref"])
        if d_ab > max_jump and d_bc > max_jump and d_ac < max_jump:
            b["spike"] = True


def runs_of(rows, step):
    """Split usable rows into runs: same view and no big gap in time."""
    runs, cur = [], []
    for r in (x for x in rows if usable(x)):
        if cur and (r["view"] != cur[-1]["view"] or r["frame"] - cur[-1]["frame"] > 3 * step):
            runs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return runs


def find_bounces(rows, step, k, min_drop):
    """Mark r["bounce"] where the ball's image y (in reference pixels) is the largest within
    +-k samples and is at least min_drop px lower than the lowest sample on each side."""
    n = 0
    for run in runs_of(rows, step):
        y = np.array([r["ref"][1] for r in run])
        last = -10 ** 9
        for i in range(k, len(run) - k):
            if y[i] < y[i - k:i + k + 1].max():
                continue
            if y[i] - y[i - k:i].min() < min_drop or y[i] - y[i + 1:i + k + 1].min() < min_drop:
                continue
            if i - last <= k:
                continue
            run[i]["bounce"] = True
            last = i
            n += 1
    return n


# ---------------------------------------------------------------- drawing
def render_static(rows, canvas, step, path):
    img = canvas.base()
    use = [r for r in rows if usable(r) and canvas.contains(*r["court"])]
    if use:
        t0, t1 = use[0]["t"], use[-1]["t"]
        # thin connecting lines inside each run (drawn semi-transparent)
        overlay = img.copy()
        for run in runs_of(rows, step):
            pts = [canvas.to_px(*r["court"]) for r in run if canvas.contains(*r["court"])]
            if len(pts) > 1:
                cv2.polylines(overlay, [np.array(pts, np.int32)], False, (230, 230, 230), 1, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
        cmap = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1),
                                 cv2.COLORMAP_VIRIDIS).reshape(256, 3)
        for r in use:                                                  # dots: colored by time
            c = cmap[int(255 * (r["t"] - t0) / max(t1 - t0, 1e-9))]
            cv2.circle(img, canvas.to_px(*r["court"]), 3, tuple(int(v) for v in c), -1, cv2.LINE_AA)
        for r in use:                                                  # rings: bounces
            if r["bounce"]:
                p = canvas.to_px(*r["court"])
                cv2.circle(img, p, 8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(img, p, 3, (0, 0, 255), -1, cv2.LINE_AA)
    y0 = canvas.to_px(0, 0)[1] + 38
    for j, line in enumerate(("dots: ball on floor plane (purple=early, yellow=late)",
                              "rings: bounces (the accurate points)",
                              "airborne dots are displaced away from the camera")):
        put_text(img, line, (8, y0 + 16 * j), 0.38)
    cv2.imwrite(str(path), img)


def render_video(args, rows, views, canvas, fps, start_f, end_f, path, hud=None):
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    by_frame = {r["frame"]: r for r in rows}
    base = canvas.base()
    trail, bounces, writer = deque(), deque(), None
    for i in range(start_f, end_f):
        if not cap.grab():
            break
        if (i - start_f) % args.step:
            continue
        r = by_frame.get(i)
        if r is None:
            continue
        ok, left = cap.retrieve()
        if not ok:
            continue
        # ---- left: the video frame with the projected court lines and the ball marker
        view_name = None
        if r["H"] is not None:
            draw_court_on_frame(left, r["H"])
            view_name = views[r["view"]]["name"]
        if r["px"] is not None:
            cv2.circle(left, (int(r["px"][0]), int(r["px"][1])), 18, (0, 0, 255), 3, cv2.LINE_AA)
        # ---- right: top-down court with a fading trail
        right = base.copy()
        if usable(r):
            trail.append(r)
            if r["bounce"]:
                bounces.append(r)
        while trail and r["t"] - trail[0]["t"] > args.trail_sec:
            trail.popleft()
        while bounces and r["t"] - bounces[0]["t"] > 2.0:
            bounces.popleft()
        prev = None
        for p in trail:
            if not canvas.contains(*p["court"]):
                prev = None
                continue
            a = 1.0 - (r["t"] - p["t"]) / max(args.trail_sec, 1e-9)
            col = tuple(int(c * max(a, 0.25)) for c in (0, 220, 255))
            px = canvas.to_px(*p["court"])
            if prev is not None:
                cv2.line(right, prev, px, col, 1, cv2.LINE_AA)
            cv2.circle(right, px, 3, col, -1, cv2.LINE_AA)
            prev = px
        for b in bounces:
            if canvas.contains(*b["court"]):
                cv2.circle(right, canvas.to_px(*b["court"]), 8, (255, 255, 255), 2, cv2.LINE_AA)
        if usable(r) and canvas.contains(*r["court"]):
            cv2.circle(right, canvas.to_px(*r["court"]), 6, (0, 0, 255), -1, cv2.LINE_AA)
        # ---- compose side by side, then shrink to --video-height
        lw = int(round(left.shape[1] * canvas.h / left.shape[0]))
        combo = np.hstack([cv2.resize(left, (lw, canvas.h), interpolation=cv2.INTER_AREA), right])
        s = args.video_height / combo.shape[0]
        size = (int(combo.shape[1] * s) // 2 * 2, args.video_height)
        combo = cv2.resize(combo, size, interpolation=cv2.INTER_AREA)
        # TIME / VIEW box (same look as makeFinalVideo.py's counter box; red border = no camera view matched)
        ui = combo.shape[0] / 720.0
        draw_info_box(combo, int(10 * ui), int(10 * ui),
                      [("TIME", f"{r['t']:.2f} s", 96), ("VIEW", view_name if view_name else "NONE", 84)], ui,
                      border=BORDER_NORMAL if view_name else BORDER_ALERT)
        if hud is not None:                      # optional extra overlay, e.g. makeFinalVideo.py's counter box
            hud(combo, r)
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.step, size)
            if not writer.isOpened():
                raise SystemExit(f"could not open a video writer for {path}")
        writer.write(combo)
    cap.release()
    if writer is not None:
        writer.release()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True, help="YOLO weights (your fine-tuned best.pt)")
    ap.add_argument("--calib", default="court_calib.json", help="from calibrateCourt.py")
    ap.add_argument("--out-dir", default="ball_map_out")
    ap.add_argument("--class-id", type=int, default=0, help="0 for fine-tuned models, -1 = any class")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence")
    ap.add_argument("--batch", type=int, default=8, help="frames per YOLO call (lower if out of GPU memory)")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--start", type=float, default=0.0, help="start time, seconds")
    ap.add_argument("--end", type=float, default=None, help="end time, seconds")
    ap.add_argument("--no-register", action="store_true",
                    help="fixed camera: use the first calibrated view for every frame (no feature matching)")
    ap.add_argument("--min-inliers", type=int, default=25, help="feature matches needed to accept a view")
    ap.add_argument("--despike", type=float, default=0.15,
                    help="spike jump as a fraction of frame width (0 = off)")
    ap.add_argument("--bounce-k", type=int, default=3, help="samples on each side that define a bounce")
    ap.add_argument("--bounce-min-drop", type=float, default=12.0, help="min pixel drop on each side")
    ap.add_argument("--trail-sec", type=float, default=1.0)
    ap.add_argument("--ppf", type=int, default=16, help="pixels per foot on the court picture")
    ap.add_argument("--video-height", type=int, default=720)
    ap.add_argument("--no-video", action="store_true", help="skip the mp4 (just PNG + CSV)")
    args = ap.parse_args()

    from ultralytics import YOLO                      # imported late so --help works without it
    views = load_calib(args.calib)
    registrar = None if args.no_register else ViewRegistrar(views, min_inliers=args.min_inliers)
    model = YOLO(args.model)
    classes = None if args.class_id < 0 else [args.class_id]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    start_f = int(args.start * fps)
    end_f = total if args.end is None else min(total, int(args.end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(views)} calibrated view(s): {[v['name'] for v in views]} | "
          f"frames {start_f}-{end_f} step {args.step} @ {fps:.2f} fps")

    rows, batch = [], []

    def flush():
        if not batch:
            return
        results = model.predict([f for _, f in batch], imgsz=args.imgsz, conf=args.conf, classes=classes,
                                batch=args.batch, verbose=False)
        for (idx, frame), res in zip(batch, results):
            if registrar is not None:
                vi, Hf2r, inl = registrar.register(frame)
            else:
                vi, Hf2r, inl = 0, np.eye(3), -1
            row = dict(frame=idx, t=idx / fps, view=-1 if vi is None else vi, inliers=inl, conf=np.nan,
                       px=None, ref=None, court=None, H=None, spike=False, bounce=False)
            b = res.boxes
            if len(b):
                conf = b.conf.cpu().numpy()
                k = int(np.argmax(conf))
                row["conf"] = float(conf[k])
                row["px"] = b.xywh.cpu().numpy()[k][:2].astype(np.float64)
            if vi is not None:
                row["H"] = views[vi]["H"] @ Hf2r                          # frame px -> court ft
                if row["px"] is not None:
                    row["ref"] = project(Hf2r, [row["px"]])[0]            # -> reference-view px
                    row["court"] = project(views[vi]["H"], [row["ref"]])[0]   # -> court ft
            rows.append(row)
        batch.clear()

    for i in range(start_f, end_f):
        if not cap.grab():
            break
        if (i - start_f) % args.step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        batch.append((i, frame))
        if len(batch) >= args.batch:
            flush()
            print(f"\rprocessed {i - start_f + 1}/{end_f - start_f} frames", end="", flush=True)
    flush()
    cap.release()
    print()

    if args.despike > 0:
        despike(rows, args.step, args.despike * width)
    n_bounce = find_bounces(rows, args.step, args.bounce_k, args.bounce_min_drop)

    # ---- tables and pictures
    with open(out / "ball_track.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_sec", "view", "inliers", "conf", "px_x", "px_y", "ref_x", "ref_y",
                    "court_x_ft", "court_y_ft", "spike", "bounce"] + [f"H{i}{j}" for i in range(3) for j in range(3)])
        for r in rows:
            w.writerow([r["frame"], f"{r['t']:.3f}", views[r["view"]]["name"] if r["view"] >= 0 else "",
                        r["inliers"], "" if np.isnan(r["conf"]) else f"{r['conf']:.3f}",
                        *(["", ""] if r["px"] is None else [f"{v:.1f}" for v in r["px"]]),
                        *(["", ""] if r["ref"] is None else [f"{v:.1f}" for v in r["ref"]]),
                        *(["", ""] if r["court"] is None else [f"{v:.2f}" for v in r["court"]]),
                        int(r["spike"]), int(r["bounce"]),
                        *(["" for _ in range(9)] if r["H"] is None else [f"{v:.9g}" for v in r["H"].ravel()])])
    canvas = CourtCanvas(ppf=args.ppf)
    render_static(rows, canvas, args.step, out / "ball_map.png")
    if not args.no_video:
        render_video(args, rows, views, canvas, fps, start_f, end_f, out / "ball_map.mp4")

    # ---- summary
    n = len(rows)
    det = sum(r["px"] is not None for r in rows)
    print(f"\nframes processed: {n}   with a ball detection: {det}")
    for vi, v in enumerate(views):
        print(f"  frames matched to view '{v['name']}': {sum(r['view'] == vi for r in rows)}")
    print(f"  uncalibrated frames (no view matched): {sum(r['view'] == -1 for r in rows)}")
    print(f"points plotted: {sum(usable(r) for r in rows)}   spikes removed: {sum(r['spike'] for r in rows)}   "
          f"bounces marked: {n_bounce}")
    print(f"files in {out.resolve()}: ball_map.png, ball_track.csv" + ("" if args.no_video else ", ball_map.mp4"))
    print("Reminder: airborne positions are displaced away from the camera; only bounces are exact.")


if __name__ == "__main__":
    main()
