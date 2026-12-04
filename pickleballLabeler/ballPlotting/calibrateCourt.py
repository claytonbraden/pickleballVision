#!/usr/bin/env python3
"""
calibrateCourt.py
=================
SUMMARY
-------
Click known court points on a video frame to calibrate ONE camera view, then
repeat for every distinct view (a different camera angle, zoom, or position).
Writes a calibration file (court_calib.json) plus the reference frames that
plotBall.py matches against. See courtmap.py for the court coordinate system.

Usage:
    python calibrateCourt.py --video Johns-Tardio.mp4
    python calibrateCourt.py --video other.mp4 --out court_calib.json    # adds views to an existing file

Controls in the video window:
    slider / [ ]  scrub (keys jump 1 second)       , .  step one frame
    c             calibrate THIS frame as a new view
    q             save and quit
Controls while clicking landmarks (a court diagram window shows which point is next):
    left click    mark the highlighted landmark
    s             skip it (not visible in this frame)
    u             undo the previous landmark
    Enter         finish early (needs >= 4 landmarks)
Then a preview draws the court over the frame:  y = accept   r = redo   x = cancel
Tips:
  * Click on the PAINTED LINE INTERSECTIONS. The ball only maps correctly on the ground plane.
  * Use points spread across the whole court, not four clustered together. 5+ points is
    better: the printed error shows if one click was off. Check the preview!
  * Side A (y = 0) is whichever end you choose on your FIRST view; keep it the same for
    every view and video. "Left/right" = as seen standing at side A facing the net.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from courtMap import (LANDMARKS, CourtCanvas, compute_court_H, draw_court_on_frame,
                      load_calib_raw, put_text, save_calib)


class LandmarkClicker:
    """Collects clicks for the landmarks in order. No GUI code, so it is easy to test."""

    def __init__(self):
        self.idx = 0               # index of the landmark we are waiting for
        self.points = {}           # landmark index -> (x, y) in ORIGINAL frame pixels

    def done(self):
        return self.idx >= len(LANDMARKS)

    def click(self, x, y):
        if not self.done():
            self.points[self.idx] = (float(x), float(y))
            self.idx += 1

    def skip(self):
        if not self.done():
            self.idx += 1

    def undo(self):
        if self.idx > 0:
            self.idx -= 1
            self.points.pop(self.idx, None)

    def usable(self):
        return len(self.points) >= 4

    def arrays(self):
        ids = sorted(self.points)
        return ([self.points[i] for i in ids], [LANDMARKS[i][1] for i in ids], ids)


def diagram(clicker, canvas):
    """Court picture with numbered landmarks: green = clicked, yellow = next, gray = skipped/later."""
    img = canvas.base()
    for i, (label, (x, y)) in enumerate(LANDMARKS):
        c = (0, 220, 0) if i in clicker.points else (0, 255, 255) if i == clicker.idx else (170, 170, 170)
        p = canvas.to_px(x, y)
        cv2.circle(img, p, 8 if i == clicker.idx else 5, c, -1, cv2.LINE_AA)
        put_text(img, str(i + 1), (p[0] + 8, p[1] - 6), 0.45, c)
    return img


def calibrate_frame(frame, max_w=1600):
    """Run the click session on one frame. Returns (points, court_pts, ids, H, mean_err, max_err) or None."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_w / w)
    clicker, canvas = LandmarkClicker(), CourtCanvas(ppf=14, margin_ft=3)
    win = "click landmarks (see 'court map')"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicker.click(x / scale, y / scale)           # back to original-resolution pixels

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
        for i, (x, y) in clicker.points.items():
            p = (int(x * scale), int(y * scale))
            cv2.circle(view, p, 5, (0, 220, 0), -1, cv2.LINE_AA)
            put_text(view, str(i + 1), (p[0] + 7, p[1] - 6), 0.6, (0, 220, 0))
        if clicker.done():
            prompt = "all landmarks done"
        else:
            prompt = f"click {clicker.idx + 1}/{len(LANDMARKS)}: {LANDMARKS[clicker.idx][0]}"
        put_text(view, prompt, (10, 28), 0.7, (0, 255, 255))
        put_text(view, "s=skip  u=undo  Enter=finish  x=cancel", (10, 56), 0.55)
        cv2.imshow(win, view)
        cv2.imshow("court map", diagram(clicker, canvas))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("s"):
            clicker.skip()
        elif k == ord("u"):
            clicker.undo()
        elif k in (13, 10) and clicker.usable():
            break
        elif k in (27, ord("x")):
            cv2.destroyWindow(win); cv2.destroyWindow("court map")
            return None
        if clicker.done():
            break
    pts, court, ids = clicker.arrays()
    cv2.destroyWindow("court map")
    try:
        H, mean_err, max_err = compute_court_H(pts, court)
    except ValueError as e:
        print("  calibration failed:", e)
        cv2.destroyWindow(win)
        return None
    # preview: court lines drawn over the frame using the new mapping
    print(f"  fit error: mean {mean_err:.2f} ft, max {max_err:.2f} ft ({len(pts)} points)")
    preview = draw_court_on_frame(frame.copy(), H)
    pv = cv2.resize(preview, None, fx=scale, fy=scale) if scale < 1 else preview
    put_text(pv, "preview: lines should sit on the painted lines.  y=accept  r=redo  x=cancel", (10, 28), 0.6, (0, 255, 255))
    cv2.imshow(win, pv)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k == ord("y"):
            cv2.destroyWindow(win)
            return pts, court, ids, H, mean_err, max_err
        if k == ord("r"):
            cv2.destroyWindow(win)
            return calibrate_frame(frame, max_w)
        if k in (27, ord("x")):
            cv2.destroyWindow(win)
            return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="court_calib.json", help="calibration file (existing views are kept)")
    ap.add_argument("--max-width", type=int, default=1600, help="shrink the display to fit your screen")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = Path(args.out)
    frames_dir = out.parent / (out.stem + "_frames")
    raw_views = load_calib_raw(out) if out.exists() else []
    print(f"{len(raw_views)} existing view(s) in {out}" if raw_views else "starting a new calibration file")

    state = {"pos": 0, "dirty": True}
    win = "scrub to a frame, press c to calibrate it, q to save+quit"
    cv2.namedWindow(win)

    def on_slider(v):
        state["pos"], state["dirty"] = v, True
    cv2.createTrackbar("frame", win, 0, max(total - 1, 1), on_slider)

    frame = None
    while True:
        if state["dirty"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, state["pos"])
            ok, f = cap.read()
            if ok:
                frame = f
            state["dirty"] = False
        if frame is not None:
            sc = min(1.0, args.max_width / frame.shape[1])
            show = cv2.resize(frame, None, fx=sc, fy=sc) if sc < 1 else frame.copy()
            put_text(show, f"frame {state['pos']}  t={state['pos'] / fps:.1f}s   views saved: {len(raw_views)}   "
                           f"[c]=calibrate  [ ] =+-1s  , . =+-1 frame  [q]=save+quit", (10, 28), 0.6)
            cv2.imshow(win, show)
        k = cv2.waitKey(30) & 0xFF
        move = {ord("["): -int(fps), ord("]"): int(fps), ord(","): -1, ord("."): 1}.get(k)
        if move:
            state["pos"] = int(np.clip(state["pos"] + move, 0, total - 1)); state["dirty"] = True
            cv2.setTrackbarPos("frame", win, state["pos"])
        elif k == ord("c") and frame is not None:
            res = calibrate_frame(frame, args.max_width)
            if res is None:
                print("cancelled")
                continue
            pts, court, ids, H, mean_err, max_err = res
            name = input(f"name for this view [view{len(raw_views) + 1}]: ").strip() or f"view{len(raw_views) + 1}"
            frames_dir.mkdir(exist_ok=True)
            img_file = frames_dir / f"{name}.jpg"
            cv2.imwrite(str(img_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            raw_views.append(dict(
                name=name, frame_idx=state["pos"], time_sec=round(state["pos"] / fps, 3),
                image_file=str(img_file.relative_to(out.parent)).replace("\\", "/"),
                size=[frame.shape[1], frame.shape[0]],
                points=[dict(landmark=int(i), px=[round(p[0], 1), round(p[1], 1)]) for i, p in zip(ids, pts)],
                H=H.tolist(), mean_err_ft=round(mean_err, 3)))
            save_calib(out, raw_views)
            print(f"saved view '{name}' ({len(raw_views)} total) -> {out}")
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"done: {len(raw_views)} view(s) in {out}")


if __name__ == "__main__":
    main()