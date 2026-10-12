#!/usr/bin/env python3
"""
Click-to-label tool for ball bounding box annotation.

Workflow per frame:
    - Click on the ball's center -> a fixed-size box is drawn around it.
    - Press ENTER (or 's') to confirm and save -> advances to next frame.
    - Press 'n' if the ball is confirmed NOT visible in this frame -> logs as no_ball, advances.
    - Press SPACE (or 'x') to skip this frame without saving anything if you can't find/tell
      -> advances, but the frame stays unlabeled and will show up again next run.
    - Press 'b' to go back to the previous frame (to redo a label).
    - Use '+' / '-' to grow/shrink the box size (persists for subsequent frames).
    - Use '[' / ']' to zoom the displayed image out/in.
    - Press 'u' to undo/clear the current click before saving.
    - Press 'q' to quit -> progress is saved; re-run the script to resume.

Usage:
    python label_ball.py --frames-dir frames_out --out labels.csv

Output CSV columns:
    frame_file, timestamp_sec, label, x1, y1, x2, y2, cx, cy, box_size
"""

import argparse
import csv
import os
import sys

import cv2

WINDOW_NAME = "Ball Labeler"


def load_manifest(frames_dir):
    manifest_path = os.path.join(frames_dir, "manifest.csv")
    rows = []
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        rows.sort(key=lambda r: int(r["frame_index"]))
    else:
        # fallback: just glob jpg/png files in the folder, sorted by name
        files = sorted(
            f for f in os.listdir(frames_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        rows = [{"frame_file": f, "timestamp_sec": ""} for f in files]
    return rows


def load_existing_labels(out_path):
    labeled = {}
    if os.path.isfile(out_path):
        with open(out_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                labeled[row["frame_file"]] = row
    return labeled


def write_all_labels(out_path, labeled, fieldnames):
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in labeled.values():
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames-dir", required=True, help="Directory containing extracted frames (and manifest.csv)")
    parser.add_argument("--out", default="labels_Sock-Hovenir.csv", help="Output CSV file for labels")
    parser.add_argument("--box-size", type=int, default=12, help="Initial box side length in pixels (original image scale)")
    parser.add_argument("--box-step", type=int, default=2, help="Pixels to grow/shrink per +/- press")
    parser.add_argument("--scale", type=float, default=2.0, help="Initial display zoom factor")
    parser.add_argument("--scale-step", type=float, default=0.25, help="Zoom change per [ / ] press")
    parser.add_argument("--max-dim", type=int, default=1500, help="Cap on displayed width/height in pixels")
    parser.add_argument("--skip-labeled", action="store_true", default=True,
                         help="Skip frames already present in the output file (default: on)")
    args = parser.parse_args()

    fieldnames = ["frame_file", "timestamp_sec", "label", "x1", "y1", "x2", "y2", "cx", "cy", "box_size"]

    all_rows = load_manifest(args.frames_dir)
    if not all_rows:
        print(f"No frames found in {args.frames_dir}", file=sys.stderr)
        sys.exit(1)

    labeled = load_existing_labels(args.out)

    todo = [r for r in all_rows if not (args.skip_labeled and r["frame_file"] in labeled)]
    if not todo:
        print("All frames already labeled. Delete/edit labels.csv to relabel.")
        return

    print(f"{len(all_rows)} total frames, {len(labeled)} already labeled, {len(todo)} remaining.")
    print("Controls: click=place box | ENTER/s=save+next | n=no ball (confirmed) | "
          "SPACE/x=skip (unsure, revisit later) | b=back | u=undo click | "
          "+/-=resize box | [ / ]=zoom | q=quit")

    box_size = args.box_size
    scale = args.scale
    idx = 0
    state = {"click": None, "eff_scale": scale}  # click in ORIGINAL image coords

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # convert click from displayed (scaled) coords back to original image coords
            s = state["eff_scale"]
            state["click"] = (int(round(x / s)), int(round(y / s)))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while 0 <= idx < len(todo):
        row = todo[idx]
        frame_path = os.path.join(args.frames_dir, row["frame_file"])
        img = cv2.imread(frame_path)
        if img is None:
            print(f"WARNING: could not read {frame_path}, skipping.")
            idx += 1
            continue

        orig_h, orig_w = img.shape[:2]

        state["click"] = None
        # if this frame already has a saved label (e.g. going 'back'), preload it
        existing = labeled.get(row["frame_file"])
        if existing and existing.get("label") == "ball":
            state["click"] = (int(existing["cx"]), int(existing["cy"]))
            box_size = int(existing["box_size"])

        while True:
            eff_scale = min(scale, args.max_dim / max(orig_w, orig_h))
            eff_scale = max(eff_scale, 0.1)
            state["eff_scale"] = eff_scale
            disp_w, disp_h = int(orig_w * eff_scale), int(orig_h * eff_scale)
            display = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            header = f"[{idx+1}/{len(todo)}] {row['frame_file']}  box={box_size}px  zoom={eff_scale:.2f}x"
            cv2.putText(display, header, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

            if state["click"] is not None:
                cx, cy = state["click"]  # original image coords
                half = box_size // 2
                x1, y1 = max(cx - half, 0), max(cy - half, 0)
                x2, y2 = min(cx + half, orig_w - 1), min(cy + half, orig_h - 1)
                dx1, dy1, dx2, dy2 = [int(round(v * eff_scale)) for v in (x1, y1, x2, y2)]
                dcx, dcy = int(round(cx * eff_scale)), int(round(cy * eff_scale))
                cv2.rectangle(display, (dx1, dy1), (dx2, dy2), (0, 255, 0), 2)
                cv2.drawMarker(display, (dcx, dcy), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)

            cv2.imshow(WINDOW_NAME, display)
            cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
            key = cv2.waitKey(20) & 0xFF

            #make box bigger --> click '+' or '='
            if key == ord('+') or key == ord('='):
                box_size += args.box_step
                continue

            #make box smaller --> click '-' or '_'
            elif key == ord('-') or key == ord('_'):
                box_size = max(4, box_size - args.box_step)
                continue
            #zoom in/out --> click '[' or ']'
            elif key == ord(']'):
                scale += args.scale_step
                continue
            elif key == ord('['):
                scale = max(0.25, scale - args.scale_step)
                continue

            # undo click --> click 'u'
            elif key == ord('u'):
                state["click"] = None   # clear the click, but don't advance to next frame
                continue
            # save label and advance --> click ENTER or 's' 
            elif key in (13, ord('s')):  # ENTER or 's'
                if state["click"] is None:
                    print("No click placed yet — click the ball first, or press SPACE/x to skip, "
                          "or 'n' for confirmed no ball.")
                    continue
                cx, cy = state["click"]
                half = box_size // 2
                x1, y1 = max(cx - half, 0), max(cy - half, 0)
                x2, y2 = min(cx + half, orig_w - 1), min(cy + half, orig_h - 1)
                labeled[row["frame_file"]] = {
                    "frame_file": row["frame_file"],
                    "timestamp_sec": row.get("timestamp_sec", ""),
                    "label": "ball",
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": cx, "cy": cy, "box_size": box_size,
                }
                write_all_labels(args.out, labeled, fieldnames)
                idx += 1
                break
            elif key == ord('n'):
                labeled[row["frame_file"]] = {
                    "frame_file": row["frame_file"],
                    "timestamp_sec": row.get("timestamp_sec", ""),
                    "label": "no_ball",
                    "x1": "", "y1": "", "x2": "", "y2": "",
                    "cx": "", "cy": "", "box_size": "",
                }
                write_all_labels(args.out, labeled, fieldnames)
                idx += 1
                break
            elif key == ord(' ') or key == ord('x'):
                # skip without saving — frame stays unlabeled, will reappear next run
                idx += 1
                break
            elif key == ord('b'):
                idx = max(0, idx - 1)
                break
            elif key == ord('q'):
                cv2.destroyAllWindows()
                print(f"Quit. Progress saved to {args.out} ({len(labeled)} frames labeled).")
                return

    cv2.destroyAllWindows()
    print(f"Done. {len(labeled)} frames labeled -> {args.out}")


if __name__ == "__main__":
    main()