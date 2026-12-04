"""
side_by_side.py
===============
SUMMARY
-------
Runs the stock COCO baseline and your fine-tuned model on the same video and
writes an MP4 with the baseline on the LEFT and the fine-tuned model on the
RIGHT, so you can see the differences frame by frame.

  - Baseline keeps COCO class 32 ("sports ball").
  - Fine-tuned keeps your class 0 ("ball").
  - Each panel shows its model name and how many boxes it drew in that frame.

Tips:
  - To judge fairly, use a clip from the VAL portion of a video (the last ~20%
    of each match, see val_frames.txt) via --start / --end. Frames from the
    first 80% were seen in training, so the fine-tuned model will look better
    there than it really is.
  - Use the ORIGINAL video file, not the extracted frames.

Usage examples (run from the pickleballLabeler folder):
  python side_by_side.py --video path\\to\\match.mp4
  python side_by_side.py --video match.mp4 --start 300 --end 330 --conf 0.25
"""

import argparse
from pathlib import Path

import cv2                    # video reading/writing and drawing
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG (override on the command line where noted)
# ---------------------------------------------------------------------------

# (panel title, weights, class id to keep, inference size, box color in BGR)
MODELS = [
    ("BASELINE yolov8x (COCO)", "yolov8x.pt",                       32, 1920, (0, 165, 255)),  # orange
    ("FINE-TUNED", "runs/detect/pickleball/ft_v1-2/weights/best.pt", 0, 1280, (0, 255, 0)),    # green
]


def annotate(frame, result, title, color):
    """Draw this model's boxes and a header onto a copy of the frame."""
    img = frame.copy()
    n = 0
    for b in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        conf = float(b.conf[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)          # the detection box
        cv2.putText(img, f"{conf:.2f}", (x1, max(12, y1 - 6)),    # confidence above the box
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        n += 1
    # Header bar with model name and detection count
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(img, f"{title}  |  boxes: {n}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)            # input video file
    ap.add_argument("--out", default="side_by_side.mp4") # output file
    ap.add_argument("--conf", type=float, default=0.25)  # confidence threshold for both models
    ap.add_argument("--start", type=float, default=0.0)  # start time in seconds
    ap.add_argument("--end", type=float, default=50)   # end time in seconds (default: end of video)
    ap.add_argument("--scale", type=float, default=0.5)  # shrink each panel (0.5 keeps the file manageable)
    args = ap.parse_args()

    # Load both models once up front.
    models = [(t, YOLO(w), c, sz, col) for t, w, c, sz, col in MODELS]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Jump to the start frame and work out the last frame to process.
    start_f = int(args.start * fps)
    end_f = int(args.end * fps) if args.end else total
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    writer = None
    for fi in range(start_f, end_f):
        ok, frame = cap.read()
        if not ok:
            break

        panels = []
        for title, model, cls_id, imgsz, color in models:
            res = model.predict(frame, imgsz=imgsz, conf=args.conf, iou=0.7,
                                classes=[cls_id], max_det=100, verbose=False)[0]
            panel = annotate(frame, res, title, color)
            if args.scale != 1.0:
                panel = cv2.resize(panel, None, fx=args.scale, fy=args.scale)
            panels.append(panel)

        combined = cv2.hconcat(panels)   # left | right

        # Create the writer once we know the output frame size.
        if writer is None:
            h, w = combined.shape[:2]
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(combined)

        if (fi - start_f) % 30 == 0:
            print(f"\rframe {fi - start_f + 1}/{end_f - start_f}", end="", flush=True)

    cap.release()
    if writer:
        writer.release()
    print(f"\nSaved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
