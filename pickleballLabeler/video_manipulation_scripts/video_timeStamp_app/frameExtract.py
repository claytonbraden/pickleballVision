#!/usr/bin/env python3
"""
Extracts video frames exclusively from "IN_PLAY" segments defined in a
state-transition JSON file.

Usage:
    python frameExtract.py <video.mp4> --output-folder <dir> 
    python frameExtract.py <video.mp4> --output-folder <dir> --input-file <annotations.json> --fps <float>

Arguments:
    video            Path to the source .mp4 video file (required).
    --output-folder  Directory where extracted frames are written (required).
    --input-file     Path to the state-transition JSON file
                     (default: annotations/annotations.json).
    --fps            Optional target extraction rate; defaults to every native frame.

Outputs:
    <output-folder>/frame_XXXXXX_segXXX_fXXXXXXX_tX.XXX.jpg
        JPEG frames named with sequential index, segment ID, source frame number,
        and timestamp in seconds for downstream YOLO dataset splitting.
"""

import argparse
import json
from pathlib import Path
import cv2


def parse_in_play_segments(json_path: Path, video_duration: float) -> list[tuple[float, float]]:
    """
    Reads the state-transition JSON and returns a list of (start_sec, end_sec)
    tuples for every 'IN_PLAY' segment.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        events = json.load(f)

    # Ensure events are sorted chronologically
    events.sort(key=lambda e: float(e["timestamp"]))

    segments = []
    in_play_start = None

    for event in events:
        t = float(event["timestamp"])
        state = event["state"]

        if state == "IN_PLAY" and in_play_start is None:
            in_play_start = t
        elif state == "NOT_IN_PLAY" and in_play_start is not None:
            if t > in_play_start:
                segments.append((in_play_start, t))
            in_play_start = None

    # If the video ends while still IN_PLAY, close the segment at video_duration
    if in_play_start is not None and video_duration > in_play_start:
        segments.append((in_play_start, video_duration))

    return segments


def extract_frames(
    video_path: Path,
    output_folder: Path,
    annotations_path: Path,
    target_fps: float | None = None,
    jpeg_quality: int = 95,
) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / native_fps if native_fps > 0 else 0.0

    segments = parse_in_play_segments(annotations_path, duration_sec)
    if not segments:
        print("No IN_PLAY segments found in annotations. Nothing to extract.")
        cap.release()
        return

    output_folder.mkdir(parents=True, exist_ok=True)
    min_frame_interval = (1.0 / target_fps) if target_fps else 0.0

    print(f"Video: {video_path.name} ({native_fps:.2f} FPS, {duration_sec:.2f}s)")
    print(f"Found {len(segments)} IN_PLAY segments. Extracting to '{output_folder}'...")

    saved_count = 0

    for seg_idx, (start_sec, end_sec) in enumerate(segments):
        start_frame = max(0, int(start_sec * native_fps))
        end_frame = min(total_frames - 1, int(end_sec * native_fps))

        # Jump directly to the start of the segment
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        last_saved_time = -1.0

        for frame_idx in range(start_frame, end_frame + 1):
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / native_fps

            # Guard against slight seek inaccuracies
            if t_sec < start_sec:
                continue
            if t_sec > end_sec:
                break

            # Optional FPS downsampling
            if target_fps and last_saved_time >= 0 and (t_sec - last_saved_time) < (min_frame_interval - 1e-6):
                continue

            # Matches regexes in dataset builder: _seg(\d+)_ and _t(\d+(?:\.\d+)?)\.jpg
            filename = f"frame_{saved_count:06d}_seg{seg_idx:03d}_f{frame_idx:07d}_t{t_sec:.3f}.jpg"
            out_path = output_folder / filename

            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            saved_count += 1
            last_saved_time = t_sec

        print(f"  Segment {seg_idx:03d}: {start_sec:.3f}s -> {end_sec:.3f}s (total saved: {saved_count})")

    cap.release()
    print(f"Done! Extracted {saved_count} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="Extract video frames only during 'IN_PLAY' segments defined in a JSON file."
    )
    parser.add_argument(
        "video",
        type=Path,
        help="Path to the input .mp4 video file (required)",
    )
    parser.add_argument(
        "--output-folder",
        "-o",
        type=Path,
        required=True,
        help="Directory where extracted frames will be saved (required)",
    )
    parser.add_argument(
        "--input-file",
        "-i",
        type=Path,
        default=Path("annotations/annotations.json"),
        help="Path to the JSON annotations file (default: annotations/annotations.json)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional target extraction FPS (default: extract every native frame in segment)",
    )

    args = parser.parse_args()
    extract_frames(
        video_path=args.video,
        output_folder=args.output_folder,
        annotations_path=args.input_file,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()