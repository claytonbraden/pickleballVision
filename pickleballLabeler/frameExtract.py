#!/usr/bin/env python3
"""
Extract every Nth frame from IN_PLAY segments of a pickleball video,
based on timestamp annotations, up to a max frame count.

Usage:
    python extract_inplay_frames.py --video match.mp4 --annotations annotations.json \
        --out-dir frames_out --frame-step 5 --max-frames 500

Outputs:
    frames_out/frame_000001_t12.345.jpg, ...
    frames_out/manifest.csv   (frame_file, timestamp_sec, frame_index, segment_id, segment_start, segment_end)
"""

import argparse
import json
import csv
import os
import sys

import cv2


def load_and_clean_annotations(json_path):
    with open(json_path, "r") as f:
        raw = json.load(f)

    # sort by timestamp defensively
    raw = sorted(raw, key=lambda x: x["timestamp"])

    # dedupe consecutive entries with the same state (keep the first)
    cleaned = []
    for entry in raw:
        if cleaned and cleaned[-1]["state"] == entry["state"]:
            continue
        cleaned.append(entry)

    return cleaned


def build_segments(cleaned):
    """
    Pair each IN_PLAY timestamp with the next timestamp in the cleaned list
    (whatever its state) as the segment end. This is defensive against
    missing/malformed NOT_IN_PLAY markers.
    """
    segments = []
    for i, entry in enumerate(cleaned):
        if entry["state"] != "IN_PLAY":
            continue
        start = entry["timestamp"]
        if i + 1 < len(cleaned):
            end = cleaned[i + 1]["timestamp"]
        else:
            end = None  # last segment runs to end of video; resolved later using video duration
        segments.append({"start": start, "end": end})
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--annotations", required=True, help="Path to annotations JSON")
    parser.add_argument("--out-dir", default="frames_out", help="Output directory for frames")
    parser.add_argument("--frame-step", type=int, default=5, help="Take every Nth frame within IN_PLAY segments")
    parser.add_argument("--max-frames", type=int, default=500, help="Stop after extracting this many frames")
    parser.add_argument("--jpg-quality", type=int, default=95, help="JPEG quality (0-100)")
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        print(f"ERROR: video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    cleaned = load_and_clean_annotations(args.annotations)
    segments = build_segments(cleaned)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: could not open video: {args.video}", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / fps if fps > 0 else None

    if fps <= 0:
        print("ERROR: could not determine FPS from video.", file=sys.stderr)
        sys.exit(1)

    print(f"Video FPS: {fps:.3f}, total frames: {total_frames}, duration: {video_duration:.2f}s")
    print(f"Found {len(segments)} IN_PLAY segment(s) after cleaning annotations.")

    # resolve open-ended last segment
    for seg in segments:
        if seg["end"] is None:
            seg["end"] = video_duration

    manifest_rows = []
    frame_count = 0
    done = False

    for seg_id, seg in enumerate(segments):
        if done:
            break

        start_frame = int(round(seg["start"] * fps))
        end_frame = int(round(seg["end"] * fps))
        end_frame = min(end_frame, total_frames - 1)

        if end_frame <= start_frame:
            continue

        frame_indices = range(start_frame, end_frame, args.frame_step)

        for frame_idx in frame_indices:
            if frame_count >= args.max_frames:
                done = True
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            timestamp_sec = frame_idx / fps
            filename = f"frame_{frame_count:06d}_seg{seg_id:03d}_f{frame_idx:07d}_t{timestamp_sec:.3f}.jpg"
            filepath = os.path.join(args.out_dir, filename)
            cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])

            manifest_rows.append({
                "frame_file": filename,
                "timestamp_sec": round(timestamp_sec, 3),
                "frame_index": frame_idx,
                "segment_id": seg_id,
                "segment_start": round(seg["start"], 3),
                "segment_end": round(seg["end"], 3),
            })

            frame_count += 1

        print(f"Segment {seg_id}: {seg['start']:.2f}s -> {seg['end']:.2f}s "
              f"({(seg['end']-seg['start']):.2f}s) | frames so far: {frame_count}")

    cap.release()

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frame_file", "timestamp_sec", "frame_index",
            "segment_id", "segment_start", "segment_end"
        ])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nDone. Extracted {frame_count} frames to '{args.out_dir}'.")
    print(f"Manifest written to '{manifest_path}'.")

    if frame_count < args.max_frames:
        print(f"NOTE: only {frame_count} frames were available across all IN_PLAY segments "
              f"at frame-step={args.frame_step}; requested max was {args.max_frames}. "
              f"Reduce --frame-step to get more frames.")


if __name__ == "__main__":
    main()