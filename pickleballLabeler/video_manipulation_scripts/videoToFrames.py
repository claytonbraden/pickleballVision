"""
Quick script to extract frames from a video at a specified FPS.

Requirements:
    - pip install opencv-python
    - Location of input video.mp4
    - Start time in seconds (optional), default is 0
    - End time in seconds (optional), default is end of video
    - Frames per second (optional), default is 10
    - Output folder (optional), default is ../frames_out/frames_out_<video_name>

Usage:
    python videoToFrames.py "match.mp4"  --> will get frames from start of video to end of video, at lowest possible FPS, into folder frames_out


    python videoToFrames.py "match.mp4" --start_second 10 --end_second 30 --frames_per_second 5 --output_folder "../static/frames"

Output:
    - Extracted JPG images
    - Sequentially numbered frame files (frame_000000.jpg, frame_000001.jpg, ...)
    - Default output directory: ../frames_out/frames_out_<video_name>

Notes:
    - If frames_per_second is 0, uses the video's native FPS.
    - If requested FPS exceeds source FPS, uses source FPS.
    - Does not duplicate frames.
"""

import argparse
import cv2
import os


def extract_frames(video_path, start_second, end_second, frames_per_second, output_folder):
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    video_fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps

    # Default end time is the end of the video
    if end_second is None:
        end_second = video_duration

    if start_second < 0 or end_second > video_duration or start_second >= end_second:
        raise ValueError(
            f"Invalid time range. Video duration: {video_duration:.2f} seconds"
        )

    # Use the video's native FPS if the requested FPS is non-positive
    if frames_per_second <= 0:
        frames_per_second = video_fps

    os.makedirs(output_folder, exist_ok=True)

    # Calculate frame interval
    frame_interval = max(1, round(video_fps / frames_per_second))

    start_frame = int(start_second * video_fps)
    end_frame = int(end_second * video_fps)

    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_number = start_frame
    saved_count = 0

    print(f"Video FPS: {video_fps:.2f}")
    print(f"Extracting at: {video_fps / frame_interval:.2f} FPS")
    print(f"Time range: {start_second:.2f}s - {end_second:.2f}s")
    print(f"Output folder: {output_folder}")

    while frame_number < end_frame:
        success, frame = video.read()

        if not success:
            break

        if (frame_number - start_frame) % frame_interval == 0:
            output_path = os.path.join(
                output_folder,
                f"frame_{saved_count:06d}.jpg"
            )

            cv2.imwrite(output_path, frame)
            saved_count += 1

        frame_number += 1

    video.release()

    print(f"\nExtraction complete! Saved {saved_count} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from a video at a specified FPS."
    )

    parser.add_argument(
        "video",
        help="Path to the input video.mp4"
    )

    parser.add_argument(
        "--start_second",
        type=float,
        default=0,
        help="Starting timestamp in seconds (default: 0)"
    )

    parser.add_argument(
        "--end_second",
        type=float,
        default=None,
        help="Ending timestamp in seconds (default: end of video)"
    )

    parser.add_argument(
        "--frames_per_second",
        type=float,
        default=10,
        help="Frames to extract per second (default: 10; use 0 for native FPS)"
    )

    parser.add_argument(
        "--output_folder",
        default=None,
        help="Output folder (default: ../frames_out/frames_out_<video_name>)"
    )

    args = parser.parse_args()

    video_name = os.path.splitext(os.path.basename(args.video))[0]

    output_folder = args.output_folder

    if output_folder is None:
        output_folder = os.path.join(
            "..",
            "frames_out",
            f"frames_out_{video_name}"
        )

    extract_frames(
        args.video,
        args.start_second,
        args.end_second,
        args.frames_per_second,
        output_folder
    )


if __name__ == "__main__":
    main()
