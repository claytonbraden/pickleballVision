#!/usr/bin/env python3
"""
Quick script to download youtube video

Requirements:
    - pip install yt-dlp
    - Youtube link 
    - Output folder for video (optional), default is download

Usage:
    python videoDownloader.py --youtube_link "https://www.youtube.com/watch?v=VIDEO_ID" --output_path "../static"

Output CSV columns:
    frame_file, timestamp_sec, label, x1, y1, x2, y2, cx, cy, box_size
"""

#Quick script to download youtube video
#
#Video is sent to

import argparse
import yt_dlp


def download_video(youtube_link, output_path):
    ydl_options = {
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "outtmpl": f"{output_path}/%(title)s.%(ext)s",
    }

    try:
        with yt_dlp.YoutubeDL(ydl_options) as ydl:
            ydl.download([youtube_link])

        print("Download complete!")

    except Exception as error:
        print(f"Download failed: {error}")


def main():
    parser = argparse.ArgumentParser(
        description="Download a YouTube video"
    )

    parser.add_argument(
        "--youtube_link",
        required=True,
        help="YouTube video URL"
    )

    parser.add_argument(
        "--output_path",
        default="downloads",
        help="Output directory (default: downloads)"
    )

    args = parser.parse_args()

    download_video(args.youtube_link, args.output_path)


if __name__ == "__main__":
    main()
