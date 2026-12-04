#Simple script to break a video into video segments
#Used for the rally tracking
#In this specific program, video is being breaken down into video segments of single points


import cv2
import os

# Input video
VIDEO_PATH = "../static/Johns-Tardio.mp4"

# Output directory
OUTPUT_DIR = "Johns-Tardio_segment_videos"

# Segments: (start_time, stop_time) in seconds
SEGMENTS = [
    (0, 10),
    (18, 26),
    (33, 45),
    (53, 63),
    (73, 77),
    (85, 98),
    (104, 112),
    (121, 128),
    (138, 159),
    (167, 179),
    (188, 198),
    (207, 218),
    (228, 235),
    (244, 255),
    (269, 284),
    (290, 298),
    (303, 319),
    (324, 333),
    (360, 369),
    (375, 399),
    (407, 423),
    (454, 468),
    (478, 489),
    (499, 508),
    (513, 524),
    (529, 546),
    (575, 588),
    (602, 614),
    (622, 631),
    (638, 649),
    (911, 919),
    (927, 979),
    (1196, 1206),
    (1223, 1228),
    (1234, 1242),
    (1501, 1534),
    (1548, 1556),
    (1782, 1797),
    (1803, 1808),
    (1829, 1839),
    (1847, 1855),
    (1865, 1875),
    (2090, 2097),
    (2103, 2110),
    (2118, 2126),
    (2131, 2145),
    (2990, 2998),
    (3009, 3020),
    (3027, 3036),
    (3045, 3079),
    (3296, 3310),
    (3318, 3331),
    (3342, 3350),
    (3362, 3370),
    (3599, 3602),
    (3610, 3622),
    (3628, 3646),
    (3658, 3705),
    (3712, 3718),
    (4196, 4232),
    (4498, 4517),
    (4530, 4539),
    (4546, 4569)
]


def split_video():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = total_frames / fps

    print(f"Video duration: {duration:.2f} seconds")
    print(f"FPS: {fps}")
    print(f"Resolution: {width}x{height}")

    for index, (start_time, stop_time) in enumerate(SEGMENTS, start=1):

        if start_time >= duration:
            print(f"Skipping clip {index}: Start time exceeds video duration.")
            continue

        stop_time = min(stop_time, duration)

        start_frame = int(start_time * fps)
        stop_frame = int(stop_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        output_path = os.path.join(
            OUTPUT_DIR,
            f"clip_{index:03d}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        frame_number = start_frame

        while frame_number < stop_frame:
            ret, frame = cap.read()

            if not ret:
                break

            writer.write(frame)
            frame_number += 1

        writer.release()

        print(
            f"Created clip {index:02d}: "
            f"{start_time}s - {stop_time}s"
        )

    cap.release()
    print("\nFinished splitting video!")


if __name__ == "__main__":
    split_video()
