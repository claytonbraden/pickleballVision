
import cv2
import os

video_path = "Johns-Tardio v Garnett-Frazier.mp4"
output_folder = "frames_out_Johns-Tardio_testSet"

# Extract every 5 frames
frame_step = 5

# Start a new segment after a gap of 2 seconds
segment_gap = 2.0

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise RuntimeError("Invalid video FPS.")

frame_number = 0
saved_count = 0
segment_number = 0
last_saved_time = None

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % frame_step == 0:
        timestamp = frame_number / fps

        if (last_saved_time is not None and
                timestamp - last_saved_time > segment_gap):
            segment_number += 1

        filename = (
            f"frame_{saved_count:06d}_"
            f"seg{segment_number:03d}_"
            f"f{frame_number:07d}_"
            f"t{timestamp:.3f}.jpg"
        )

        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, frame)

        saved_count += 1
        last_saved_time = timestamp

    frame_number += 1

cap.release()

print(f"Extracted {saved_count} frames")
print(f"Segments: {segment_number + 1}")
print(f"FPS: {fps}")
print(f"Output: {output_folder}")
