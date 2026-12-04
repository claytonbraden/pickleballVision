"""
train.py
========
SUMMARY
-------
Fine-tunes a pretrained YOLOv8 model on the pickleball dataset produced by
make_dataset.py. Starts from COCO-pretrained weights (transfer learning), so
it needs far less data and time than training from scratch.

Outputs go to pickleball/ft_v1/:
  weights/best.pt   <- checkpoint with the best validation mAP (use this one)
  weights/last.pt   <- most recent epoch (for resuming)
  results.csv, plots, val_batch*_pred.jpg  <- curves and prediction previews

Usage:  python train.py   (run from the pickleballLabeler folder)

Before running, confirm the GPU is visible:
  python -c "import torch; print(torch.cuda.is_available())"
If False, torch is CPU-only and training will be extremely slow.
"""

from ultralytics import YOLO


# The __main__ guard is REQUIRED on Windows: the dataloader spawns worker
# processes that re-import this file, and without the guard they'd each
# try to start training again.
if __name__ == "__main__":

    # Load pretrained weights. "m" balances accuracy and speed; "x" (your
    # baseline size) is likely overkill for ~2k images. Try "s" if you need
    # more speed, "l" if you have VRAM to spare.
    model = YOLO("yolo_data_and_models/yolo_models/yolov8m.pt")

    model.train(
        data="yolo_data_and_models/yolo_dataset/data.yaml",  # dataset config from make_dataset.py

        epochs=100,        # max passes over the training set
        patience=25,       # stop early if val metrics don't improve for 25 epochs

        imgsz=1280,        # input resolution. Biggest lever for tiny objects:
                           # a 12-24 px ball can vanish at the default 640.
        batch=4,           # images per step. Lower (4, 2) if you hit CUDA out-of-memory.

        close_mosaic=15,   # disable mosaic augmentation for the last 15 epochs so the
                           # model finishes on realistic, un-stitched frames
        fliplr=0.5,        # 50% chance of horizontal flip (court is symmetric, safe)
        flipud=0.0,        # never flip upside-down (unrealistic for a ball in play)

        project="models",  # parent output folder
        name="v1.3",          # run name; change for each experiment (ft_v2, ...)
    )
    