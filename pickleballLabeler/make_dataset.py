"""
make_dataset.py
===============
SUMMARY
-------
Converts the hand-labeled pickleball CSVs into a YOLOv8-ready dataset,
including NEGATIVE frames (frames where no ball was labeled).

Input (per video):
  - a CSV with pixel-space boxes:
      frame_file,timestamp_sec,label,x1,y1,x2,y2,cx,cy,box_size
  - a folder of extracted frames (the jpgs named in the CSV, plus the frames
    that were skipped because no ball was marked)

Output (in ./yolo_dataset):
  yolo_dataset/
    images/train, images/val      <- copied frames
    labels/train, labels/val      <- one .txt per frame:
                                       positive: "0 xc yc w h" (normalized 0-1)
                                       negative: EMPTY file (= "no ball here")
    data.yaml                     <- config file passed to model.train(data=...)
  neg_review/                     <- random sample of chosen negatives, for you
                                     to eyeball (see REVIEW_SAMPLE)

Key design choices:
  - 80/20 split done CHRONOLOGICALLY inside each video: the first 80% of each
    clip's labeled frames -> train, the last 20% -> val. A random per-frame
    split would leak (neighboring frames are nearly identical), so instead we
    cut each clip at one point and also drop GAP_SEC seconds of frames just
    before the cut so no train frame sits right next to a val frame.
    The cut point is computed from the LABELED rows only, exactly as before,
    so the positive train/val frames are identical to the previous dataset and
    old vs new model results stay comparable.
  - Trade-off: val shares courts/cameras/lighting with train, so it is less
    independent than holding out a whole video.
  - NEGATIVES: any frame in the frames folder with no CSV row is a candidate
    negative. It gets an empty label file, which Ultralytics treats as pure
    background (any detection on it counts as a false positive). No extra
    "no ball" class is needed.
  - Skipped frames are not all truly ball-free: the ball may be visible but
    blurry/tiny and just wasn't labeled. Labeling those as negatives would
    teach the model to ignore hard balls. So a candidate is only kept if it is
    at least NEG_MIN_DIST_SEC away from every labeled frame.
  - Negatives follow the same chronological rule as positives (same cut, same
    GAP_SEC buffer), so negatives also land in val and can measure false
    positives.
  - Negatives are capped per split (NEG_RATIO, as a fraction of that split's
    positives). Val gets a larger share than train because val negatives only
    measure false positives; they never influence training.
  - Negatives come from two places: (1) skipped frames inside the frames_out
    folders (filtered by distance, above), and (2) the extra dead-time frames
    from extractNegatives.py (folders listed in NEG_DIRS). Dead-time frames are
    cleaner, so when a split has more candidates than its cap, they are kept
    first.
  - The val POSITIVE frame list is saved to val_frames.txt (unchanged format,
    so compare_models.py keeps working). Val negatives go to a separate
    val_neg_frames.txt.
  - Filenames are prefixed with the video name so frames from different
    videos can't overwrite each other.
  - Assumes ONE ball per frame. If a frame has several rows, the later row
    overwrites the earlier label file (see the write_text call below).
  - yolo_dataset/ is wiped and rebuilt on every run (it is generated output),
    including stale labels/*.cache files that Ultralytics would otherwise reuse.

Usage:  python make_dataset.py   (run from the pickleballLabeler folder)
"""

import csv                      # read the label CSVs
import random                   # sample negatives reproducibly
import re                       # pull the timestamp out of frame filenames
import shutil                   # copy image files into the dataset folder
from bisect import bisect_left  # fast "nearest labeled time" lookup
from pathlib import Path        # clean cross-platform path handling (Windows-safe)
from PIL import Image           # read each image's width/height for normalization

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent        # folder this script lives in
OUT = ROOT / "yolo_data_and_models" / "yolo_dataset"         # where the finished dataset will be written
REVIEW_DIR = ROOT / "negatives_frames"    # sample of negatives to eyeball

# Map each video name -> (its labels CSV, its extracted-frames folder).
# Add a new video here when you label more footage.
VIDEOS = {
    "Johns-Tardio":  ("labels/labels_Johns-Tardio.csv",  "frames_out/frames_out_Johns-Tardio"),
    "Sock-Hovenir":  ("labels/labels_Sock-Hovenir.csv",  "frames_out/frames_out_Sock-Hovenir"),
    "Waters-Bright": ("labels/labels_Waters-Bright.csv", "frames_out/frames_out_Waters-Bright"),
}

# Fraction of each video (by time) that goes to train; the rest is val.
TRAIN_FRAC = 0.80

# Seconds of frames dropped just before the train/val cut, so train and val
# frames are never near-duplicates of each other.
GAP_SEC = 2.0

# --- negatives ---
INCLUDE_NEGATIVES = True   # False reproduces the old positives-only dataset
NEG_MIN_DIST_SEC = 0.3     # skipped frame must be at least ~2 frames (0.33s) from any
                           # labeled frame; 0.5 = 3 frames (safer), 0 disables
NEG_RATIO = {"train": 0.15,   # max negatives as a fraction of positives, per split
             "val":   0.35}   # val is higher: it exists to measure false positives

# Extra negative frames extracted from NOT_IN_PLAY gaps by extractNegatives.py.
# Videos missing from this dict simply use skipped frames only.
NEG_DIRS = {
    "Johns-Tardio":  "frames_neg_Johns-Tardio",
    "Sock-Hovenir":  "frames_neg_Sock-Hovenir",
    "Waters-Bright": "frames_neg_Waters-Bright",
}
REVIEW_SAMPLE = 40         # how many negatives to copy into neg_review/ (0 = none)
SEED = 42                  # makes the negative sampling repeatable

SPLITS = ["train", "val"]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def clamp(v, lo=0.0, hi=1.0):
    """Keep a value inside [lo, hi]. Guards against boxes that poke slightly
    outside the image, since YOLO labels must be normalized to 0-1."""
    return max(lo, min(hi, v))


def frame_time(name):
    """Timestamp in seconds from a frame filename, e.g.
    frame_000012_seg000_f0000132_t4.400.jpg -> 4.4"""
    return float(re.search(r"_t(\d+(?:\.\d+)?)\.\w+$", name).group(1))


def split_for(t, cut_t):
    """Which split a frame at time t belongs to, or None if it falls in the
    buffer zone just before the cut (dropped to prevent train/val leakage)."""
    if t >= cut_t:
        return "val"
    if t >= cut_t - GAP_SEC:
        return None
    return "train"


def dist_to_nearest(t, sorted_times):
    """Distance in seconds from t to the closest labeled frame time."""
    i = bisect_left(sorted_times, t)
    near = []
    if i > 0:
        near.append(abs(t - sorted_times[i - 1]))
    if i < len(sorted_times):
        near.append(abs(t - sorted_times[i]))
    return min(near)


# ---------------------------------------------------------------------------
# STEP 1: create a fresh output folder structure
# ---------------------------------------------------------------------------

# Wipe old generated data so stale images, labels, and .cache files from a
# previous run can't leak into this one.
for sub in ("images", "labels"):
    shutil.rmtree(OUT / sub, ignore_errors=True)
shutil.rmtree(REVIEW_DIR, ignore_errors=True)

for split in SPLITS:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# STEP 2: per video, split chronologically, convert rows to YOLO labels, copy images
# ---------------------------------------------------------------------------

counts = {"train": 0, "val": 0}       # positive images written per split
val_list = []                         # "video/frame_file" entries (positives), for compare_models.py
neg_pool = {"train": [], "val": []}   # candidates: (video, image path, from_gap_dir), filled below

for vid, (csv_path, frames_dir) in VIDEOS.items():
    frames_dir = ROOT / frames_dir    # absolute path to this video's frames

    # Read all rows and sort by time so the split is chronological.
    with open(ROOT / csv_path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["timestamp_sec"]))

    # Cut point: the first val frame is at index int(TRAIN_FRAC * N).
    # Computed from labeled rows only (same as the original script).
    cut_t = float(rows[int(TRAIN_FRAC * len(rows))]["timestamp_sec"])

    # --- positives: frames that have a CSV row -----------------------------
    for row in rows:
        t = float(row["timestamp_sec"])
        split = split_for(t, cut_t)
        if split is None:
            continue                  # buffer zone: drop to prevent train/val leakage

        src = frames_dir / row["frame_file"]

        # Skip rows whose image is missing (e.g., frames deleted or renamed)
        if not src.exists():
            print("missing:", src)
            continue

        # Need the real image size to convert pixels -> normalized values
        W, H = Image.open(src).size

        # Pixel corners of the box from the CSV
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))

        # YOLO format: center x/y and width/height, each divided by image
        # width or height so everything lies between 0 and 1.
        xc = clamp(((x1 + x2) / 2) / W)   # box center x
        yc = clamp(((y1 + y2) / 2) / H)   # box center y
        w  = clamp((x2 - x1) / W)         # box width
        h  = clamp((y2 - y1) / H)         # box height

        # Prefix with video name so identical frame names from different
        # videos don't collide in the shared images/ folder.
        stem = f"{vid}__{src.stem}"

        # Copy the image into the dataset
        shutil.copy(src, OUT / "images" / split / f"{stem}{src.suffix}")

        # Write the label file: "<class> xc yc w h". Class 0 = ball.
        # NOTE: write_text overwrites; if a frame can contain multiple
        # balls, switch this to append mode.
        (OUT / "labels" / split / f"{stem}.txt").write_text(
            f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
        )
        counts[split] += 1
        if split == "val":
            val_list.append(f"{vid}/{row['frame_file']}")

    # --- negative candidates: frames in the folder with NO CSV row ---------
    if INCLUDE_NEGATIVES:
        labeled_names = {r["frame_file"] for r in rows}
        labeled_times = sorted(float(r["timestamp_sec"]) for r in rows)

        # (folder, is_dead_time_folder): the frames_out folder first, then the
        # extractNegatives.py folder if one exists for this video.
        sources = [(frames_dir, False)]
        if vid in NEG_DIRS and (ROOT / NEG_DIRS[vid]).exists():
            sources.append((ROOT / NEG_DIRS[vid], True))

        for folder, from_gap in sources:
            for img in sorted(folder.glob("frame_*.jpg")):
                if img.name in labeled_names:
                    continue                                  # it's a positive
                t = frame_time(img.name)
                split = split_for(t, cut_t)
                if split is None:
                    continue                                  # buffer zone
                if dist_to_nearest(t, labeled_times) < NEG_MIN_DIST_SEC - 1e-6:
                    continue                                  # too close to a labeled ball: may be a missed ball
                neg_pool[split].append((vid, img, from_gap))

# --- negatives: cap per split, then write empty label files ----------------
random.seed(SEED)
neg_counts = {"train": 0, "val": 0}
val_neg_list = []
chosen_all = []

for split in SPLITS:
    pool = neg_pool[split]
    random.shuffle(pool)
    pool.sort(key=lambda x: not x[2])                     # stable: dead-time frames first, order within group stays random
    keep = pool[:int(counts[split] * NEG_RATIO[split])]   # cap per split

    for vid, img, _ in keep:
        stem = f"{vid}__{img.stem}"
        shutil.copy(img, OUT / "images" / split / f"{stem}{img.suffix}")
        # Empty label file = background-only image. No "no ball" class needed.
        (OUT / "labels" / split / f"{stem}.txt").write_text("")
        neg_counts[split] += 1
        chosen_all.append((vid, img))
        if split == "val":
            val_neg_list.append(f"{vid}/{img.name}")

    n_gap = sum(1 for x in pool if x[2])
    print(f"{split}: {len(pool)} negative candidates ({n_gap} from dead time), kept {len(keep)}")

# Save which frames are in val so compare_models.py evaluates the same ones.
# val_frames.txt stays positives-only (same as before); negatives go separately.
(ROOT / "val_frames.txt").write_text("\n".join(val_list))
(ROOT / "val_neg_frames.txt").write_text("\n".join(val_neg_list))

# Copy a random sample of the chosen negatives somewhere easy to flip through,
# so you can confirm there is truly no ball in them.
if REVIEW_SAMPLE and chosen_all:
    REVIEW_DIR.mkdir(exist_ok=True)
    for vid, img in random.sample(chosen_all, min(REVIEW_SAMPLE, len(chosen_all))):
        shutil.copy(img, REVIEW_DIR / f"{vid}__{img.name}")

# ---------------------------------------------------------------------------
# STEP 3: write data.yaml (tells Ultralytics where the data and classes are)
# ---------------------------------------------------------------------------

(OUT / "data.yaml").write_text(
    f"path: {OUT.as_posix()}\n"      # dataset root (forward slashes work on Windows)
    f"train: images/train\n"         # training images, relative to path
    f"val: images/val\n"             # validation images, relative to path
    f"names:\n"
    f"  0: ball\n"                   # single class
)

# Quick sanity check: positives and negatives that ended up in each split
print("positives:", counts)
print("negatives:", neg_counts)
for split in SPLITS:
    cap_n = int(counts[split] * NEG_RATIO[split])
    if INCLUDE_NEGATIVES and neg_counts[split] < cap_n:
        print(f"NOTE: {split} has {neg_counts[split]} negatives but the cap allows {cap_n}. "
              f"Extract more with extractNegatives.py (smaller --step-sec) if you want more.")
        