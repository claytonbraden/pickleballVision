#!/usr/bin/env python3
"""
fp_eval.py
==========
SUMMARY
-------
Counts false positives for one or more YOLO weights on the val images in
yolo_dataset, at several confidence thresholds.

Every val positive has exactly one labeled ball, so any detection that is not
on that ball is a known false positive. Val images with an empty label file
(negatives), if any exist, count every detection as a false positive.

A detection is a true positive if its center is within max(--tol pixels, the
labeled ball's radius) of an unmatched labeled ball center. Boxes are tiny, so
IoU is too jumpy to use; the radius term keeps big balls from being judged too
strictly.

Usage:
  python fp_eval.py --weights runs/baseline/weights/best.pt runs/negatives/weights/best.pt
  python fp_eval.py --weights best.pt --imgsz 960 --tol 12 --batch 4

Use the same --imgsz you trained with.

Columns:
  TP / FP / FN   totals over all val images
  prec / recall  TP/(TP+FP), TP/(TP+FN)
  FP/img         false positives per val image
  img%FP         share of val images with at least one false positive
"""

import argparse
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}
THRESHOLDS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.75]


def load_gt_centers(label_path, W, H):
    """Labeled balls as (cx, cy, radius) in pixels. Empty/missing file -> []."""
    balls = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                bw, bh = float(parts[3]) * W, float(parts[4]) * H
                balls.append((float(parts[1]) * W, float(parts[2]) * H, max(bw, bh) / 2))
    return balls


def match(dets, gts, tol):
    """dets: [(cx, cy, conf)] sorted by conf desc; gts: [(cx, cy, radius)].
    A detection matches the nearest unmatched ball whose center is within
    max(tol, that ball's radius). Returns (tp, fp, fn)."""
    unmatched = list(range(len(gts)))
    tp = fp = 0
    for cx, cy, _ in dets:
        best, best_d = None, float("inf")
        for gi in unmatched:
            gx, gy, gr = gts[gi]
            d = ((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5
            if d <= max(tol, gr) and d < best_d:
                best, best_d = gi, d
        if best is None:
            fp += 1
        else:
            tp += 1
            unmatched.remove(best)
    return tp, fp, len(unmatched)


def summarize(per_image, thr, tol):
    """per_image: [{'dets': [(cx,cy,conf)], 'gts': [(cx,cy)]}]. Metrics at conf >= thr."""
    TP = FP = FN = imgs_fp = 0
    for item in per_image:
        dets = sorted((d for d in item["dets"] if d[2] >= thr), key=lambda d: -d[2])
        tp, fp, fn = match(dets, item["gts"], tol)
        TP += tp; FP += fp; FN += fn
        imgs_fp += fp > 0
    n = max(len(per_image), 1)
    return {
        "TP": TP, "FP": FP, "FN": FN,
        "prec": TP / (TP + FP) if TP + FP else float("nan"),
        "recall": TP / (TP + FN) if TP + FN else float("nan"),
        "fp_per_img": FP / n,
        "img_fp_pct": 100 * imgs_fp / n,
    }


def collect(weights, images, labels_dir, imgsz, batch=8, floor_conf=0.05):
    from ultralytics import YOLO          # imported here so the helpers above are testable alone
    model = YOLO(weights)
    per_image = []
    paths = [str(p) for p in images]
    # Feed the model a few images at a time. Passing the whole list at once can
    # be run as ONE giant batch and blow past GPU memory.
    for i in range(0, len(paths), batch):
        results = model.predict(source=paths[i:i + batch], imgsz=imgsz, batch=batch,
                                conf=floor_conf, max_det=10, verbose=False)
        for r in results:
            H, W = r.orig_shape
            gts = load_gt_centers(labels_dir / (Path(r.path).stem + ".txt"), W, H)
            xywh = r.boxes.xywh.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            dets = [(float(x), float(y), float(c)) for (x, y, _, _), c in zip(xywh, conf)]
            per_image.append({"dets": dets, "gts": gts})
    return per_image


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data-dir", default="yolo_dataset")
    ap.add_argument("--split", default="val", help="subfolder of images/ and labels/ to score (val, test)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8, help="images per forward pass (lower if you run out of GPU memory)")
    ap.add_argument("--tol", type=float, default=12.0, help="match distance in pixels")
    args = ap.parse_args()

    root = Path(args.data_dir)
    img_dir, lbl_dir = root / "images" / args.split, root / "labels" / args.split
    if not img_dir.is_dir():
        raise SystemExit(f"Image folder not found: {img_dir}  (check --data-dir and --split)")
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No val images in {img_dir}")

    # Every val image should have a label file (negatives get an EMPTY one), so
    # a missing file means the labels are in the wrong place, not "no ball".
    missing = [p.name for p in images if not (lbl_dir / (p.stem + ".txt")).exists()]
    if len(missing) == len(images):
        raise SystemExit(f"None of the {len(images)} val images has a label file in {lbl_dir}. "
                         f"Expected e.g. {lbl_dir / (images[0].stem + '.txt')}")
    if missing:
        print(f"WARNING: {len(missing)} of {len(images)} val images have no label file in {lbl_dir}; "
              f"they are being counted as empty frames.")

    for w in args.weights:
        per_image = collect(w, images, lbl_dir, args.imgsz, args.batch)
        n_neg = sum(1 for it in per_image if not it["gts"])
        print(f"\n{w}   ({len(per_image)} {args.split} images, {n_neg} with no ball)")
        print(f"{'conf':>5} {'TP':>5} {'FP':>5} {'FN':>5} {'prec':>6} {'recall':>6} {'FP/img':>7} {'img%FP':>7}")
        for thr in THRESHOLDS:
            m = summarize(per_image, thr, args.tol)
            print(f"{thr:>5.2f} {m['TP']:>5} {m['FP']:>5} {m['FN']:>5} "
                  f"{m['prec']:>6.3f} {m['recall']:>6.3f} {m['fp_per_img']:>7.3f} {m['img_fp_pct']:>6.1f}%")
        empties = [it for it in per_image if not it["gts"]]
        if empties:
            print(f"  empty frames only ({len(empties)}):")
            for thr in THRESHOLDS:
                m = summarize(empties, thr, args.tol)
                print(f"  {thr:>5.2f}  FP {m['FP']:>4}   img%FP {m['img_fp_pct']:>5.1f}%")


if __name__ == "__main__":
    main()