#!/usr/bin/env python3
"""
scoreHits.py
============
SUMMARY
-------
Scores the hit counts from countHits.py against your hand counts.

Truth file (CSV, one row per clip; the clip name must match the folder/file name used by
countHits.py, i.e. the name in hit_counts.csv):
    clip,hits,times
    point01,7,"1.20 2.05 3.10 3.95 5.00 5.90 6.85"
    point02,4,
  * `hits` is your count. It may be blank if `times` is given (the count is then len(times)).
  * `times` (seconds from the start of the clip, separated by spaces or semicolons) is
    optional but strongly recommended: a count can be right for the wrong reasons
    (one false hit cancels one missed hit). With times you also get event precision/recall.
  * Decide beforehand whether the serve counts, and count it the same way in both places
    (countHits.py counts it unless you pass --skip-first).

Reported:
  exact      share of clips where the predicted count equals yours
  within 1   share of clips off by at most one hit
  MAE / bias mean absolute error / mean signed error (pred - truth; negative = undercounting)
  events     with times: precision, recall, F1 of individual hits (a predicted hit matches
             one of yours if it is within --tol seconds)

--halves splits the clips (sorted by name, alternating) into a "tune" half and a "test"
half and reports both: adjust countHits.py settings looking only at the tune half, then
report the test half.

Usage:
    python scoreHits.py --pred hits_out\\hit_counts.csv --truth hand_counts.csv
    python scoreHits.py --pred hits_out\\hit_counts.csv --truth hand_counts.csv --halves --tol 0.3
"""

import argparse
import csv
import re

import numpy as np


def parse_times(s):
    return sorted(float(x) for x in re.split(r"[;\s,]+", (s or "").strip()) if x)


def read_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match_events(pred, truth, tol):
    """Greedy one-to-one matching of times within tol seconds. Returns (tp, fp, fn)."""
    free = list(pred)
    tp = 0
    for t in truth:
        if not free:
            break
        j = int(np.argmin([abs(t - p) for p in free]))
        if abs(t - free[j]) <= tol:
            tp += 1
            free.pop(j)
    return tp, len(pred) - tp, len(truth) - tp


def summarize(rows, tol, label):
    if not rows:
        print(f"\n[{label}] no clips")
        return
    err = np.array([r["pred"] - r["truth"] for r in rows])
    print(f"\n[{label}] {len(rows)} clips")
    print(f"  exact match:   {np.mean(err == 0):.0%}  ({int((err == 0).sum())}/{len(rows)})")
    print(f"  within +-1:    {np.mean(np.abs(err) <= 1):.0%}")
    print(f"  mean abs error {np.abs(err).mean():.2f} hits   bias {err.mean():+.2f} (pred - truth)")
    ev = [r for r in rows if r["truth_times"]]
    if ev:
        tp = fp = fn = 0
        for r in ev:
            a, b, c = match_events(r["pred_times"], r["truth_times"], tol)
            tp, fp, fn = tp + a, fp + b, fn + c
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        print(f"  events ({len(ev)} clips with times, tol {tol}s): precision {p:.2f}  recall {rc:.2f}  F1 {f1:.2f}"
              f"   [TP {tp}, false hits {fp}, missed hits {fn}]")
    else:
        print("  events: no times in the truth file, so no event-level scores")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="hit_counts.csv from countHits.py")
    ap.add_argument("--truth", required=True, help="your hand counts (see top of this file)")
    ap.add_argument("--tol", type=float, default=0.25, help="seconds within which a predicted hit matches yours")
    ap.add_argument("--halves", action="store_true", help="report a tune half and a test half separately")
    args = ap.parse_args()

    pred = {r["clip"]: r for r in read_table(args.pred)}
    truth = {r["clip"]: r for r in read_table(args.truth)}
    only_pred, only_truth = sorted(set(pred) - set(truth)), sorted(set(truth) - set(pred))
    if only_pred:
        print("in predictions but not in your truth file:", only_pred)
    if only_truth:
        print("in your truth file but not predicted (clip name mismatch?):", only_truth)

    rows = []
    for clip in sorted(set(pred) & set(truth)):
        tt = parse_times(truth[clip].get("times"))
        n_true = int(truth[clip]["hits"]) if (truth[clip].get("hits") or "").strip() else len(tt)
        rows.append(dict(clip=clip, truth=n_true, pred=int(pred[clip]["hits"]), truth_times=tt,
                         pred_times=parse_times(pred[clip].get("hit_times"))))
    if not rows:
        raise SystemExit("no clips in common between the two files")

    print(f"\n{'clip':26s} {'truth':>5s} {'pred':>5s} {'diff':>5s}")
    for r in rows:
        d = r["pred"] - r["truth"]
        print(f"{r['clip']:26s} {r['truth']:5d} {r['pred']:5d} {d:+5d}" + ("" if d == 0 else "   <-- check its _hits.png"))

    if args.halves:
        summarize(rows[0::2], args.tol, "tune half (look at this while adjusting settings)")
        summarize(rows[1::2], args.tol, "test half (report this)")
    else:
        summarize(rows, args.tol, "all clips")


if __name__ == "__main__":
    main()
