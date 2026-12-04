#!/usr/bin/env python3
"""
runAllClips.py
==============
SUMMARY
-------
Runs the whole hit-counting chain on every clip in a folder:
  1. plotBall.py   tracks the ball in each clip      -> tracks\\clip_XXX\\ball_track.csv
  2. countHits.py  counts hits from all the tracks   -> hits_out\\hit_counts.csv (+ a picture per clip)
  3. scoreHits.py  compares with your hand counts    -> printed table and accuracy

Your hand-count CSV is read as is (comma- or tab-separated): it needs a column whose name
contains "clip" (the clip number) and one containing "rall", "hit" or "count" (your count).
A plain two-column hand_counts.csv (clip,hits) is written from it for scoreHits.py.

It is safe to stop and restart: clips that already have a ball_track.csv are skipped
(use --redo to track them again).

Run it from the ballPlotting folder (where plotBall.py lives):
    python runAllClips.py --limit 3          # try the first 3 clips
    python runAllClips.py                    # all of them
"""

import argparse
import csv
import io
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd):
    """Run a command, letting its output show live. Returns the exit code."""
    return subprocess.run([str(c) for c in cmd]).returncode


def build_truth(counts_csv, out_path, clip_names, skip_numbers):
    """Write clip,hits for the clips we processed, from the user's own table."""
    text = Path(counts_csv).read_text(encoding="utf-8-sig")
    first = text.splitlines()[0]
    delim = "\t" if first.count("\t") > first.count(",") else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    header = [h.strip().lower() for h in rows[0]]
    i_clip = next((i for i, h in enumerate(header) if "clip" in h), None)
    i_hits = next((i for i, h in enumerate(header) if any(k in h for k in ("rall", "hit", "count"))), None)
    if i_clip is None or i_hits is None:
        raise SystemExit(f"could not find the clip and count columns in {counts_csv}: header is {rows[0]}")
    wanted = set(clip_names)
    out = []
    for r in rows[1:]:
        digits_clip = "".join(ch for ch in (r[i_clip] if len(r) > i_clip else "") if ch.isdigit())
        digits_hits = "".join(ch for ch in (r[i_hits] if len(r) > i_hits else "") if ch.isdigit())
        if not digits_clip or not digits_hits:
            continue
        n = int(digits_clip)
        name = f"clip_{n:03d}"
        if name in wanted and n not in skip_numbers:
            out.append((name, int(digits_hits)))
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "hits"])
        w.writerows(out)
    return len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", default=str(Path("..") / "video_manipulation_scripts" / "Johns-Tardio_segment_videos"))
    ap.add_argument("--counts", default=None,
                    help="your hand-count CSV (default: the VideoClips_HitsCounted*.csv inside --clips-dir)")
    ap.add_argument("--model", default=str(Path("..") / "runs" / "detect" / "models" / "v1.2_negativesAdded" / "weights" / "best.pt"))
    ap.add_argument("--calib", default="court_calib.json")
    ap.add_argument("--hit-scripts", default=str(Path("..") / "hit_counter"),
                    help="folder holding countHits.py and scoreHits.py")
    ap.add_argument("--tracks-dir", default="tracks")
    ap.add_argument("--hits-dir", default="hits_out")
    ap.add_argument("--truth", default="hand_counts.csv", help="truth file this script writes")
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips")
    ap.add_argument("--skip-clips", type=int, nargs="*", default=[58, 59],
                    help="clip numbers left out of the scoring (bad clips)")
    ap.add_argument("--redo", action="store_true", help="track clips again even if a ball_track.csv exists")
    ap.add_argument("--with-video", action="store_true",
                    help="also write ball_map.mp4 for each clip (slower, bigger; useful to check the mapping)")
    ap.add_argument("--skip-first", action="store_true", help="do not count the first hit (serve)")
    args = ap.parse_args()

    clips_dir = Path(args.clips_dir)
    clips = sorted(clips_dir.glob("clip_*.mp4"))
    if args.limit:
        clips = clips[:args.limit]
    if not clips:
        raise SystemExit(f"no clip_*.mp4 files in {clips_dir.resolve()}")
    counts_csv = Path(args.counts) if args.counts else next(iter(sorted(clips_dir.glob("VideoClips_HitsCounted*.csv"))), None)
    if counts_csv is None or not counts_csv.exists():
        raise SystemExit("could not find your hand-count CSV: pass it with --counts")
    scripts = Path(args.hit_scripts)
    for need in (HERE / "plotBall.py", scripts / "countHits.py", scripts / "scoreHits.py"):
        if not need.exists():
            raise SystemExit(f"missing {need}")

    # ---- 1. track every clip
    tracks = Path(args.tracks_dir)
    failed, t_all = [], time.time()
    print(f"{len(clips)} clips; tracking into {tracks.resolve()}")
    for k, clip in enumerate(clips, 1):
        out = tracks / clip.stem
        if (out / "ball_track.csv").exists() and not args.redo:
            print(f"[{k}/{len(clips)}] {clip.stem}: already tracked, skipping")
            continue
        print(f"\n[{k}/{len(clips)}] {clip.stem}")
        t0 = time.time()
        cmd = [sys.executable, HERE / "plotBall.py", "--video", clip, "--model", args.model,
               "--calib", args.calib, "--step", 1, "--out-dir", out]
        if not args.with_video:
            cmd.append("--no-video")
        if run(cmd) != 0 or not (out / "ball_track.csv").exists():
            failed.append(clip.stem)
            print(f"!! tracking failed for {clip.stem}; continuing with the rest")
        else:
            print(f"   done in {time.time() - t0:.0f}s")
    print(f"\ntracking finished in {(time.time() - t_all) / 60:.1f} min; failed: {failed or 'none'}")

    # ---- 2. count hits (only the clips chosen above)
    names = {c.stem for c in clips}
    track_files = [tracks / n / "ball_track.csv" for n in sorted(names) if (tracks / n / "ball_track.csv").exists()]
    if not track_files:
        raise SystemExit("no tracks were produced, nothing to count")
    cmd = [sys.executable, scripts / "countHits.py", "--out-dir", args.hits_dir, "--tracks", *track_files]
    if args.skip_first:
        cmd.append("--skip-first")
    print("\n=== counting hits")
    if run(cmd) != 0:
        raise SystemExit("countHits.py failed")

    # ---- 3. score against your hand counts
    n_truth = build_truth(counts_csv, args.truth, names, set(args.skip_clips))
    print(f"\n=== scoring {n_truth} clips against {counts_csv.name} (clips {args.skip_clips} left out)")
    run([sys.executable, scripts / "scoreHits.py", "--pred", Path(args.hits_dir) / "hit_counts.csv",
         "--truth", args.truth, "--halves"])
    print(f"\nlook at {Path(args.hits_dir).resolve()}\\<clip>_hits.png for any clip that is off")


if __name__ == "__main__":
    main()