#!/usr/bin/env python3
"""
countHits.py
============
SUMMARY
-------
Counts paddle hits in a rally from the ball tracks written by plotBall.py
(ball_track.csv), with a rule-based method. No audio, no training.

WHY NOT "THE BALL'S Y REVERSES = A HIT"?
  The plotted court position is the ball's FLOOR PROJECTION, so the ball's height
  leaks into it. When the ball bounces, its rise/fall flips sign and can flip the
  plotted Y direction even though nobody hit it. Lob apexes can do the same.

THE RULE USED HERE
  1. CONTACT EVENTS. Find abrupt RELATIVE velocity changes ("kinks"): |change in
     velocity| divided by the ball's speed, measured in reference-view pixels (stable
     under camera moves). Relative, because the same hit makes a big pixel change near
     the camera and a small one far away (perspective). Hits and bounces both make
     kinks; so can noise. Being liberal here is fine, because step 3 filters them.
     Detection gaps also split the track, and a gap can hide a hit.
  2. FLIGHTS. Consecutive events/segment ends define flights. Each flight's direction
     is the sign of its change in court Y (along the court length), measured between
     its two ENDPOINTS, where the ball is low and the floor projection is most
     trustworthy. Flights shorter than --min-dy feet are "unclear" (sign 0) and ignored.
  3. HITS. A paddle hit sends the ball back the way it came, so a HIT is where the
     flight direction flips. Two guards keep bad flights out of the vote: a flight
     with an endpoint far outside the court is "unclear" (a ball above the camera's
     horizon has NO floor intersection, so its floor position is garbage), and a
     direction run shorter than --min-run-s is dropped (two flips within a quarter
     second are noise, not two hits). Bounces keep the direction. Extra (false) kinks inside a
     flight keep the direction too, so they cost nothing.
  hits = number of runs of same-direction flights. The first run is counted as a hit
  (the serve) unless you pass --skip-first.

KNOWN FAILURE MODES (look at the debug pictures to see which one bites)
  * Hit missed: two hits in a row with no tracked ball in between, or a flight too
    short (--min-dy) to show its direction, e.g. fast kitchen exchanges.
  * Extra hit: a false detection far from the ball, a ball tracked mid-air on both
    sides of a gap, or a flight whose floor-projected direction is distorted.
  * Net touches, mishits and the ball leaving the frame are not understood.
  Use plotBall.py with --step 1 (full frame rate); sparse tracks hide kinks.

Usage:
    python countHits.py --tracks-dir tracks              (folder of clip folders, each with ball_track.csv)
    python countHits.py --tracks tracks\\point01\\ball_track.csv tracks\\point02\\ball_track.csv
Outputs (in --out-dir, default hits_out): hit_counts.csv, hits_detail.csv, <clip>_hits.png
"""

import argparse
import csv
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- loading
def load_track(path):
    """Usable rows of a ball_track.csv: ball mapped to a court point and not flagged as a spike."""
    keys = ("t", "frame", "view", "rx", "ry", "cx", "cy")
    d = {k: [] for k in keys}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["ref_x"] == "" or r["court_x_ft"] == "" or r.get("spike", "0") == "1":
                continue
            d["t"].append(float(r["time_sec"])); d["frame"].append(int(r["frame"])); d["view"].append(r["view"])
            d["rx"].append(float(r["ref_x"])); d["ry"].append(float(r["ref_y"]))
            d["cx"].append(float(r["court_x_ft"])); d["cy"].append(float(r["court_y_ft"]))
    out = {k: np.array(v) for k, v in d.items()}
    order = np.argsort(out["t"], kind="stable") if len(out["t"]) else np.array([], int)
    return {k: v[order] for k, v in out.items()}


def segments(tr, max_gap_s, min_seg):
    """Index ranges (a, b) of continuous tracking: same view and no gap longer than max_gap_s."""
    n = len(tr["t"])
    cuts = [0] + [i for i in range(1, n) if tr["t"][i] - tr["t"][i - 1] > max_gap_s
                  or tr["view"][i] != tr["view"][i - 1]] + [n]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= min_seg]


# ---------------------------------------------------------------- 1. contact events (kinks)
def slope(t, v):
    """Least-squares slope of v against t (units per second)."""
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    return float((tc * (v - v.mean())).sum() / den) if den > 0 else 0.0


def rel_change_series(t, rx, ry, w, eps):
    """Relative velocity change at each sample: |v_after - v_before| / (|v_after| + |v_before| + eps).
    Velocities come from straight-line fits over the w samples on each side (px/s).
    About 0 on a smooth arc; large at a hit or bounce. eps (px/s) stops slow moments blowing up."""
    n = len(t)
    out = np.zeros(n)
    for i in range(w, n - w):
        b, a = slice(i - w, i + 1), slice(i, i + w + 1)
        vb = np.array([slope(t[b], rx[b]), slope(t[b], ry[b])])
        va = np.array([slope(t[a], rx[a]), slope(t[a], ry[a])])
        out[i] = np.linalg.norm(va - vb) / (np.linalg.norm(va) + np.linalg.norm(vb) + eps)
    return out


def analyze(tr, args):
    """Find kinks and build the ordered list of nodes (segment starts, kinks, segment ends)."""
    segs = segments(tr, args.max_gap_s, args.min_seg)
    if not segs:
        return dict(nodes=[], segs=[], dvs=[], thr=args.min_rel, w=0)
    dt = float(np.median(np.diff(tr["t"]))) if len(tr["t"]) > 1 else 1 / 30
    w = max(2, int(round(args.win_s / max(dt, 1e-6))))
    eps = args.eps_frac * args.frame_width
    dvs = [rel_change_series(tr["t"][a:b], tr["rx"][a:b], tr["ry"][a:b], w, eps) for a, b in segs]
    thr = args.min_rel

    nodes = []
    for (a, b), dv in zip(segs, dvs):
        t, n = tr["t"][a:b], b - a

        def node(i, kind, dvv=0.0):
            lo, hi = max(0, i - 1), min(n, i + 2)                     # median of 3 samples: less jitter
            return dict(t=float(t[i]), frame=int(tr["frame"][a + i]), kind=kind, dv=float(dvv),
                        x=float(np.median(tr["cx"][a + lo:a + hi])), y=float(np.median(tr["cy"][a + lo:a + hi])))

        cand = [i for i in range(w, n - w)
                if dv[i] >= thr and dv[i] >= dv[max(0, i - w):i + w + 1].max()]
        kept = []
        for i in sorted(cand, key=lambda i: -dv[i]):                   # strongest first, enforce spacing
            if all(abs(t[i] - t[j]) >= args.min_sep_s for j in kept):
                kept.append(i)
        nodes.append(node(0, "start"))
        nodes += [node(i, "kink", dv[i]) for i in sorted(kept)]
        nodes.append(node(n - 1, "end"))
    return dict(nodes=nodes, segs=segs, dvs=dvs, thr=thr, w=w)


# ---------------------------------------------------------------- 2+3. flights and hits
def node_ok(n, margin):
    """Is this node's floor position believable? Far outside the court means the ball was
    above the horizon or the mapping broke, so its position says nothing about direction."""
    return -margin <= n["y"] <= 44 + margin and -margin <= n["x"] <= 20 + margin


def prune_short_runs(signs, nodes, min_run_s):
    """Zero out direction runs (consecutive flights going the same way) shorter than min_run_s."""
    signs = list(signs)
    while True:
        runs = []
        for j, s_ in enumerate(signs):
            if s_ == 0:
                continue
            if runs and runs[-1][0] == s_:
                runs[-1][2] = j
            else:
                runs.append([s_, j, j])
        short = [r for r in runs if nodes[r[2] + 1]["t"] - nodes[r[1]]["t"] < min_run_s]
        if len(runs) < 2 or not short:
            return signs
        r = short[0]
        for j in range(r[1], r[2] + 1):
            signs[j] = 0


def hits_from_nodes(nodes, args):
    """Direction of each flight (between consecutive nodes) and the places where it flips."""
    signs = []
    for p, q in zip(nodes, nodes[1:]):
        dy, dt = q["y"] - p["y"], q["t"] - p["t"]
        unclear = (dt > args.break_gap_s or abs(dy) < args.min_dy
                   or not node_ok(p, args.court_margin_ft) or not node_ok(q, args.court_margin_ft))
        signs.append(0 if unclear else (1 if dy > 0 else -1))
    signs = prune_short_runs(signs, nodes, args.min_run_s)
    hits, cur, last = [], 0, None
    for j, s_ in enumerate(signs):
        if s_ == 0:
            continue
        if cur == 0:
            hits.append((j, "first"))                                  # first clear flight starts with a hit (serve)
        elif s_ != cur:
            lo, hi = last + 1, j                                       # the hit is between these nodes
            k = max(range(lo, hi + 1), key=lambda m: (nodes[m]["dv"], -m))   # strongest kink, else earliest
            hits.append((k, "reversal"))
        cur, last = s_, j
    return hits, signs


# ---------------------------------------------------------------- picture
def save_debug_plot(path, name, tr, res, nodes, hits, signs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.4]))
    ax.scatter(tr["t"], tr["cy"], s=6, c="0.65", label="ball (floor-projected Y)")
    colors = {1: "tab:blue", -1: "tab:red", 0: "0.7"}
    for (p, q), s in zip(zip(nodes, nodes[1:]), signs):
        ax.plot([p["t"], q["t"]], [p["y"], q["y"]], color=colors[s], lw=2.5, alpha=0.8)
    for nd in nodes:
        ax.plot(nd["t"], nd["y"], "o" if nd["kind"] == "kink" else "s", ms=5 if nd["kind"] == "kink" else 4,
                color="k", mfc="white" if nd["kind"] == "kink" else "k")
    for h, (k, kind) in enumerate(hits, 1):
        ax.axvline(nodes[k]["t"], color="green", ls="--", lw=1.2)
        ax.text(nodes[k]["t"], ax.get_ylim()[1], f" H{h}", color="green", va="top", fontsize=9, fontweight="bold")
    ax.axhline(22, color="k", lw=0.6, ls=":")
    ax.set_ylabel("court Y (ft)  [net = 22]")
    ax.set_title(f"{name}: {len(hits)} hits   (blue = toward B end, red = toward A end, gray = unclear;"
                 f" circles = kinks, squares = segment ends, green = hits)", fontsize=9)
    for (a, b), dv in zip(res["segs"], res["dvs"]):
        bx.plot(tr["t"][a:b], dv, color="tab:purple", lw=1)
    bx.axhline(res["thr"], color="orange", ls="--", label=f"kink threshold {res['thr']:.2f}")
    bx.legend(loc="upper right", fontsize=8)
    bx.set_ylabel("relative velocity\nchange")
    bx.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="*", default=[], help="ball_track.csv files")
    ap.add_argument("--tracks-dir", default=None, help="folder searched for */ball_track.csv (or *.csv)")
    ap.add_argument("--out-dir", default="hits_out")
    ap.add_argument("--skip-first", action="store_true", help="do not count the first hit (serve)")
    ap.add_argument("--no-plots", action="store_true")
    g = ap.add_argument_group("tuning (defaults are a starting point: tune on half your clips)")
    g.add_argument("--min-dy", type=float, default=4.0, help="flights shorter than this many ft along the court are unclear")
    g.add_argument("--min-rel", type=float, default=0.4, help="kink threshold on relative velocity change (lower = more kinks)")
    g.add_argument("--eps-frac", type=float, default=0.03, help="speed floor (fraction of frame width per second) in the relative change")
    g.add_argument("--frame-width", type=float, default=1920, help="video width in pixels")
    g.add_argument("--win-s", type=float, default=0.10, help="seconds on each side used to estimate velocity")
    g.add_argument("--min-sep-s", type=float, default=0.15, help="minimum time between two kinks")
    g.add_argument("--max-gap-s", type=float, default=0.35, help="a detection gap longer than this splits the track")
    g.add_argument("--break-gap-s", type=float, default=1.5, help="flights spanning a gap longer than this are unclear")
    g.add_argument("--min-seg", type=int, default=5, help="ignore tracked fragments with fewer samples")
    g.add_argument("--min-run-s", type=float, default=0.25, help="drop direction runs shorter than this many seconds")
    g.add_argument("--court-margin-ft", type=float, default=150.0,
                   help="flight endpoints farther than this outside the court are unclear (only catches absurd "
                        "floor positions, e.g. a ball above the camera horizon; a tight value discards valid far-court hits)")
    args = ap.parse_args()

    paths = [Path(p) for p in args.tracks]
    if args.tracks_dir:
        d = Path(args.tracks_dir)
        found = sorted(d.glob("*/ball_track.csv")) or sorted(d.glob("*.csv"))
        paths += found
    if not paths:
        raise SystemExit("no tracks given: use --tracks or --tracks-dir")
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    counts, detail = [], []
    for p in paths:
        clip = p.parent.name if p.name == "ball_track.csv" else p.stem
        tr = load_track(p)
        res = analyze(tr, args)
        nodes = res["nodes"]
        hits, signs = hits_from_nodes(nodes, args)
        shown = [(k, kind) for k, kind in hits if not (args.skip_first and kind == "first")]
        times = [nodes[k]["t"] for k, _ in shown]
        counts.append(dict(clip=clip, hits=len(shown), hit_times=" ".join(f"{t:.2f}" for t in times),
                           kinks=sum(n["kind"] == "kink" for n in nodes), segments=len(res["segs"]),
                           samples=len(tr["t"])))
        for i, (k, kind) in enumerate(shown, 1):
            detail.append(dict(clip=clip, hit=i, time_sec=f"{nodes[k]['t']:.3f}", frame=nodes[k]["frame"],
                               type=kind, court_x_ft=f"{nodes[k]['x']:.1f}", court_y_ft=f"{nodes[k]['y']:.1f}"))
        if not args.no_plots and len(tr["t"]):
            save_debug_plot(out / f"{clip}_hits.png", clip, tr, res, nodes, shown, signs)
        print(f"{clip:28s} hits {len(shown):2d}   at {counts[-1]['hit_times']}")

    for name, rows in (("hit_counts.csv", counts), ("hits_detail.csv", detail)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"\nwrote {out / 'hit_counts.csv'}, {out / 'hits_detail.csv'}" + ("" if args.no_plots else " and one debug picture per clip"))


if __name__ == "__main__":
    main()
    