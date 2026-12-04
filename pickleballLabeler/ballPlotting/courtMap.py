"""
courtmap.py
===========
SUMMARY
-------
Shared helpers for putting ball positions on a top-down pickleball court.
Used by calibrateCourt.py (click court points) and plotBall.py (detect + plot).

COURT COORDINATES (feet)
  x runs across the court, 0..20.   y runs along the court, 0..44.
  Net at y = 22.  Kitchen (non-volley) lines at y = 15 and y = 29.
  "Side A" is the end at y = 0 (drawn at the BOTTOM of the top-down map);
  "Side B" is y = 44 (top).  "Left" and "right" are always as seen standing
  at side A looking toward the net, so the left sideline (x = 0) is the same
  physical line at both ends. Pick side A however you like on your first view,
  then keep it consistent for every view and video you combine.

HOW CAMERA CHANGES ARE HANDLED
  A homography (pixel -> court) is only valid for ONE camera view. So:
    1. calibrateCourt.py saves a reference frame + homography per view.
    2. For every video frame, ViewRegistrar matches background features
       (ORB + RANSAC) against each reference frame. The best match gives a
       frame -> reference homography; chaining it with the reference's
       pixel -> court homography maps the frame onto the court. This follows
       small pans/zooms/shakes and recognizes a repeated view after a cut.
    3. A frame that matches no reference view is marked uncalibrated and its
       ball position is NOT plotted.

LIMITATION YOU CANNOT FIX WITH CODE
  A homography maps the GROUND PLANE. A ball in the air is above the ground,
  so its mapped position is where the camera ray through the ball meets the
  floor: displaced away from the camera. Only ground contacts (bounces) land
  on the correct spot.
"""

import json
from pathlib import Path

import cv2
import numpy as np

COURT_W, COURT_L, NET_Y = 20.0, 44.0, 22.0   # feet

# Clickable court landmarks (all painted lines on the ground): (label, (x, y) in feet).
# "left/right" = as seen standing at side A facing the net.
LANDMARKS = [
    ("A baseline / left sideline corner",  (0.0, 0.0)),
    ("A baseline / right sideline corner", (20.0, 0.0)),
    ("A kitchen line / right sideline",    (20.0, 15.0)),
    ("A kitchen line / left sideline",     (0.0, 15.0)),
    ("B kitchen line / left sideline",     (0.0, 29.0)),
    ("B kitchen line / right sideline",    (20.0, 29.0)),
    ("B baseline / right sideline corner", (20.0, 44.0)),
    ("B baseline / left sideline corner",  (0.0, 44.0)),
    ("A baseline / centerline",            (10.0, 0.0)),
    ("A kitchen line / centerline",        (10.0, 15.0)),
    ("B kitchen line / centerline",        (10.0, 29.0)),
    ("B baseline / centerline",            (10.0, 44.0)),
]

# Painted lines, as pairs of court points (used to draw the court everywhere).
LINES = [
    ((0, 0), (20, 0)), ((20, 0), (20, 44)), ((20, 44), (0, 44)), ((0, 44), (0, 0)),   # outline
    ((0, 15), (20, 15)), ((0, 29), (20, 29)),                                          # kitchen lines
    ((10, 0), (10, 15)), ((10, 29), (10, 44)),                                         # centerlines
]
NET = ((0, NET_Y), (COURT_W, NET_Y))


# ---------------------------------------------------------------- small helpers
def project(H, pts):
    """Apply a 3x3 homography to an (N,2) list of points -> (N,2) float array."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(H, np.float64)).reshape(-1, 2)


def put_text(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    """Text with a dark outline so it stays readable on any background.
    The outline is the same text drawn shifted in 8 directions (same glyph widths as the
    white text, unlike drawing it thicker, which leaves stray dark characters)."""
    o = max(1, thick)
    for dx in (-o, 0, o):
        for dy in (-o, 0, o):
            if dx or dy:
                cv2.putText(img, text, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------- shared overlay boxes
# plotBall.py (the TIME / VIEW box) and makeFinalVideo.py (the RALLY COUNT box) both draw their
# text boxes with draw_info_box, so font, text sizes and colors are identical in the two.
# Sizes below are for a 720 px tall video; callers pass s = video height / 720 to scale them.
OVERLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_COLOR, VALUE_COLOR = (210, 210, 210), (255, 255, 255)           # small grey caption, white value (BGR)
BORDER_NORMAL, BORDER_FLASH, BORDER_ALERT = (200, 200, 200), (0, 215, 255), (0, 0, 255)   # grey / gold / red
LABEL_SCALE, VALUE_SCALE = 0.42, 0.72
BOX_HEIGHT = 54


def _cell_widths(cells, s):
    """Width of each cell: the wider of its caption and value (plus padding), but never narrower
    than the cell's minimum width, so boxes do not jitter as the numbers change."""
    out = []
    for label, value, min_w in cells:
        tw = max(cv2.getTextSize(label, OVERLAY_FONT, LABEL_SCALE * s, 1)[0][0],
                 cv2.getTextSize(value, OVERLAY_FONT, VALUE_SCALE * s, 2)[0][0])
        out.append(max(int(min_w * s), tw + int(20 * s)))
    return out


def info_box_size(cells, s):
    """(width, height) in pixels that draw_info_box will use, so callers can position it."""
    return sum(_cell_widths(cells, s)), int(BOX_HEIGHT * s)


def draw_info_box(img, x0, y0, cells, s, border=BORDER_NORMAL):
    """Draw a dark semi-transparent box with one column per cell, each a small grey caption over
    a white value. cells = [(caption, value, min_width_at_720p), ...]. Draws in place."""
    widths = _cell_widths(cells, s)
    bw, bh = sum(widths), int(BOX_HEIGHT * s)
    x1, y1 = min(img.shape[1], x0 + bw), min(img.shape[0], y0 + bh)
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)          # dark glass
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), border, max(2, int(2 * s)), cv2.LINE_AA)
    x = x0
    for k, ((label, value, _), w) in enumerate(zip(cells, widths)):
        if k:
            cv2.line(img, (x, y0 + int(8 * s)), (x, y0 + bh - int(8 * s)), (160, 160, 160), 1, cv2.LINE_AA)
        cx = x + w // 2
        lw = cv2.getTextSize(label, OVERLAY_FONT, LABEL_SCALE * s, 1)[0][0]
        vw = cv2.getTextSize(value, OVERLAY_FONT, VALUE_SCALE * s, 2)[0][0]
        put_text(img, label, (cx - lw // 2, y0 + int(19 * s)), LABEL_SCALE * s, LABEL_COLOR, 1)
        put_text(img, value, (cx - vw // 2, y0 + int(44 * s)), VALUE_SCALE * s, VALUE_COLOR, 2)
        x += w


def compute_court_H(px_pts, court_pts):
    """Homography mapping image pixels -> court feet from clicked landmarks.
    Returns (H, mean_err_ft, max_err_ft). Raises ValueError for unusable input.
    With exactly 4 points the fit is exact (error 0), so a bad click is invisible
    in the error: always check the overlay preview, or click 5+ points."""
    px = np.asarray(px_pts, np.float64)
    ct = np.asarray(court_pts, np.float64)
    if len(px) < 4:
        raise ValueError("need at least 4 landmarks")
    if np.linalg.svd(ct - ct.mean(0), compute_uv=False)[-1] < 0.5:
        raise ValueError("landmarks are (nearly) all on one line; pick points that span the court")
    H, _ = cv2.findHomography(px, ct, 0)
    if H is None:
        raise ValueError("could not fit a homography")
    err = np.linalg.norm(project(H, px) - ct, axis=1)
    return H, float(err.mean()), float(err.max())


def draw_court_on_frame(img, H_img2court, color=(0, 255, 255), thickness=2):
    """Overlay the court lines on a video frame (to check that a mapping is right)."""
    try:
        Hi = np.linalg.inv(H_img2court)
    except np.linalg.LinAlgError:
        return img
    for a, b in LINES + [NET]:
        p = project(Hi, [a, b])
        if not np.isfinite(p).all() or np.abs(p).max() > 1e5:
            continue                                      # segment passes through the camera plane
        cv2.line(img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]),
                 color, thickness, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- top-down court picture
class CourtCanvas:
    """Draws the court seen from above. Side A (y=0) is at the bottom."""

    def __init__(self, ppf=16, margin_ft=6):
        self.ppf, self.m = ppf, margin_ft
        self.w = int(round((COURT_W + 2 * margin_ft) * ppf))
        self.h = int(round((COURT_L + 2 * margin_ft) * ppf))

    def to_px(self, x, y):
        return (int(round((x + self.m) * self.ppf)), int(round((COURT_L - y + self.m) * self.ppf)))

    def contains(self, x, y, slack=0.5):
        """Is (x, y) inside the drawn area (court plus margin)?"""
        return (-self.m + slack <= x <= COURT_W + self.m - slack and
                -self.m + slack <= y <= COURT_L + self.m - slack)

    def base(self):
        img = np.full((self.h, self.w, 3), (55, 45, 35), np.uint8)             # dark surround (BGR)
        cv2.rectangle(img, self.to_px(0, COURT_L), self.to_px(COURT_W, 0), (140, 95, 45), -1)      # court
        cv2.rectangle(img, self.to_px(0, 29), self.to_px(COURT_W, 15), (110, 130, 50), -1)         # kitchen
        for a, b in LINES:
            cv2.line(img, self.to_px(*a), self.to_px(*b), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, self.to_px(*NET[0]), self.to_px(*NET[1]), (210, 210, 210), 4, cv2.LINE_AA)
        put_text(img, "NET", (self.to_px(COURT_W, NET_Y)[0] + 6, self.to_px(COURT_W, NET_Y)[1] + 4), 0.4)
        put_text(img, "B end", (self.w // 2 - 22, self.to_px(0, COURT_L)[1] - 8), 0.45)
        put_text(img, "A end", (self.w // 2 - 22, self.to_px(0, 0)[1] + 20), 0.45)
        return img


# ---------------------------------------------------------------- calibration file
def save_calib(path, raw_views):
    """raw_views: list of dicts with name, frame_idx, time_sec, image_file (relative to the
    JSON), size [w, h], points [{landmark, px}], H (3x3 list), mean_err_ft."""
    Path(path).write_text(json.dumps({"version": 1, "views": raw_views}, indent=2))


def load_calib_raw(path):
    return json.loads(Path(path).read_text())["views"]


def load_calib(path):
    """Load views for use by ViewRegistrar: each has name, H (pixel->court), image (BGR)."""
    base = Path(path).parent
    views = []
    for v in load_calib_raw(path):
        img = cv2.imread(str(base / v["image_file"]))
        if img is None:
            raise FileNotFoundError(f"reference frame missing: {base / v['image_file']}")
        views.append(dict(name=v["name"], H=np.array(v["H"], np.float64), image=img,
                          size=tuple(v["size"])))
    if not views:
        raise ValueError(f"{path} contains no calibrated views")
    return views


# ---------------------------------------------------------------- view registration
class ViewRegistrar:
    """Matches each video frame to the closest calibrated reference view.

    register(frame) -> (view_index, H_frame2ref, inliers)
        view_index is None when no reference view matches well enough.
        H_frame2ref maps frame pixels -> reference-frame pixels (original resolution).
    Chain it with that view's H (reference pixels -> court feet) to reach the court.
    """

    def __init__(self, views, ds_width=960, min_inliers=25, strong_inliers=80):
        self.views, self.ds_width = views, ds_width
        self.min_inliers, self.strong = min_inliers, strong_inliers
        self.orb = cv2.ORB_create(nfeatures=3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.last = None                                   # view matched on the previous frame
        self.ref = []
        for v in views:
            gray, s = self._prep(v["image"])
            kp, des = self.orb.detectAndCompute(gray, None)
            self.ref.append(dict(scale=s, des=des, pts=self._pts(kp)))

    @staticmethod
    def _pts(kp):
        return np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)

    def _prep(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        s = min(1.0, self.ds_width / g.shape[1])           # work on a smaller copy for speed
        if s < 1.0:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return g, s

    def _match(self, des_f, pts_f, s_f, ref):
        if des_f is None or ref["des"] is None or len(des_f) < 8 or len(ref["des"]) < 8:
            return None, 0
        knn = self.bf.knnMatch(des_f, ref["des"], k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]  # ratio test
        if len(good) < 10:
            return None, 0
        src = pts_f[[m.queryIdx for m in good]]
        dst = ref["pts"][[m.trainIdx for m in good]]
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)   # RANSAC ignores players, ball, etc.
        if H is None:
            return None, 0
        inliers = int(mask.sum())
        Sf = np.diag([s_f, s_f, 1.0])                         # frame px  -> small frame px
        Sr_inv = np.diag([1 / ref["scale"], 1 / ref["scale"], 1.0])   # small ref px -> ref px
        Ho = Sr_inv @ H @ Sf
        scale_change = np.sqrt(abs(np.linalg.det(Ho[:2, :2])))
        if not (0.25 < scale_change < 4.0):                  # implausible zoom: reject
            return None, 0
        return Ho, inliers

    def register(self, frame_bgr):
        g, s = self._prep(frame_bgr)
        kp, des = self.orb.detectAndCompute(g, None)
        pts = self._pts(kp)
        order = list(range(len(self.views)))
        if self.last is not None:                            # try the previous view first
            order.remove(self.last)
            order.insert(0, self.last)
        best = (None, None, 0)
        for vi in order:
            Ho, inl = self._match(des, pts, s, self.ref[vi])
            if Ho is not None and inl > best[2]:
                best = (vi, Ho, inl)
            if inl >= self.strong:                           # confident: skip the other views
                break
        if best[0] is not None and best[2] >= self.min_inliers:
            self.last = best[0]
            return best
        return None, None, best[2]