import cv2
import numpy as np

# ---------------- region of interest (fractions of width / height) ----------------
# Tune these with roi_viewer.py, then paste its printed line here.
ROI = {
    "bottom_y": 0.55,  # just above the hood
    "top_y": 0.31,  # how far up the road to look
    "bl_x": 0.18, "tl_x": 0.37, "tr_x": 0.56, "br_x": 0.72,
}

# ---------------- color thresholds (HSV, OpenCV hue is 0-179) ----------------
WHITE_LOW, WHITE_HIGH = (0, 0, 200), (179, 40, 255)
YELLOW_LOW, YELLOW_HIGH = (15, 80, 100), (35, 255, 255)

# adaptive white (used when the ROI is passed in)
ADAPTIVE_PERCENTILE = 73  # keep the brightest (100 - this)% of ROI pixels; lower = more pixels
MIN_V = 142  # never accept pixels darker than this, even on a dark frame
MAX_WHITE_SAT = 20  # white = little color; raise if tinted paint gets dropped

# ---------------- edges + Hough ----------------
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_RHO, HOUGH_THETA = 2, np.pi / 180
HOUGH_THRESHOLD, HOUGH_MIN_LENGTH, HOUGH_MAX_GAP = 20, 20, 60

# ---------------- lane selection ----------------
MIN_SLOPE = 0.4  # ignore nearly-horizontal segments
CENTER_TOLERANCE = 0.05  # keep segments within this fraction of width of the closest one
CURVE_MIN_SPAN = 0.5  # need points covering >=50% of ROI height to trust a curve
SMOOTHING = 0.2  # 0 = frozen, 1 = no smoothing (new frame fully replaces old)


def roi_points(w, h, roi=ROI):
    """Trapezoid corners in pixels: bottom-left, top-left, top-right, bottom-right."""
    by, ty = int(roi["bottom_y"] * h), int(roi["top_y"] * h)
    return np.array(
        [
            [int(roi["bl_x"] * w), by],
            [int(roi["tl_x"] * w), ty],
            [int(roi["tr_x"] * w), ty],
            [int(roi["br_x"] * w), by],
        ], dtype=np.int32
    )


def lane_color_mask(frame, pts=None, percentile=None, min_v=None, max_sat=None):
    """
    Keep only white and yellow pixels. Returns a single-channel 0/255 image.

    With pts (the ROI trapezoid), the white brightness cutoff ADAPTS to each frame:
    instead of a fixed "V >= 200", it keeps the brightest ~8% of pixels inside the ROI.
    When a cloud or shadow darkens the road, the paint is still brighter than the asphalt
    around it, so it still gets picked up.
    """
    percentile = ADAPTIVE_PERCENTILE if percentile is None else percentile
    min_v = MIN_V if min_v is None else min_v
    max_sat = MAX_WHITE_SAT if max_sat is None else max_sat

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if pts is not None:
        roi = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(roi, [pts], 255)
        v_in_roi = hsv[:, :, 2][roi > 0]
        v_cut = int(
            max(np.percentile(v_in_roi, percentile), min_v)
        ) if v_in_roi.size else WHITE_LOW[2]
        white = cv2.inRange(hsv, (0, 0, v_cut), (179, max_sat, 255))
    else:
        white = cv2.inRange(hsv, WHITE_LOW, WHITE_HIGH)

    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    mask = cv2.bitwise_or(white, yellow)

    # close small gaps so faint/broken dashes become solid blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def region_mask(img, pts):
    """Black out everything outside the trapezoid. Same size, same coordinates."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.bitwise_and(img, img, mask=mask)


def find_lines(binary):
    """Edges + probabilistic Hough. Returns segments as an (N, 4) array, or None."""
    blurred = cv2.GaussianBlur(binary, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    lines = cv2.HoughLinesP(
        edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LENGTH, maxLineGap=HOUGH_MAX_GAP
    )
    return None if lines is None else lines.reshape(-1, 4)


def select_ego_segments(lines, w, y_bottom):
    """
    CLOSEST-TO-CENTER SELECTION.
    For every segment, extend it down to the bottom of the ROI and see where it lands (x_bottom).
    Left lane:  negative slope (image y grows downward), lands left of center.
    Right lane: positive slope, lands right of center.
    On each side, keep only the segments whose x_bottom is near the one CLOSEST to the center.
    Lanes farther out (neighbors, road edges) are ignored instead of averaged in.
    """
    if lines is None:
        return [], []

    center = w / 2
    left, right = [], []
    for x1, y1, x2, y2 in lines:
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < MIN_SLOPE:
            continue
        x_bottom = x1 + (y_bottom - y1) / slope
        if slope < 0 and x_bottom < center:
            left.append((x_bottom, (x1, y1, x2, y2)))
        elif slope > 0 and x_bottom > center:
            right.append((x_bottom, (x1, y1, x2, y2)))

    def keep_nearest(cands):
        if not cands:
            return []
        nearest_x = min(cands, key=lambda c: abs(c[0] - center))[0]
        tol = CENTER_TOLERANCE * w
        return [seg for xb, seg in cands if abs(xb - nearest_x) <= tol]

    return keep_nearest(left), keep_nearest(right)


def fit_lane(segments, y_bottom, y_top):
    """
    CURVES: fit x = a*y^2 + b*y + c through points sampled along the selected segments.
    Straight segments stitched along a curving lane give a curve.
    Falls back to a straight line (a = 0) when the points don't span enough height
    to trust a curve. Returns [a, b, c] or None.
    """
    if not segments:
        return None
    xs, ys = [], []
    for x1, y1, x2, y2 in segments:
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):  # sample along each segment
            xs.append(x1 + t * (x2 - x1))
            ys.append(y1 + t * (y2 - y1))
    xs, ys = np.array(xs), np.array(ys)
    if len(set(ys.astype(int))) < 2:
        return None

    span = (ys.max() - ys.min()) / max(y_bottom - y_top, 1)
    if span >= CURVE_MIN_SPAN and len(segments) >= 2:
        return np.polyfit(ys, xs, 2)
    b, c = np.polyfit(ys, xs, 1)
    return np.array([0.0, b, c])


class LaneSmoother:
    """Blend each new curve with the previous ones so the lanes don't jitter.
    Keeps the last good curve when a frame finds nothing."""

    def __init__(self, alpha=SMOOTHING):
        self.alpha = alpha
        self.coeffs = None

    def update(self, new):
        if new is None:
            return self.coeffs
        if self.coeffs is None:
            self.coeffs = new
        else:
            self.coeffs = self.alpha * new + (1 - self.alpha) * self.coeffs
        return self.coeffs


def lane_polyline(coeffs, y_bottom, y_top, n=20):
    """Points along the fitted curve, ready for cv2.polylines."""
    ys = np.linspace(y_bottom, y_top, n)
    xs = np.polyval(coeffs, ys)
    return np.stack([xs, ys], axis=1).astype(np.int32)