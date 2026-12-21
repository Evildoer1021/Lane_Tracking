import cv2
import numpy as np
from lanes import (
    ROI, roi_points, lane_color_mask, region_mask, find_lines,
    select_ego_segments, fit_lane, LaneSmoother, lane_polyline
)

VIDEO_PATH = "DrivingDashingTest.mp4"
DEBUG = False

video = cv2.VideoCapture(VIDEO_PATH)
left_smooth, right_smooth = LaneSmoother(), LaneSmoother()

while True:
    success, frame = video.read()
    if not success:
        break

    h, w = frame.shape[:2]
    y_bottom, y_top = int(ROI["bottom_y"] * h), int(ROI["top_y"] * h)
    pts = roi_points(w, h)

    # ---- pipeline (frame is never overwritten) ----
    color = lane_color_mask(frame, pts)
    roi = region_mask(color, pts)
    lines = find_lines(roi)
    left_segs, right_segs = select_ego_segments(lines, w, y_bottom)
    left = left_smooth.update(fit_lane(left_segs, y_bottom, y_top))
    right = right_smooth.update(fit_lane(right_segs, y_bottom, y_top))

    # ---- draw on a copy of the original ----
    output = frame.copy()
    if left is not None and right is not None:
        left_pts = lane_polyline(left, y_bottom, y_top)
        right_pts = lane_polyline(right, y_bottom, y_top)
        overlay = output.copy()
        lane_area = np.vstack([
            left_pts,
            right_pts[::-1]
        ])  # go up the left, down the right
        cv2.fillPoly(overlay, [lane_area], (0, 255, 0))
        output = cv2.addWeighted(overlay, 0.3, output, 0.7, 0)
    for lane in (left, right):
        if lane is not None:
            cv2.polylines(
                output,
                [lane_polyline(lane, y_bottom, y_top)],
                False,
                (0, 0, 255),
                8
            )

    cv2.imshow("Lanes", output)
    if DEBUG:
        cv2.imshow("Mask (color + ROI)", roi)

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

video.release()
cv2.destroyAllWindows()