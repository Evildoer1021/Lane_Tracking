import cv2
from lanes import (
    ROI, ADAPTIVE_PERCENTILE, MIN_V, MAX_WHITE_SAT,
    roi_points, lane_color_mask, region_mask
)

VIDEO_PATH = "DrivingDashingTest.mp4"  # TODO: your video file


def nothing(_):
    pass


cv2.namedWindow("Sliders", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Sliders", 500, 450)
# trapezoid (percent)
for key in ("bottom_y", "top_y", "bl_x", "tl_x", "tr_x", "br_x"):
    cv2.createTrackbar(key, "Sliders", int(ROI[key] * 100), 100, nothing)
# white color filter
cv2.createTrackbar("percentile", "Sliders", ADAPTIVE_PERCENTILE, 99, nothing)
cv2.createTrackbar("min_v", "Sliders", MIN_V, 255, nothing)
cv2.createTrackbar("max_sat", "Sliders", MAX_WHITE_SAT, 255, nothing)

video = cv2.VideoCapture(VIDEO_PATH)
paused, frame = False, None

while True:
    if not paused or frame is None:
        success, frame = video.read()
        if not success:  # loop the video
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

    roi_now = {k: cv2.getTrackbarPos(k, "Sliders") / 100 for k in ROI}
    percentile = cv2.getTrackbarPos("percentile", "Sliders")
    min_v = cv2.getTrackbarPos("min_v", "Sliders")
    max_sat = cv2.getTrackbarPos("max_sat", "Sliders")

    h, w = frame.shape[:2]
    pts = roi_points(w, h, roi_now)
    color = lane_color_mask(
        frame,
        pts,
        percentile=percentile,
        min_v=min_v,
        max_sat=max_sat
    )
    mask = region_mask(color, pts)

    display = frame.copy()  # draw only on the copy
    cv2.polylines(display, [pts], True, (0, 255, 0), 3)

    cv2.imshow("Video + ROI", display)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('p'):
        paused = not paused
    elif key == ord('q'):
        print("\nPaste these into lanes.py:\n")
        print("ROI =", {k: round(v, 2) for k, v in roi_now.items()})
        print(f"ADAPTIVE_PERCENTILE = {percentile}")
        print(f"MIN_V = {min_v}")
        print(f"MAX_WHITE_SAT = {max_sat}")
        break

video.release()
cv2.destroyAllWindows()