
import cv2

VIDEO_PATH = "DrivingDashingTest.mp4"

def nothing(_):
    pass

cv2.namedWindow("Sliders")
cv2.resizeWindow("Sliders", 400, 300)
# starting values = a typical "white" range
cv2.createTrackbar("H low",  "Sliders", 0,   179, nothing)
cv2.createTrackbar("H high", "Sliders", 179, 179, nothing)
cv2.createTrackbar("S low",  "Sliders", 0,   255, nothing)
cv2.createTrackbar("S high", "Sliders", 40,  255, nothing)
cv2.createTrackbar("V low",  "Sliders", 200, 255, nothing)
cv2.createTrackbar("V high", "Sliders", 255, 255, nothing)

video = cv2.VideoCapture(VIDEO_PATH)
paused = False
frame = None

while True:
    if not paused or frame is None:
        success, frame = video.read()
        if not success:                       # loop the video
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

    lo = tuple(cv2.getTrackbarPos(n, "Sliders") for n in ("H low", "S low", "V low"))
    hi = tuple(cv2.getTrackbarPos(n, "Sliders") for n in ("H high", "S high", "V high"))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)

    cv2.imshow("Video", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('p'):
        paused = not paused
    elif key == ord('q'):
        print(f"WHITE_LOW, WHITE_HIGH = {lo}, {hi}")
        break

video.release()
cv2.destroyAllWindows()
