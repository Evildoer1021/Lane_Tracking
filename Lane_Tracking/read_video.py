import cv2

#read 30 images every second

cap = cv2.VideoCapture("DrivingDashingTest.mp4")

#need to show in  a loop to constantly update images

while True:
    success, img = cap.read() # give bool of whether successful or not as well

    if not success:
        break

    cv2.imshow("Video", img) #the window is called video, but an image is read multiple times over a sec
    cv2.waitKey(1) # 1 ms
