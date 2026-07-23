import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ok, frame = cap.read()
        if ok:
            cv2.imshow(f"Camera index {i} (DSHOW)", frame)
            cv2.waitKey(1500)
            cv2.destroyAllWindows()
    cap.release()