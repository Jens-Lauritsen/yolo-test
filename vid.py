from ultralytics import YOLO
import cv2

model = YOLO("yolo26m.pt")

cap = cv2.VideoCapture("768x576.avi")

if not cap.isOpened():
    print("Could not open video")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video finished")
        break

    results = model.track(
        frame,
        imgsz=1280,
        classes=[0],
        conf=0.4,
        persist=True
    )

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO People Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()