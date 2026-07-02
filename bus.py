from ultralytics import YOLO

model = YOLO("yolo26m.pt")

results = model(
    "ika.jpeg",
    imgsz=700
)

for result in results:
    result.show()