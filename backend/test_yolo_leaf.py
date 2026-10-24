
from ultralytics import YOLO

print("Loading YOLO model...")

model = YOLO("yolo26n.pt")

image_path = input("Enter the full path of an image: ").strip().strip('"')

results = model.predict(image_path, conf=0.15, verbose=False)

print("\nDetected objects:")

found = False

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label = model.names[class_id]

        print(f"{label}: {confidence:.2%}")
        found = True

if not found:
    print("No supported objects detected.")
