from ultralytics import YOLO

model = YOLO("/home/arshia/Downloads/license_plate_detector.pt")

model.predict("/home/arshia/Downloads/infer_5.jpg", conf=0.1, save=True)