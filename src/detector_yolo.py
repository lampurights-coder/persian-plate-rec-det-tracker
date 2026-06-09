import cv2
from typing import List
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import time

# ==================================================
# Ultralytics YOLO Model Wrapper (Batch-Safe)
# ==================================================
class ModelBatch:
    def __init__(self, model_path: str, device: str = "auto", imgsz: int = 960):
        """
        model_path: path to a Ultralytics model (e.g. .pt, .onnx, etc.)
        device: 'cpu', 'cuda', 'auto', or 'cuda:0' style device string
        imgsz: inference image size (square)
        """
        self.model_path = model_path
        self.device = device
        self.imgsz = imgsz

        # Load model (Ultralytics YOLO wrapper)
        self.model = YOLO(self.model_path, task="detect")
        # Optional: fuse / warm-up (uncomment if desired)
        # self.model.fuse()  # may speed up some models

    def infer_batch(self, images: List[np.ndarray], conf: float = 0.001, iou: float = 0.45):
        """
        Run batch inference on list of BGR numpy images (HWC, uint8).
        Returns:
            List where each element corresponds to an image and is:
                [ { "det": [ (x1,y1,x2,y2,conf,cls), ... ] } ]
            This structure matches what your original OpenVINO pipeline produced
            (so downstream code can remain identical).
        """
        if len(images) == 0:
            return []

        # convert BGR->RGB because many Ultralytics examples expect RGB input arrays
        imgs_rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]

        # Run batched inference. model.predict accepts a list of numpy images and returns a Results object per image.
        # We set verbose=False so it doesn't print progress to stdout.
        t1 = time.time()
        results = self.model.predict(
            imgs_rgb,
            # imgsz=self.imgsz,
            device=self.device,
            conf=conf,
            iou=iou,
            verbose=False,
        )
        # print(results)
        print(f"time it take for detector: {time.time() - t1}" )

        detections_per_image = []

        # results is iterable; one Results per image (in the same order)
        for r in results:
            det_list = []
            # r.boxes may be empty
            boxes = getattr(r, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                # boxes.xyxy / boxes.conf / boxes.cls may be torch or numpy -> coerce to numpy
                xyxy = boxes.xyxy
                confs = boxes.conf
                cls_ids = boxes.cls

                # convert to numpy arrays safely
                def to_numpy(x):
                    # works for torch tensors or numpy arrays
                    try:
                        return x.cpu().numpy()
                    except Exception:
                        return np.asarray(x)

                xyxy = to_numpy(xyxy)
                confs = to_numpy(confs).reshape(-1)
                cls_ids = to_numpy(cls_ids).reshape(-1)

                for j in range(xyxy.shape[0]):
                    x1, y1, x2, y2 = xyxy[j].tolist()
                    c = float(confs[j])
                    cls_id = int(cls_ids[j])
                    det_list.append((float(x1), float(y1), float(x2), float(y2), c, cls_id))

            detections_per_image.append([{"det": det_list}])

        return detections_per_image


# ==================================================
# License Plate Batch Detector (same behaviour / output)
# ==================================================
class LicensePlateBatchDetector:
    def __init__(
        self,
        model_path: str,
        output_dir: str = "./cropped_plates",
        plate_label: int = 30,
        device: str = "cuda:0",
    ):
        """
        model_path: ultralytics model file path (e.g. best.pt)
        output_dir: directory to save cropped plates
        plate_label: class id to treat as 'plate' (same semantics as your previous code)
        device: 'cpu' or 'cuda' or 'auto'
        """
        self.detector = ModelBatch(model_path, device=device)
        self.plate_label = plate_label
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def detect_plate_batch(
        self,
        image_paths: List[str],
        thresh: float = 0.1,
    ) -> List[str]:
        """
        Detect plates in batch of images
        Returns:
            List of paths to ALL cropped plates from ALL images
        """
        images = []
        valid_paths = []
        for p in image_paths:
            img = cv2.imread(p)
            if img is not None:
                images.append(img)
                valid_paths.append(p)
            else:
                print(f"[WARN] Could not read image: {p}")

        # If no valid images, return empty list
        if len(images) == 0:
            return []

        # Run batch inference
        results = self.detector.infer_batch(images)

        # Collect crops
        all_plate_paths = []

        # collect bboxes
        all_plate_bboxs = []

        for img_path, img, det in zip(valid_paths, images, results):
            base_name = Path(img_path).stem
            # `det` is expected to be a list whose first element is a dict with key 'det'
            detections = det[0].get("det", [])
            plate_count = 0  # Counter for plates in current image

            h, w = img.shape[:2]

            for _, (x1, y1, x2, y2, conf, cls_id) in enumerate(detections):
                if cls_id == self.plate_label and conf >= thresh:
                    # clamp and convert to int
                    x1_i = max(0, int(round(x1)))
                    y1_i = max(0, int(round(y1)))
                    x2_i = min(w, int(round(x2)))
                    y2_i = min(h, int(round(y2)))
                    all_plate_bboxs.append((x1_i, y1_i, x2_i, y2_i))

                    # Skip degenerate boxes
                    if x2_i <= x1_i or y2_i <= y1_i:
                        continue

                    crop = img[y1_i:y2_i, x1_i:x2_i]
                    save_name = f"{base_name}_plate_{plate_count}.jpg"
                    save_path = self.output_dir / save_name
                    cv2.imwrite(str(save_path), crop)
                    all_plate_paths.append(str(save_path))
                    plate_count += 1

        return all_plate_paths, all_plate_bboxs
    
# ==================================================
# Example Usage
# ==================================================
if __name__ == "__main__":
    detector = LicensePlateBatchDetector(
        model_path="./models/best.engine",
        output_dir="./cropped_plates",
    )
    image_list = [
        './cars/alpha_romeo_1.jpg',
        "./cars/alpha_romeo_2.jpg",
        "./cars/alpha_romeo_3.jpg",
        "./cars/alpha_romeo_4.jpg",
        # "/home/arshia/Downloads/20251214_085725.png",
        # "/home/arshia/Downloads/projects/multi_camera_plate_recognition/plates/stack_horizontal.png",
    ]
    results = detector.detect_plate_batch(image_list, thresh=0.2)
    print("*"*30)
    print(results)
    print("*"*30)
    print(f"Total plates detected: {len(results)}")