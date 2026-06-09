import cv2
import numpy as np
from minio import Minio
from minio.error import S3Error
from typing import List, Tuple

def _draw_bboxes_and_text(img_array, valid_plates: List[Tuple[str, float]], valid_plates_bboxs: List) -> np.ndarray:
        for (text, conf), bbox in zip(valid_plates, valid_plates_bboxs):
            if bbox is None:
                continue
            xmin, ymin, xmax, ymax = bbox
            cv2.rectangle(img_array, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            text_str = f"{text}"
            font_scale = 1  # 3x bigger (was 0.5)
            thickness = 4     # Increased proportionally
            text_size = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            h = text_size[1]
            w = text_size[0]
            cv2.rectangle(img_array, ((xmin+xmax)//2-w//2-4, ymin-h-10), ((xmin+xmax)//2+w//2+4, ymin-3), (0,0,0), cv2.FILLED)
            cv2.putText(img_array, text_str, ((xmin+xmax)//2-text_size[0]//2, ymin-text_size[1]//2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness)
        return img_array

def fetch_and_annotate_images(
    data: dict,
    minio_endpoint: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    use_ssl: bool = False
) -> dict:
    """
    Fetch images from MinIO, draw bounding boxes with labels,
    and return annotated images as numpy arrays.

    Returns:
        dict -> {
            "minio_path_1": image_array,
            "minio_path_2": image_array,
            ...
        }
    """

    # Initialize MinIO client
    client = Minio(
        minio_endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=use_ssl
    )

    # Group detections by image path
    grouped = {}
    for item in data.get("results", []):
        path = item["minio_path"]
        grouped.setdefault(path, []).append(item)

    annotated_images = {}

    # Process each image
    for minio_path, detections in grouped.items():
        try:
            # Download image
            response = client.get_object(bucket_name, minio_path)
            image_data = response.read()
            response.close()
            response.release_conn()

            # Decode image
            image_array = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if image is None:
                print(f"Failed to decode image: {minio_path}")
                continue

            # Draw detections
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                cam_id = det["cam_id"]
                ocr_text = det["ocr"]

                label = f"Cam:{cam_id} | {ocr_text}"

                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Text size
                (text_w, text_h), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    2
                )

                # Prevent text from going outside image
                text_y = max(y1 - 10, text_h + 5)

                # Background rectangle
                cv2.rectangle(
                    image,
                    (x1, text_y - text_h - 5),
                    (x1 + text_w, text_y),
                    (0, 255, 0),
                    -1
                )

                # Put text
                cv2.putText(
                    image,
                    label,
                    (x1, text_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2
                )

            annotated_images[minio_path] = image

        except S3Error as e:
            print(f"MinIO error for {minio_path}: {e}")

    return annotated_images

if __name__ == "__main__":
    
    data = {'results': [{'cam_id': 11, 'ocr': '34s49615', 'confidence': 0.9999548196792603, 'minio_path': '11/2026-02-18/2026_02_18_11_13_46_137220.jpg', 'bbox': [488, 534, 604, 571]}, {'cam_id': 11, 'ocr': '29v34415', 'confidence': 0.9998465180397034, 'minio_path': '11/2026-02-18/2026_02_18_11_13_46_137220.jpg', 'bbox': [1308, 722, 1440, 790]}, {'cam_id': 12, 'ocr': '71h12116', 'confidence': 0.9967858791351318, 'minio_path': '12/2026-02-18/2026_02_18_11_13_47_828908.jpg', 'bbox': [215, 505, 396, 564]}]}


    images = fetch_and_annotate_images(
        data=data,
        minio_endpoint="0.0.0.0:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        bucket_name="detector-frames",
        use_ssl=False
    )

    # Access annotated image
    for path, img in images.items():
        print("Image shape:", img.shape)

        # Optional: show
        cv2.imshow("Annotated", img)
        cv2.waitKey(0)