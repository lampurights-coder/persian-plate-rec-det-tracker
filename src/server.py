# import os
# from typing import Optional, List, Dict, Any, Tuple
# import threading
# from queue import Queue
# import time
# import tempfile

# import cv2
# import yaml
# import json
# from fastapi import HTTPException
# from pydantic import BaseModel
# import numpy as np

# from src.frame_gather import FrameSynchronizer
# from src.minio_uplaoder import MinioFrameStore
# from src.run_yolo import LicensePlateSystem

# class UploaderConfig(BaseModel):
#     upload_interval: float = 5.0
#     download_verify: bool = False
#     download_dir: str = "downloaded"
#     target_width: int = 640

# class FrameSyncUploaderService:
#     def __init__(
#         self,
#         detector_model="./models/yolo12n_openvino_model",
#         recognition_model="./models/rb_scaner.onnx",
#     ):
#         self.sync: Optional[FrameSynchronizer] = None
#         self.store: Optional[MinioFrameStore] = None
#         self.running = False
#         self.upload_thread: Optional[threading.Thread] = None
#         self.last_upload_time = 0.0
#         # Defaults
#         self.upload_interval = 5.0
#         self.download_verify = False
#         self.download_dir = "downloaded"
#         self.target_width = 640
#         # Default config path
#         self.config_path = "./configs/config.yaml"
#         self.plate_system = LicensePlateSystem(detector_model, recognition_model)
#         # Thread synchronization
#         self._stop_event = threading.Event()
#         # Load config file if exists (for MinIO credentials, bucket, etc.)
#         self.yaml_config = {}
#         self._load_yaml_config()
#         # Dashboard queue (sync Queue → async broadcaster)
#         self._dashboard_queue: Queue = Queue()

#     def _load_yaml_config(self):
#         """Load YAML config (safe, with defaults where possible)"""
#         try:
#             if os.path.exists(self.config_path):
#                 with open(self.config_path, "r") as f:
#                     loaded = yaml.safe_load(f) or {}
#                     self.yaml_config.update(loaded)
#         except Exception as e:
#             print(f"[WARN] Could not load config at init: {e}")

#     def setup(self, config: UploaderConfig):
#         """Setup the service with configuration"""
#         self.upload_interval = config.upload_interval
#         self.download_verify = config.download_verify
#         self.download_dir = config.download_dir
#         self.target_width = config.target_width
#         if self.download_verify:
#             os.makedirs(self.download_dir, exist_ok=True)
#         self._load_yaml_config()
#         self.sync = FrameSynchronizer(self.config_path)
        
#         try:
#             self.store = MinioFrameStore(
#                 endpoint="minio:9000",
#                 access_key="minioadmin",
#                 secret_key="minioadmin",
#                 bucket=self.yaml_config["bucket"],
#             )
            
#         except KeyError as e:
#             raise ValueError(f"Missing required MinIO config key: {e}")

#     def start(self, config: UploaderConfig):
#         if self.running:
#             return {"status": "already_running", "message": "Service is already running"}
#         try:
#             self.setup(config)
#             self.sync.start()
#             self._stop_event.clear()
#             self.upload_thread = threading.Thread(target=self._upload_loop, daemon=True)
#             self.upload_thread.start()
#             self.running = True
#             self.last_upload_time = time.time() - self.upload_interval
#             return {
#                 "status": "started",
#                 "message": f"Frame sync uploader started with {self.upload_interval}s interval",
#                 "config": config.dict(),
#             }
#         except Exception as e:
#             raise HTTPException(status_code=500, detail=f"Failed to start service: {str(e)}")

#     def stop(self):
#         if not self.running:
#             return {"status": "already_stopped", "message": "Service is already stopped"}
#         try:
#             self._stop_event.set()
#             if self.sync:
#                 self.sync.stop()
#             if self.upload_thread and self.upload_thread.is_alive():
#                 self.upload_thread.join(timeout=5.0)
#             self.running = False
#             return {
#                 "status": "stopped",
#                 "message": "Frame sync uploader stopped",
#             }
#         except Exception as e:
#             raise HTTPException(status_code=500, detail=f"Failed to stop service: {str(e)}")

#     def _upload_loop(self):
#         """Main upload loop running in background thread"""
#         CONFIDENCE_THRESHOLD = 0.94
#         print(f"[INFO] Upload thread started with interval: {self.upload_interval}s")
#         while not self._stop_event.is_set():
#             try:
#                 data = self.sync.get_synchronized()
#                 if not data:
#                     time.sleep(0.01)
#                     continue
#                 frames, _ = data
#                 now = time.time()
#                 if now - self.last_upload_time < self.upload_interval:
#                     time.sleep(0.01)
#                     continue
#                 # Filter non-black frames
#                 non_black = []
#                 for cam_id, frame_tuple in enumerate(frames):
#                     img_array, num = frame_tuple
#                     if not self.is_black_frame(img_array):
#                         non_black.append((cam_id, img_array, num))
#                 if not non_black:
#                     self.last_upload_time = now
#                     continue
#                 # Process each frame individually
#                 collective_results = []
#                 with tempfile.TemporaryDirectory() as temp_dir:
#                     for cam_id, img_array, num in non_black:
#                         img_path = os.path.join(temp_dir, f"frame_cam{cam_id}_{num}.jpg")
#                         success = cv2.imwrite(img_path, img_array)
#                         if not success:
#                             print(f"[WARN] Failed to write temp image for cam {cam_id}")
#                             continue
#                         try:
#                             output = self.plate_system([img_path])
#                             # Extract plates
#                             plates = []
#                             if isinstance(output, list):
#                                 if output and isinstance(output[0], list):
#                                     plates = output[0] if output else []
#                                 else:
#                                     plates = output
#                             elif isinstance(output, tuple) and len(output) >= 1:
#                                 plates = output[0] if output[0] else []
#                             print(f"[OCR] cam={cam_id} plates: {plates}")
#                             # Filter high-confidence plates
#                             valid_plates: List[Tuple[str, float]] = []
#                             for result in plates:
#                                 if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], str) and result[0].strip()):
#                                     continue
#                                 try:
#                                     conf = float(result[1])
#                                 except (TypeError, ValueError):
#                                     continue
#                                 if conf > CONFIDENCE_THRESHOLD:
#                                     valid_plates.append((result[0].strip(), conf))
#                             if not valid_plates:
#                                 continue
#                             # Sort by confidence
#                             valid_plates.sort(key=lambda x: x[1], reverse=True)
#                             # Upload frame
#                             try:
#                                 key = self.store.upload_frame(img_array, cam_id=cam_id)
#                                 print(f"[UPLOAD] cam={cam_id} → {key} (plates: {len(valid_plates)})")
#                                 if self.download_verify:
#                                     self._download_and_save(key)
#                                 # Add results
#                                 for text, conf in valid_plates:
#                                     collective_results.append({
#                                         "cam_id": cam_id,
#                                         "ocr": text,
#                                         "confidence": conf,
#                                         "minio_path": key,
#                                     })
#                             except Exception as e:
#                                 print(f"[ERROR] Upload failed for cam {cam_id}: {e}")
#                         except Exception as e:
#                             print(f"[ERROR] Plate recognition failed for cam {cam_id}: {e}")
#                 # === Dashboard forwarding (only when there are results) ===
#                 if collective_results:
#                     print("Collective results:", json.dumps(collective_results, indent=2))
#                     payload = {
#                         "results": collective_results,
#                         "timestamp": now,
#                     }
#                     message = json.dumps(payload)
#                     self._dashboard_queue.put(message)
#                 self.last_upload_time = now
#             except Exception as e:
#                 print(f"[ERROR] in upload loop: {e}")
#                 time.sleep(0.01)
#         print("[INFO] Upload thread stopped")

#     def is_black_frame(self, frame: np.ndarray) -> bool:
#         return bool(np.all(frame == 0))

#     def _download_and_save(self, key: str):
#         response = None
#         try:
#             response = self.store.client.get_object(self.store.bucket, key)
#             data = response.read()
#             local_path = os.path.join(self.download_dir, key.replace("/", "_") + ".jpg")
#             with open(local_path, "wb") as f:
#                 f.write(data)
#             print(f"[VERIFY] saved {local_path}")
#         except Exception as e:
#             print(f"[ERROR] Download failed for {key}: {e}")
#         finally:
#             if response:
#                 response.close()
#                 response.release_conn()

#     def get_status(self) -> Dict[str, Any]:
#         return {
#             "running": self.running,
#             "upload_interval": self.upload_interval,
#             "last_upload_time": self.last_upload_time,
#             "config_path": self.config_path,
#             "download_verify": self.download_verify,
#             "download_dir": self.download_dir,
#         }



import os
from typing import Optional, List, Dict, Any, Tuple
import threading
from queue import Queue
import time
import tempfile

import cv2
import yaml
import json
from fastapi import HTTPException
from pydantic import BaseModel
import numpy as np

from src.frame_gather import FrameSynchronizer
from src.minio_uplaoder import MinioFrameStore
from src.run_yolo import LicensePlateSystem

class UploaderConfig(BaseModel):
    upload_interval: float = 5.0
    download_verify: bool = False
    download_dir: str = "downloaded"
    target_width: int = 640

class FrameSyncUploaderService:
    def __init__(
        self,
        detector_model="./models/yolo12n_openvino_model",
        recognition_model="./models/rb_scaner.onnx",
    ):
        self.sync: Optional[FrameSynchronizer] = None
        self.store: Optional[MinioFrameStore] = None
        self.running = False
        self.upload_thread: Optional[threading.Thread] = None
        self.last_upload_time = 0.0
        # Defaults
        self.upload_interval = 5.0
        self.download_verify = False
        self.download_dir = "downloaded"
        self.target_width = 640
        # Default config path
        self.config_path = "./configs/config.yaml"
        self.plate_system = LicensePlateSystem(detector_model, recognition_model)
        # Thread synchronization
        self._stop_event = threading.Event()
        # Load config file if exists (for MinIO credentials, bucket, etc.)
        self.yaml_config = {}
        self._load_yaml_config()
        # Dashboard queue (sync Queue → async broadcaster)
        self._dashboard_queue: Queue = Queue()

    def _load_yaml_config(self):
        """Load YAML config (safe, with defaults where possible)"""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r") as f:
                    loaded = yaml.safe_load(f) or {}
                    self.yaml_config.update(loaded)
        except Exception as e:
            print(f"[WARN] Could not load config at init: {e}")

    def setup(self, config: UploaderConfig):
        """Setup the service with configuration"""
        self.upload_interval = config.upload_interval
        self.download_verify = config.download_verify
        self.download_dir = config.download_dir
        self.target_width = config.target_width
        if self.download_verify:
            os.makedirs(self.download_dir, exist_ok=True)
        self._load_yaml_config()
        self.sync = FrameSynchronizer(self.config_path)
        
        try:
            self.store = MinioFrameStore(
                endpoint="minio:9000",
                access_key="minioadmin",
                secret_key="minioadmin",
                bucket=self.yaml_config["bucket"],
            )
            
        except KeyError as e:
            raise ValueError(f"Missing required MinIO config key: {e}")

    def start(self, config: UploaderConfig):
        if self.running:
            return {"status": "already_running", "message": "Service is already running"}
        try:
            self.setup(config)
            self.sync.start()
            self._stop_event.clear()
            self.upload_thread = threading.Thread(target=self._upload_loop, daemon=True)
            self.upload_thread.start()
            self.running = True
            self.last_upload_time = time.time() - self.upload_interval
            return {
                "status": "started",
                "message": f"Frame sync uploader started with {self.upload_interval}s interval",
                "config": config.dict(),
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to start service: {str(e)}")

    def stop(self):
        if not self.running:
            return {"status": "already_stopped", "message": "Service is already stopped"}
        try:
            self._stop_event.set()
            if self.sync:
                self.sync.stop()
            if self.upload_thread and self.upload_thread.is_alive():
                self.upload_thread.join(timeout=5.0)
            self.running = False
            return {
                "status": "stopped",
                "message": "Frame sync uploader stopped",
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to stop service: {str(e)}")

    def _upload_loop(self):
        """Main upload loop (now slim): delegates heavy work to helpers."""
        CONFIDENCE_THRESHOLD = 0.94
        print(f"[INFO] Upload thread started with interval: {self.upload_interval}s")
        while not self._stop_event.is_set():
            try:
                data = self.sync.get_synchronized()
                if not data:
                    time.sleep(0.01)
                    continue

                frames, _ = data
                now = time.time()

                # interval check
                if not self._ready_to_upload(now):
                    time.sleep(0.01)
                    continue

                # filter and process
                non_black = self._filter_non_black_frames(frames)
                if not non_black:
                    self.last_upload_time = now
                    continue

                collective_results = []
                with tempfile.TemporaryDirectory() as temp_dir:
                    collective_results = self._process_and_upload_frames(
                        non_black, temp_dir, CONFIDENCE_THRESHOLD
                    )

                # dashboard forwarding
                if collective_results:
                    print("Collective results:", json.dumps(collective_results, indent=2))
                    payload = {"results": collective_results, "timestamp": now}
                    message = json.dumps(payload)
                    self._dashboard_queue.put(message)

                self.last_upload_time = now

            except Exception as e:
                print(f"[ERROR] in upload loop: {e}")
                time.sleep(0.01)
        print("[INFO] Upload thread stopped")


    def _ready_to_upload(self, now: float) -> bool:
        """Return True if enough time has passed since last upload."""
        return (now - self.last_upload_time) >= self.upload_interval


    def _filter_non_black_frames(self, frames: List[Tuple[np.ndarray, Any]]) -> List[Tuple[int, np.ndarray, Any]]:
        """
        Given the `frames` sequence returned by FrameSynchronizer,
        return a list of (cam_id, img_array, frame_number) for non-black frames.
        """
        non_black = []
        for cam_id, frame_tuple in enumerate(frames):
            img_array, num = frame_tuple
            try:
                if not self.is_black_frame(img_array):
                    non_black.append((cam_id, img_array, num))
            except Exception as e:
                print(f"[WARN] Error checking black frame for cam {cam_id}: {e}")
        return non_black


    def _process_and_upload_frames(
        self,
        non_black: List[Tuple[int, np.ndarray, Any]],
        temp_dir: str,
        confidence_threshold: float,
    ) -> List[Dict[str, Any]]:
        """
        Process each non-black frame:
        - save temp image
        - run plate recognition
        - filter by confidence_threshold
        - upload frame to MinIO
        - optionally verify download
        Returns a list of result dicts (same shape as original code's collective_results).
        """
        collective_results: List[Dict[str, Any]] = []

        for cam_id, img_array, num in non_black:
            img_path = os.path.join(temp_dir, f"frame_cam{cam_id}_{num}.jpg")
            try:
                success = cv2.imwrite(img_path, img_array)
                if not success:
                    print(f"[WARN] Failed to write temp image for cam {cam_id}")
                    continue
            except Exception as e:
                print(f"[WARN] Exception writing temp image for cam {cam_id}: {e}")
                continue

            try:
                output = self.plate_system([img_path])

                # Normalize various possible outputs into a list of (text, conf)
                plates = []
                if isinstance(output, list):
                    # cases: [] or [[(text,conf), ...]] or [(text,conf), ...]
                    if output and isinstance(output[0], list):
                        plates = output[0] if output else []
                    else:
                        plates = output
                elif isinstance(output, tuple) and len(output) >= 1:
                    plates = output[0] if output[0] else []
                else:
                    plates = []

                print(f"[OCR] cam={cam_id} plates: {plates}")

                # Filter high-confidence plates
                valid_plates: List[Tuple[str, float]] = []
                for result in plates:
                    if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], str) and result[0].strip()):
                        continue
                    try:
                        conf = float(result[1])
                    except (TypeError, ValueError):
                        continue
                    if conf > confidence_threshold:
                        valid_plates.append((result[0].strip(), conf))

                if not valid_plates:
                    continue

                # Sort by confidence descending
                valid_plates.sort(key=lambda x: x[1], reverse=True)

                # Upload frame and record results
                try:
                    key = self.store.upload_frame(img_array, cam_id=cam_id)
                    print(f"[UPLOAD] cam={cam_id} → {key} (plates: {len(valid_plates)})")
                    if self.download_verify:
                        try:
                            self._download_and_save(key)
                        except Exception as e:
                            print(f"[ERROR] Download verify failed for {key}: {e}")

                    for text, conf in valid_plates:
                        collective_results.append(
                            {
                                "cam_id": cam_id,
                                "ocr": text,
                                "confidence": conf,
                                "minio_path": key,
                            }
                        )

                except Exception as e:
                    print(f"[ERROR] Upload failed for cam {cam_id}: {e}")

            except Exception as e:
                print(f"[ERROR] Plate recognition failed for cam {cam_id}: {e}")

        return collective_results

    def is_black_frame(self, frame: np.ndarray) -> bool:
        return bool(np.all(frame == 0))

    def _download_and_save(self, key: str):
        response = None
        try:
            response = self.store.client.get_object(self.store.bucket, key)
            data = response.read()
            local_path = os.path.join(self.download_dir, key.replace("/", "_") + ".jpg")
            with open(local_path, "wb") as f:
                f.write(data)
            print(f"[VERIFY] saved {local_path}")
        except Exception as e:
            print(f"[ERROR] Download failed for {key}: {e}")
        finally:
            if response:
                response.close()
                response.release_conn()

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "upload_interval": self.upload_interval,
            "last_upload_time": self.last_upload_time,
            "config_path": self.config_path,
            "download_verify": self.download_verify,
            "download_dir": self.download_dir,
        }