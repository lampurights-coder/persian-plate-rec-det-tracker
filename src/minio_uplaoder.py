import io
import json
import logging
import queue
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Union
import os 

import cv2
import numpy as np
import pytz
from minio import Minio
from minio.error import S3Error

logger = logging.getLogger("MinioFrameStore")


class MinioFrameStore:
    def __init__(
        self,
        endpoint: str = os.getenv("MINIO_ENDPOINT", "localhost:9000"),
        access_key: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key: str = os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        bucket: str = "detector-frames",
        secure: bool = False,
        prefix: Optional[str] = None,
        create_bucket: bool = True,
        region: Optional[str] = None,
        use_iran_time: bool = True,
        timeout: int = 60,
    ):
        """
        Synchronous MinIO uploader.

        Args:
            endpoint: hostname:port for MinIO.
            access_key / secret_key: credentials.
            bucket: bucket name to use/create.
            prefix: optional key prefix (no leading/trailing slash).
            create_bucket: create bucket if missing.
            use_iran_time: True -> use Asia/Tehran timezone; False -> use UTC.
        """
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            region=region,
        )
        self.bucket = bucket
        self.prefix = prefix.strip("/") if prefix else None
        self.use_iran_time = use_iran_time
        self.iran_tz = pytz.timezone("Asia/Tehran")

        if create_bucket:
            try:
                if not self.client.bucket_exists(self.bucket):
                    self.client.make_bucket(self.bucket)
                    logger.info("Created MinIO bucket: %s", self.bucket)
            except Exception as e:
                logger.exception("Could not ensure bucket exists: %s", e)
                raise

    def _make_key(
        self,
        cam_id: Union[int, str],
        when_ts: Optional[float] = None,
        filename: Optional[str] = None,
    ) -> str:
        """
        Make a deterministic key given a timestamp (when_ts). If when_ts is None,
        the current time (with chosen timezone) will be used — call this at the time
        you want the key to represent (important for async path).
        """
        if self.use_iran_time:
            when = (
                datetime.fromtimestamp(when_ts, tz=self.iran_tz)
                if when_ts is not None
                else datetime.now(self.iran_tz)
            )
        else:
            # use UTC when not using iran time
            when = (
                datetime.fromtimestamp(when_ts, tz=timezone.utc)
                if when_ts is not None
                else datetime.now(timezone.utc)
            )
        date = when.strftime("%Y-%m-%d")
        ts = when.strftime("%Y_%m_%d_%H_%M_%S_%f")
        fname = filename or f"{ts}.jpg"
        parts = []
        if self.prefix:
            parts.append(self.prefix)
        parts.append(str(cam_id))
        parts.append(date)
        parts.append(fname)
        return "/".join(parts)

    def _encode_if_needed(self, frame: Union[np.ndarray, bytes, bytearray]) -> bytes:
        """
        Return bytes for given frame. If numpy array, encode as JPEG.
        """
        if isinstance(frame, (bytes, bytearray)):
            return bytes(frame)
        if isinstance(frame, np.ndarray):
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("cv2.imencode failed")
            return buf.tobytes()
        raise TypeError(f"Unsupported frame type: {type(frame)}")

    def upload_bytes(
        self,
        data: bytes,
        key: str,
        meta: Optional[Dict[str, Any]] = None,
        content_type: str = "image/jpeg",
    ) -> str:
        """
        Upload pre-encoded bytes to MinIO using a precomputed key.
        Returns the object key.
        """
        try:
            stream = io.BytesIO(data)
            stream.seek(0)
            self.client.put_object(
                self.bucket, key, stream, length=len(data), content_type=content_type
            )
            logger.debug("Uploaded image to %s/%s", self.bucket, key)

            if meta is not None:
                try:
                    meta_bytes = json.dumps(meta, default=str).encode("utf-8")
                    meta_key = key + ".json"
                    self.client.put_object(
                        self.bucket,
                        meta_key,
                        io.BytesIO(meta_bytes),
                        len(meta_bytes),
                        content_type="application/json",
                    )
                    logger.debug("Uploaded metadata to %s/%s", self.bucket, meta_key)
                except Exception:
                    logger.exception("Failed to upload metadata for key %s", key)
            return key
        except S3Error as e:
            logger.exception(
                "S3Error uploading frame to %s/%s: %s", self.bucket, key, e
            )
            raise
        except Exception as e:
            logger.exception(
                "Unexpected error uploading frame to %s/%s: %s", self.bucket, key, e
            )
            raise

    def upload_frame(
        self,
        frame: Union[np.ndarray, bytes, bytearray],
        cam_id: Union[int, str],
        when_ts: Optional[float] = None,
        filename: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        content_type: str = "image/jpeg",
    ) -> str:
        """
        Encode and upload image and optional metadata. Returns the image object key.
        """
        data = self._encode_if_needed(frame)
        key = self._make_key(cam_id=cam_id, when_ts=when_ts, filename=filename)
        return self.upload_bytes(data, key, meta=meta, content_type=content_type)


class MinioAsyncFrameStore:
    """
    Background uploader. Non-blocking 'put' calls enqueue the upload and return immediately.
    Call .close() to flush and stop the worker thread.

    Important: the returned key from put() is the final object key that will be uploaded,
    because the key and bytes are computed at enqueue time (no re-computation later).
    """

    def __init__(
        self,
        endpoint: str = os.getenv("MINIO_ENDPOINT", "localhost:9000"),
        access_key: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key: str = os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        bucket: str = "detector-frames",
        secure: bool = False,
        prefix: Optional[str] = None,
        create_bucket: bool = True,
        max_queue: int = 1000,
        worker_count: int = 1,
        use_iran_time: bool = True,
        region: Optional[str] = None,
    ):
        self.store = MinioFrameStore(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            bucket=bucket,
            secure=secure,
            prefix=prefix,
            create_bucket=create_bucket,
            region=region,
            use_iran_time=use_iran_time,
        )
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop_event = threading.Event()
        self.workers = []
        for i in range(worker_count):
            t = threading.Thread(
                target=self._worker_loop, daemon=True, name=f"MinioAsyncWorker-{i}"
            )
            t.start()
            self.workers.append(t)
        logger.info("Started MinioAsyncFrameStore workers: %d", len(self.workers))

    def put(
        self,
        frame: Union[np.ndarray, bytes, bytearray],
        cam_id: Union[int, str],
        when_ts: Optional[float] = None,
        filename: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        content_type: str = "image/jpeg",
    ) -> Optional[str]:
        """
        Enqueue an upload. Non-blocking unless queue is full.
        Returns the object key if enqueued, None if queue is full.

        IMPORTANT: we compute the encoded bytes and the object key now so the returned
        key matches the final stored object's path.
        """
        try:
            data = self.store._encode_if_needed(frame)
        except Exception as e:
            logger.exception("Failed to encode frame for cam %s: %s", cam_id, e)
            return None

        key = self.store._make_key(cam_id=cam_id, when_ts=when_ts, filename=filename)
        try:
            # enqueue (data_bytes, key, meta, content_type)
            self.q.put_nowait((data, key, meta, content_type))
            return key
        except queue.Full:
            logger.warning("MinIO upload queue full, dropping frame for cam %s", cam_id)
            return None

    def _worker_loop(self):
        """
        Worker consumes (data, key, meta, content_type) items and uploads them.
        The loop exits after stop_event is set and the queue is drained.
        """
        while True:
            if self._stop_event.is_set() and self.q.empty():
                break
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                data, key, meta, content_type = item
                try:
                    self.store.upload_bytes(
                        data, key, meta=meta, content_type=content_type
                    )
                except Exception:
                    logger.exception("Async upload failed for key %s", key)
            finally:
                self.q.task_done()

    def close(self, wait: bool = True, timeout: Optional[float] = None):
        """
        Stop workers. If wait True, drains the queue first (blocks until queue empty).
        If wait False, sets stop event and returns immediately (ongoing uploads may be dropped).
        """
        if wait:
            logger.info(
                "Waiting for upload queue to drain (size=%d)...", self.q.qsize()
            )
            self.q.join()
        self._stop_event.set()

        # join workers, with optional timeout per thread
        for t in self.workers:
            t.join(timeout=timeout or 1.0)
        logger.info("MinioAsyncFrameStore stopped.")
