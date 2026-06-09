import asyncio
import logging
import os
import time
from collections import deque
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import cv2
import msgpack
import numpy as np
import websockets
import yaml
from fastapi import HTTPException
from pydantic import BaseModel

from src.frame_gather import FrameSynchronizer
from src.minio_cleaner import MinioCleaner, parse_cleanup_minio
from src.minio_uplaoder import MinioFrameStore
from src.tracker import PlateTracker
from src.voting import PlateVotingAggregator, VoteResult
from utilis.config import load_config
from utilis.drawing import _draw_bboxes_and_text

# Configure root logger
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
log_level = getattr(
    logging, load_config("./configs/config.yaml")["log_level"], logging.ERROR
)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LicensePlateServer")


class UploaderConfig(BaseModel):
    upload_interval: float = 0.1
    download_verify: bool = False
    download_dir: str = "downloaded"
    target_width: int = 640
    # voting / tracking
    vote_window_seconds: float = 3.0
    vote_min_observations: int = 2
    confidence_threshold: float = 0.94
    # tracker
    plate_class_id: int = 30
    detect_conf_thresh: float = 0.2
    strip_height: int = 50
    reid_weights_path: str = "osnet_x0_25_msmt17.pt"


class LicensePlateServer:
    """FastAPI-backed plate recognition + tracking + majority-vote service.

    Per processing cycle:
      1. Grab synchronised frames from every camera.
      2. Run :class:`PlateTracker` on all frames at once → list of
         ``{cam_id, track_id, ocr, confidence, bbox}``.
      3. Filter by ``confidence_threshold``.
      4. For each camera that produced a valid plate: annotate the frame,
         upload it once to MinIO, register the key with every
         ``(cam_id, track_id)`` observation present.
      5. Add each observation to the :class:`PlateVotingAggregator`.
      6. Call ``voting.collect_finalized()``. For each finalised vote:
         - Broadcast the winning observation over WebSocket.
         - Tell :class:`MinioCleaner` that the winning frames are
           protected (``mark_winner``).
         - Tell :class:`MinioCleaner` to delete every losing key.
           The cleaner only deletes a key when no other open or winning
           track still needs it.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9101,
        detector_model: str = "./models/best.engine",
        recognition_model: str = "./models/rb_scaner_fp16.engine",
    ):
        self.host = host
        self.port = port
        self._task = None
        self.sync: Optional[FrameSynchronizer] = None
        self.store: Optional[MinioFrameStore] = None
        self.cleaner: Optional[MinioCleaner] = None
        self.running = False
        self.last_upload_time = 0.0
        self.upload_interval = 0.1
        self.download_verify = False
        self.download_dir = "downloaded"
        self.target_width = 640

        self.config_path = "./configs/config.yaml"
        self.detector_model = detector_model
        self.recognition_model = recognition_model
        self.confidence_threshold = 0.94

        self._stop_event = asyncio.Event()
        self.yaml_config: Dict[str, Any] = {}
        self._load_yaml_config()

        # Tracker / voting / cleaning components — created in setup()
        self.tracker: Optional[PlateTracker] = None
        self.voting: Optional[PlateVotingAggregator] = None
        self._voting_lock = asyncio.Lock()

        self.dashboard_ws_url = self.yaml_config.get("dashboard_ws")
        self._dashboard_ws = None
        self.connected = set()
        self._packer = msgpack.Packer(use_bin_type=True)
        self._asyncio_loop: Optional[asyncio.AbstractEventLoop] = None
        self._send_queue: Optional[asyncio.Queue] = None
        self._sender_task: Optional[asyncio.Task] = None
        self._voting_task: Optional[asyncio.Task] = None
        self._dashboard_send_timeout = 2.0
        self._dropped_messages = 0

        # Metrics
        self._fps_window_seconds = 10.0
        self._processed_timestamps: deque = deque()
        self._processed_batches = 0
        self._processed_frames = 0
        self._processed_batches_with_results = 0
        self._metrics_started_at = time.time()
        self._last_processed_at: Optional[float] = None

    # ── config / setup ───────────────────────────────────────────────────────
    def _load_yaml_config(self):
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r") as f:
                    loaded = yaml.safe_load(f) or {}
                    self.yaml_config.update(loaded)
        except Exception as e:
            logger.error(f"Could not load config at init: {e}")

    def setup(self, config: UploaderConfig):
        """Initialise components based on UploaderConfig."""
        self.upload_interval = config.upload_interval
        self.download_verify = config.download_verify
        self.download_dir = config.download_dir
        self.target_width = config.target_width
        self.confidence_threshold = float(config.confidence_threshold)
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

        self.cleaner = MinioCleaner(
            self.store,
            cleanup_minio=parse_cleanup_minio(self.yaml_config.get("cleanup_minio")),
        )

        cam_ids = [int(cam["id"]) for cam in self.yaml_config.get("rtsp_urls", [])]
        self.tracker = PlateTracker(
            detector_model=self.detector_model,
            recognition_model=self.recognition_model,
            cam_ids=cam_ids,
            reid_weights_path=config.reid_weights_path,
            conf_thresh=config.detect_conf_thresh,
            plate_class_id=config.plate_class_id,
            strip_height=config.strip_height,
        )

        self.voting = PlateVotingAggregator(
            vote_window_seconds=config.vote_window_seconds,
            min_observations=config.vote_min_observations,
            on_finalize=self._on_vote_finalized,
            on_drop=self._on_track_dropped,
        )
        logger.info(
            "Tracker / voting wired: cams=%s vote_window=%.1fs min_obs=%d conf>=%.2f",
            cam_ids,
            config.vote_window_seconds,
            config.vote_min_observations,
            self.confidence_threshold,
        )
    
    