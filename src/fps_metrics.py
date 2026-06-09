"""Sliding-window FPS + lifetime processing counters.

Tracks how many frames / batches the pipeline processed and exposes
both a windowed FPS (last N seconds) and a lifetime average.
"""

import time
from collections import deque
from typing import Any, Dict, Optional


class FPSMetrics:
    def __init__(self, window_seconds: float = 10.0):
        self._fps_window_seconds = window_seconds
        self._processed_timestamps: deque = deque()
        self._processed_batches = 0
        self._processed_frames = 0
        self._processed_batches_with_results = 0
        self._metrics_started_at = time.time()
        self._last_processed_at: Optional[float] = None

    def reset(self) -> None:
        """Re-arm the counters; call on service (re)start."""
        self._processed_timestamps.clear()
        self._processed_batches = 0
        self._processed_frames = 0
        self._processed_batches_with_results = 0
        self._metrics_started_at = time.time()
        self._last_processed_at = None

    def record(self, frame_count: int, had_results: bool) -> None:
        """Register a completed processing batch."""
        now = time.time()
        self._processed_batches += 1
        self._processed_frames += frame_count
        self._last_processed_at = now
        if had_results:
            self._processed_batches_with_results += 1
        self._processed_timestamps.append(now)
        # Evict timestamps that fell out of the sliding window.
        cutoff = now - self._fps_window_seconds
        while self._processed_timestamps and self._processed_timestamps[0] < cutoff:
            self._processed_timestamps.popleft()

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        elapsed = max(now - self._metrics_started_at, 1e-6)
        window_fps = len(self._processed_timestamps) / self._fps_window_seconds
        avg_fps = self._processed_batches / elapsed
        return {
            "window_seconds": self._fps_window_seconds,
            "processing_fps_window": window_fps,
            "processing_fps_average": avg_fps,
            "processed_batches_total": self._processed_batches,
            "processed_frames_total": self._processed_frames,
            "processed_batches_with_results_total": self._processed_batches_with_results,
            "last_processed_at": self._last_processed_at,
        }
