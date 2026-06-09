"""Tumbling-window majority vote for tracked license plates.

Each ``(cam_id, track_id)`` is voted in **independent, non-overlapping**
time buckets of length ``window_duration_seconds``. An observation's
timestamp decides which bucket it belongs to::

    window_index = floor(ts / window_duration_seconds)

Example with ``window_duration_seconds = 1.0`` at 5 fps:

* Window 0  (0.0–1.0 s): ``[A, A, A, B, B]`` → majority ``A`` → delete both ``B`` frames
* Window 1  (1.0–2.0 s): ``[A, B, B, B, C]`` → majority ``B`` → delete ``A`` and ``C`` frames
* Window 2  (2.0–3.0 s): ``[C, C, C, C, A]`` → majority ``C`` → delete ``A`` frame

Key properties
--------------
* Frames are **never** carried from one window to the next.
* No sliding overlap — tumbling windows only.
* Tracker ``track_id`` is preserved; voting is per-track inside each window.
* At window end: count OCR strings, pick the plurality winner, surface losers
  via :attr:`on_finalize` so the server can ``request_delete`` them from MinIO.
* Majority frames stay in MinIO (their ``cleaner.register`` refs remain until
  the track goes idle or a later window deletes them as losers).

When windows close
------------------
1. :meth:`add` — if a new observation belongs to a **later** window index than
   the buffer currently holds, the previous window is finalised first.
2. :meth:`collect_finalized` — periodic sweep (called from the voting loop)
   finalises any buffer whose window has ended globally
   (``now >= (window_index + 1) * window_duration_seconds``).

Thread-safety
-------------
``add`` and ``collect_finalized`` share one lock. Callbacks fire outside it.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("PlateVoting")


@dataclass
class TrackObservation:
    """One OCR hit attached to a ``(cam_id, track_id)`` in one time window."""

    ocr_text: str
    confidence: float
    minio_key: str
    bbox: Tuple[int, int, int, int]
    ts: float

    def to_payload(self) -> Dict[str, Any]:
        return {
            "ocr": self.ocr_text,
            "confidence": self.confidence,
            "minio_path": self.minio_key,
            "bbox": list(self.bbox),
            "ts": self.ts,
        }


@dataclass
class VoteResult:
    """Outcome of processing one completed tumbling window."""

    cam_id: int
    track_id: int
    window_index: int
    window_start: float
    window_end: float
    winner_text: str = ""
    winner_votes: int = 0
    total_votes: int = 0
    winning_observations: List[TrackObservation] = field(default_factory=list)
    losing_observations: List[TrackObservation] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    has_majority: bool = False
    is_tie: bool = False

    @property
    def is_unanimous(self) -> bool:
        return (
            self.has_majority
            and self.total_votes > 0
            and self.winner_votes == self.total_votes
        )


OnFinalize = Callable[[VoteResult], None]
OnDrop = Callable[[int, int, List[TrackObservation]], None]


class PlateVotingAggregator:
    """Tumbling-window majority vote keyed by ``(cam_id, track_id)``.

    Parameters
    ----------
    vote_window_seconds / window_duration_seconds:
        Length of each independent time bucket (e.g. ``1.0`` → windows
        ``[0,1)``, ``[1,2)``, ``[2,3)``, …).
    min_observations:
        Windows with fewer observations are discarded via :attr:`on_drop`
        (no majority is declared; MinIO cleanup is the caller's job on
        :attr:`on_finalize` losers only).
    on_finalize:
        ``f(VoteResult)`` when a window closes with a clear (non-tied)
        majority. The handler should ``request_delete`` every entry in
        ``losing_observations``. Winning frames are left in MinIO.
    on_drop:
        ``f(cam_id, track_id, observations)`` when a window is too short
        to vote or a track goes idle with a partial buffer. The server
        should release cleaner refs only — not delete MinIO objects.
    """

    def __init__(
        self,
        vote_window_seconds: float = 1.0,
        min_observations: int = 2,
        on_finalize: Optional[OnFinalize] = None,
        on_drop: Optional[OnDrop] = None,
        *,
        window_duration_seconds: Optional[float] = None,
    ) -> None:
        # ``window_duration_seconds`` alias; ``vote_window_seconds`` kept for
        # config backwards-compatibility with UploaderConfig.
        self.window_duration_seconds = float(
            window_duration_seconds
            if window_duration_seconds is not None
            else vote_window_seconds
        )
        self.vote_window_seconds = self.window_duration_seconds
        self.min_observations = max(1, int(min_observations))
        self.on_finalize = on_finalize
        self.on_drop = on_drop

        self._lock = threading.Lock()
        # Observations collected for the *current open* window only.
        self._observations: Dict[Tuple[int, int], List[TrackObservation]] = defaultdict(list)
        # Which tumbling-window index each track is currently filling.
        self._window_index: Dict[Tuple[int, int], int] = {}
        self._last_update: Dict[Tuple[int, int], float] = {}

    # ── public API ────────────────────────────────────────────────────────────
    def add(
        self,
        cam_id: int,
        track_id: int,
        ocr_text: str,
        confidence: float,
        minio_key: str,
        bbox,
        ts: Optional[float] = None,
    ) -> None:
        """Buffer one observation in its tumbling time window.

        If the observation's timestamp falls in a **new** window, the
        previous window for this track is finalised first (majority vote +
        loser deletion via :attr:`on_finalize`), then a fresh buffer opens.
        """
        text = (ocr_text or "").strip()
        if not text:
            return
        ts = ts if ts is not None else time.time()
        key = (int(cam_id), int(track_id))
        obs_window = self._window_index_for_ts(ts)

        try:
            bbox_t = (
                int(bbox[0]),
                int(bbox[1]),
                int(bbox[2]),
                int(bbox[3]),
            )
        except (TypeError, IndexError, ValueError):
            bbox_t = (0, 0, 0, 0)
        obs = TrackObservation(
            ocr_text=text,
            confidence=float(confidence),
            minio_key=str(minio_key),
            bbox=bbox_t,
            ts=ts,
        )

        pending_results: List[VoteResult] = []
        pending_drops: List[Tuple[int, int, List[TrackObservation]]] = []

        with self._lock:
            self._last_update[key] = ts
            current_idx = self._window_index.get(key)
            buf = self._observations[key]

            if current_idx is not None and obs_window > current_idx:
                # New window started — close the previous one first.
                result, drop = self._close_window_locked(key, buf, current_idx)
                buf.clear()
                if result is not None:
                    pending_results.append(result)
                if drop is not None:
                    pending_drops.append(drop)

            if current_idx is None or obs_window > self._window_index.get(key, -1):
                self._window_index[key] = obs_window

            if obs_window == self._window_index[key]:
                buf.append(obs)
            else:
                # Late frame for an already-closed window (clock skew / lag).
                logger.debug(
                    "[VOTING] cam=%s track=%s dropped late frame "
                    "(obs window=%d, current=%d, ts=%.3f)",
                    key[0],
                    key[1],
                    obs_window,
                    self._window_index[key],
                    ts,
                )

        self._fire_pending(pending_results, pending_drops)

    def collect_finalized(
        self,
        now: Optional[float] = None,
        force_all: bool = False,
    ) -> List[VoteResult]:
        """Close every open window that has ended (or all, on shutdown).

        Called periodically from the voting loop. Any track whose current
        window index is strictly less than the global "now" window, or
        whose window end time has passed, is finalised here.
        """
        now = now if now is not None else time.time()
        global_window = self._window_index_for_ts(now)
        pending_results: List[VoteResult] = []
        pending_drops: List[Tuple[int, int, List[TrackObservation]]] = []

        with self._lock:
            for key in list(self._observations.keys()):
                buf = self._observations[key]
                if not buf:
                    continue
                win_idx = self._window_index.get(key)
                if win_idx is None:
                    continue

                window_ended = force_all or win_idx < global_window
                if not window_ended:
                    continue

                result, drop = self._close_window_locked(key, buf, win_idx)
                buf.clear()
                self._window_index.pop(key, None)

                if result is not None:
                    pending_results.append(result)
                if drop is not None:
                    pending_drops.append(drop)

            # Retire tracks that went completely idle (no new frames).
            if force_all:
                idle_keys = list(self._last_update.keys())
            else:
                idle_keys = [
                    k
                    for k, last_ts in self._last_update.items()
                    if now - last_ts >= self.window_duration_seconds
                ]

            for key in idle_keys:
                buf = self._observations.pop(key, [])
                self._window_index.pop(key, None)
                self._last_update.pop(key, None)
                if buf:
                    pending_drops.append((key[0], key[1], buf))

        self._fire_pending(pending_results, pending_drops)
        return pending_results

    def get_winner(self, cam_id: int, track_id: int) -> Optional[str]:
        """Return ``None``.

        With tumbling windows there is no live "current winner" while a
        window is still open — the majority is only known at window end.
        Kept for API compatibility with callers that check this.
        """
        return None

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_tracks": len(self._observations),
                "buffered_observations": sum(
                    len(v) for v in self._observations.values()
                ),
                "window_duration_seconds": self.window_duration_seconds,
                "min_observations": self.min_observations,
                "open_windows": {
                    f"cam{c}_track{t}": idx
                    for (c, t), idx in self._window_index.items()
                },
            }

    # ── window helpers ────────────────────────────────────────────────────────
    def _window_index_for_ts(self, ts: float) -> int:
        return int(math.floor(ts / self.window_duration_seconds))

    def _window_bounds(self, window_index: int) -> Tuple[float, float]:
        start = window_index * self.window_duration_seconds
        return start, start + self.window_duration_seconds

    def _close_window_locked(
        self,
        key: Tuple[int, int],
        buf: List[TrackObservation],
        window_index: int,
    ) -> Tuple[Optional[VoteResult], Optional[Tuple[int, int, List[TrackObservation]]]]:
        """Vote on one completed window. Caller must hold ``_lock``."""
        cam_id, track_id = key
        window_start, window_end = self._window_bounds(window_index)

        if not buf:
            return None, None

        if len(buf) < self.min_observations:
            logger.info(
                "[VOTING] cam=%s track=%s window=%d dropped "
                "(%d obs < min=%d)",
                cam_id,
                track_id,
                window_index,
                len(buf),
                self.min_observations,
            )
            return None, (cam_id, track_id, list(buf))

        counts = Counter(o.ocr_text for o in buf)
        winner_text, winner_votes = counts.most_common(1)[0]
        tied = sum(1 for v in counts.values() if v == winner_votes) > 1

        if tied:
            logger.info(
                "[VOTING] cam=%s track=%s window=%d TIE — votes: [%s] — "
                "keeping all frames",
                cam_id,
                track_id,
                window_index,
                self._format_counts(dict(counts)),
            )
            return (
                VoteResult(
                    cam_id=cam_id,
                    track_id=track_id,
                    window_index=window_index,
                    window_start=window_start,
                    window_end=window_end,
                    total_votes=len(buf),
                    counts=dict(counts),
                    has_majority=False,
                    is_tie=True,
                ),
                None,
            )

        winners = [o for o in buf if o.ocr_text == winner_text]
        losers = [o for o in buf if o.ocr_text != winner_text]
        result = VoteResult(
            cam_id=cam_id,
            track_id=track_id,
            window_index=window_index,
            window_start=window_start,
            window_end=window_end,
            winner_text=winner_text,
            winner_votes=winner_votes,
            total_votes=len(buf),
            winning_observations=winners,
            losing_observations=losers,
            counts=dict(counts),
            has_majority=True,
            is_tie=False,
        )
        return result, None

    def _fire_pending(
        self,
        results: List[VoteResult],
        drops: List[Tuple[int, int, List[TrackObservation]]],
    ) -> None:
        for result in results:
            self._log_result(result)
            if result.has_majority and self.on_finalize is not None:
                try:
                    self.on_finalize(result)
                except Exception:
                    logger.exception("on_finalize callback failed")

        for cam_id, track_id, obs in drops:
            if self.on_drop is not None:
                try:
                    self.on_drop(cam_id, track_id, obs)
                except Exception:
                    logger.exception("on_drop callback failed")

    # ── logging ───────────────────────────────────────────────────────────────
    @staticmethod
    def _format_counts(counts: Dict[str, int]) -> str:
        return ", ".join(
            f"{t!r}={c}"
            for t, c in sorted(counts.items(), key=lambda x: -x[1])
        )

    def _log_result(self, r: VoteResult) -> None:
        if not r.has_majority:
            return
        bits = self._format_counts(r.counts)
        if r.is_unanimous:
            logger.info(
                "[VOTING] cam=%s track=%s window=%d [%.1f–%.1f) "
                "winner=%r (%d/%d) UNANIMOUS — [%s]",
                r.cam_id,
                r.track_id,
                r.window_index,
                r.window_start,
                r.window_end,
                r.winner_text,
                r.winner_votes,
                r.total_votes,
                bits,
            )
        else:
            logger.info(
                "[VOTING] cam=%s track=%s window=%d [%.1f–%.1f) "
                "winner=%r (%d/%d) — [%s]",
                r.cam_id,
                r.track_id,
                r.window_index,
                r.window_start,
                r.window_end,
                r.winner_text,
                r.winner_votes,
                r.total_votes,
                bits,
            )
        for loser in r.losing_observations:
            logger.warning(
                "[VOTING][MISTAKE] cam=%s track=%s window=%d "
                "wrong_ocr=%r conf=%.3f frame=%s lost_to=%r",
                r.cam_id,
                r.track_id,
                r.window_index,
                loser.ocr_text,
                loser.confidence,
                loser.minio_key,
                r.winner_text,
            )
