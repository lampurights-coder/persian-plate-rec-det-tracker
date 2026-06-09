"""Reference-counted MinIO object cleaner.

The same MinIO key (an annotated JPEG uploaded per camera per processing
cycle) may carry plates from **several** distinct ``(cam_id, track_id)``
identities at once. When voting finalises one of those tracks as a loser
we cannot blindly delete the key — another track in the same image may
have just been voted a winner and still needs that frame.

This class solves the problem with explicit reference counting:

* ``register(key, cam_id, track_id)`` — call once when an observation is
  added to a track for that key.
* ``mark_winner(key)`` — call when a track is voted as winner. The key
  becomes permanently protected: it will never be deleted, even after all
  other tracks release it.
* ``request_delete(key, cam_id, track_id, reason)`` — call for each losing
  observation. The reference is released. If, after release, no other
  ``(cam, track)`` still references the key AND no winner has protected
  it, the object is deleted from MinIO.
* ``release(key, cam_id, track_id)`` — release without requesting deletion
  (used for winning observations when the track was unanimous / tied).

All disposal goes through the configured ``minio_store.client`` so it
respects the same credentials and bucket as uploads.

When ``cleanup_minio=True`` (default), losers are **removed** via
``remove_object``. When ``cleanup_minio=False``, the same reference-count
rules apply but the object is **renamed** instead (``x.jpg`` →
``x_deleted.jpg``) — nothing is deleted from the bucket.

Logging
-------
Every delete is logged with the reason::

    [CLEAN] deleted cam_11/2026-05-18/2026_05_18_...jpg  reason=lost_to='34s49615'

When a delete is suppressed because another track still holds the key,
that is logged at DEBUG level — useful for diagnosing why a frame stayed.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional, Set, Tuple

logger = logging.getLogger("MinioCleaner")


def deleted_object_key(key: str) -> str:
    """Map ``path/foo.jpg`` → ``path/foo_deleted.jpg``."""
    if key.endswith(".jpg"):
        return key[:-4] + "_deleted.jpg"
    return key + "_deleted"


def parse_cleanup_minio(value: Any, default: bool = True) -> bool:
    """Coerce YAML / env config values to bool for ``cleanup_minio``."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


class MinioCleaner:
    """Reference-counted MinIO cleaner.

    Inputs
    ------
    * ``minio_store`` — an object exposing ``.client`` (a ``minio.Minio``
      instance) and ``.bucket`` (str). The existing
      :class:`src.minio_uplaoder.MinioFrameStore` satisfies this.

    Outputs
    -------
    * Side-effect only: ``remove_object`` (cleanup) or copy+remove rename
      (``cleanup_minio=False``).
    * Each operation logs its decision.
    """

    def __init__(
        self,
        minio_store: Optional[Any] = None,
        *,
        cleanup_minio: bool = True,
    ) -> None:
        self.minio_store = minio_store
        self.cleanup_minio = bool(cleanup_minio)
        self._refs: Dict[str, Set[Tuple[int, int]]] = {}
        self._protected: Set[str] = set()
        self._lock = threading.Lock()
        self._deleted_count = 0
        self._renamed_count = 0
        self._suppressed_count = 0
        logger.info("MinioCleaner initialised cleanup_minio=%s", self.cleanup_minio)

    # ── public API ────────────────────────────────────────────────────────────
    def register(self, key: str, cam_id: int, track_id: int) -> None:
        """Note that ``(cam_id, track_id)`` still references this key."""
        if not key:
            return
        with self._lock:
            self._refs.setdefault(key, set()).add((int(cam_id), int(track_id)))

    def mark_winner(self, key: str) -> None:
        """Protect a key from ever being deleted (a vote winner uses it)."""
        if not key:
            return
        with self._lock:
            self._protected.add(key)

    def release(self, key: str, cam_id: int, track_id: int) -> None:
        """Drop the reference for ``(cam_id, track_id)`` on this key.

        Used for winning observations: we don't want to delete, but we
        also don't need to keep the reference open.
        """
        if not key:
            return
        with self._lock:
            refs = self._refs.get(key)
            if refs is None:
                return
            refs.discard((int(cam_id), int(track_id)))
            if not refs:
                self._refs.pop(key, None)

    def request_delete(
        self,
        key: str,
        cam_id: int,
        track_id: int,
        reason: str = "vote_loser",
    ) -> bool:
        """Decrement the reference and dispose of the object if safe.

        When ``cleanup_minio`` is True, removes the object. When False,
        renames ``key`` to ``*_deleted.jpg`` instead.

        Returns ``True`` if delete/rename was actually performed.
        """
        if not key:
            return False
        with self._lock:
            refs = self._refs.get(key)
            if refs is not None:
                refs.discard((int(cam_id), int(track_id)))
                if not refs:
                    self._refs.pop(key, None)

            if key in self._protected:
                self._suppressed_count += 1
                logger.info(
                    "[CLEAN][SKIP] key=%s reason=%s — protected by another winner",
                    key,
                    reason,
                )
                return False

            still_referenced = key in self._refs and bool(self._refs[key])
            if still_referenced:
                self._suppressed_count += 1
                holders = ",".join(
                    f"cam{c}/track{t}" for c, t in self._refs[key]
                )
                logger.info(
                    "[CLEAN][SKIP] key=%s reason=%s — still held by [%s]",
                    key,
                    reason,
                    holders,
                )
                return False

            ok = self._dispose(key, reason)
            if ok:
                if self.cleanup_minio:
                    self._deleted_count += 1
                else:
                    self._renamed_count += 1
            return ok

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cleanup_minio": self.cleanup_minio,
                "tracked_keys": len(self._refs),
                "protected_keys": len(self._protected),
                "deleted_total": self._deleted_count,
                "renamed_total": self._renamed_count,
                "suppressed_total": self._suppressed_count,
            }

    # ── internals ────────────────────────────────────────────────────────────
    def _dispose(self, key: str, reason: str) -> bool:
        if self.cleanup_minio:
            return self._delete_object(key, reason)
        return self._rename_to_deleted(key, reason)

    def _delete_object(self, key: str, reason: str) -> bool:
        if self.minio_store is None:
            logger.info("[CLEAN][DRY] key=%s reason=%s (no minio_store)", key, reason)
            return False
        client = getattr(self.minio_store, "client", None)
        bucket = getattr(self.minio_store, "bucket", None)
        if client is None or bucket is None:
            logger.warning(
                "[CLEAN] cannot delete %s (missing client/bucket)", key
            )
            return False
        try:
            client.remove_object(bucket, key)
            logger.info("[CLEAN] deleted %s reason=%s", key, reason)
            return True
        except Exception as exc:
            logger.error(
                "[CLEAN] delete failed key=%s reason=%s err=%s",
                key,
                reason,
                exc,
            )
            return False

    def _rename_to_deleted(self, key: str, reason: str) -> bool:
        if self.minio_store is None:
            logger.info(
                "[CLEAN][DRY] key=%s reason=%s (no minio_store, rename skipped)",
                key,
                reason,
            )
            return False
        client = getattr(self.minio_store, "client", None)
        bucket = getattr(self.minio_store, "bucket", None)
        if client is None or bucket is None:
            logger.warning(
                "[CLEAN] cannot rename %s (missing client/bucket)", key
            )
            return False

        new_key = deleted_object_key(key)
        if new_key == key:
            logger.warning("[CLEAN] rename skipped — key unchanged: %s", key)
            return False

        try:
            from minio.commonconfig import CopySource
        except ImportError as exc:
            logger.error(
                "[CLEAN] rename failed key=%s reason=%s err=%s",
                key,
                reason,
                exc,
            )
            return False

        try:
            client.stat_object(bucket, key)
        except Exception:
            # Already renamed or missing — treat as success if dest exists.
            try:
                client.stat_object(bucket, new_key)
                logger.info(
                    "[CLEAN] renamed (already) %s -> %s reason=%s",
                    key,
                    new_key,
                    reason,
                )
                return True
            except Exception:
                logger.warning(
                    "[CLEAN] rename skipped — source missing: %s reason=%s",
                    key,
                    reason,
                )
                return False

        try:
            client.copy_object(
                bucket,
                new_key,
                CopySource(bucket, key),
            )
            client.remove_object(bucket, key)
            logger.info(
                "[CLEAN] renamed %s -> %s reason=%s",
                key,
                new_key,
                reason,
            )
            return True
        except Exception as exc:
            logger.error(
                "[CLEAN] rename failed key=%s -> %s reason=%s err=%s",
                key,
                new_key,
                reason,
                exc,
            )
            return False
