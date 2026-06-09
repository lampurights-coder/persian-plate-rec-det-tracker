import logging

import cv2
import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger("kmeans_toggler")


class KMeansColorToggler:
    """Toggle plate image colours to pure black/white via k-means (k=2).

    Algorithm
    ---------
    1. Perform k-means (k=2) on all pixels in RGB space.
    2. Find which cluster centroid is closer to white (255, 255, 255).
    3. Pixels of that cluster → black; the other cluster → white.

    The logic is counter-intuitive by design: the cluster nearest to white
    is the plate background, which should contrast the dark characters, so
    it becomes black and the characters become white — producing a high-
    contrast binary image that OCR engines handle well.

    Input/output are OpenCV **BGR** ``numpy`` arrays so the caller never
    needs to convert.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    @staticmethod
    def _dist_to_white(rgb: np.ndarray) -> float:
        return float(np.linalg.norm(rgb - np.array([255.0, 255.0, 255.0])))

    def toggle_array(self, img_bgr: np.ndarray) -> np.ndarray:
        """Apply the k-means colour toggle to a BGR numpy array.

        Parameters
        ----------
        img_bgr:
            OpenCV BGR image (uint8, shape H×W×3).  A single-pixel or
            degenerate image is returned unchanged.

        Returns
        -------
        np.ndarray
            BGR uint8 image of the same shape with every pixel set to
            either pure black or pure white.
        """
        if img_bgr is None or img_bgr.size == 0:
            return img_bgr

        h, w = img_bgr.shape[:2]
        if h == 0 or w == 0:
            return img_bgr

        # Work in RGB so cluster centres are comparable to (255,255,255).
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pixels = img_rgb.reshape(-1, 3).astype(np.float32)

        if len(pixels) < 2:
            return img_bgr

        try:
            kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(pixels)
            centers = kmeans.cluster_centers_
        except Exception as exc:
            logger.error("KMeans failed on plate crop (%dx%d): %s", w, h, exc)
            return img_bgr

        dist0 = self._dist_to_white(centers[0])
        dist1 = self._dist_to_white(centers[1])
        # Cluster closer to white → becomes black (background → dark)
        cluster_to_black = 0 if dist0 <= dist1 else 1
        cluster_to_white = 1 - cluster_to_black

        new_rgb = np.empty((len(labels), 3), dtype=np.uint8)
        new_rgb[labels == cluster_to_black] = [0, 0, 0]
        new_rgb[labels == cluster_to_white] = [255, 255, 255]

        toggled_rgb = new_rgb.reshape(h, w, 3)
        return cv2.cvtColor(toggled_rgb, cv2.COLOR_RGB2BGR)
