"""Detectors return a list of boxes (x, y, w, h) per frame.

- MotionDetector: background subtraction (MOG2) + morphology + blob splitting. No model weights needed,
  works well for fixed overhead cameras.
- YoloDetector: optional, uses the `ultralytics` package if installed (pip install ultralytics) for
  real-world footage with people/vehicles.
"""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


class MotionDetector:
    def __init__(self, min_area: int = 250, split_area: int = 1800, history: int = 1500, var_threshold: float = 32):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=True)
        self.min_area, self.split_area = min_area, split_area
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def mask(self, frame: np.ndarray) -> np.ndarray:
        m = self.bg.apply(frame)
        _, m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)          # drop shadow pixels (value 127)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k3)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k7)
        return m

    def __call__(self, frame: np.ndarray) -> list[Box]:
        m = self.mask(frame)
        boxes: list[Box] = []
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            if area > self.split_area:
                boxes += self._split(m, c)
            else:
                boxes.append(cv2.boundingRect(c))
        return boxes

    def _split(self, mask: np.ndarray, contour) -> list[Box]:
        """Split a blob of several touching people using distance-transform peaks."""
        x, y, w, h = cv2.boundingRect(contour)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour - [x, y]], -1, 255, -1)
        blob &= mask[y:y + h, x:x + w]
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        peaks = (dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))) & (dist > 0.6 * dist.max())
        n, labels, stats, cents = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
        centers = cents[1:]
        if len(centers) <= 1:
            return [(x, y, w, h)]
        ys, xs = np.nonzero(blob)
        owner = np.argmin(((xs[:, None] - centers[None, :, 0]) ** 2 + (ys[:, None] - centers[None, :, 1]) ** 2), axis=1)
        out = []
        for k in range(len(centers)):
            px, py = xs[owner == k], ys[owner == k]
            if len(px) * 1.0 >= self.min_area * 0.6:
                out.append((x + int(px.min()), y + int(py.min()), int(px.max() - px.min() + 1), int(py.max() - py.min() + 1)))
        return out or [(x, y, w, h)]


class YoloDetector:
    def __init__(self, weights: str = "yolov8n.pt", classes: tuple[int, ...] = (0,), conf: float = 0.35):
        from ultralytics import YOLO  # optional dependency

        self.model, self.classes, self.conf = YOLO(weights), list(classes), conf

    def __call__(self, frame: np.ndarray) -> list[Box]:
        r = self.model(frame, classes=self.classes, conf=self.conf, verbose=False)[0]
        return [(int(x1), int(y1), int(x2 - x1), int(y2 - y1)) for x1, y1, x2, y2 in r.boxes.xyxy.tolist()]
