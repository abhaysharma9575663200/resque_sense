"""YOLO person detector with optional tiled inference and built-in trackers."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable

import cv2
import numpy as np
from ultralytics import YOLO

from .schemas import PRIORITY_RANK, Detection
from .settings import Settings, get_settings
from .tiling import predict_tiled
from .triage import OFF, BodyCheck, posture_from

log = logging.getLogger(__name__)

PERSON_CLASS = 0

HUD_COLORS = {
    "CRITICAL": (48, 59, 255),
    "WARNING": (0, 149, 255),
    "AMBULATORY": (52, 199, 52),
}


def _check_threshold(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _check_frame(frame: np.ndarray) -> None:
    if frame is None:
        raise ValueError("Input frame is empty")
    if not isinstance(frame, np.ndarray):
        raise TypeError("Frame must be a NumPy array")
    if frame.size == 0:
        raise ValueError("Input frame contains no image data")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")


class ResQSenseEngine:
    """Detects people in BGR frames.

    Priority labels are experimental visual heuristics, NOT medically validated triage.
    One engine is safe to share between threads: inference is serialized by a lock.
    """

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        image_size: int = 640,
        tile_size: int = 512,
        tile_overlap: float = 0.2,
        augment: bool = False,
    ):
        self.model_path = str(model_path)
        self.augment = bool(augment)  # test-time augmentation (flips and scales), slower
        self.device = device
        self.image_size = int(image_size)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")

        self.model = YOLO(self.model_path)
        self._lock = threading.Lock()
        self._reset_tracks = True
        log.info("Loaded model %s", self.model_path)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ResQSenseEngine:
        s = settings or get_settings()
        return cls(
            s.model_path,
            device=s.device,
            image_size=s.image_size,
            tile_size=s.tile_size,
            tile_overlap=s.tile_overlap,
        )

    # ------------------------------------------------------------------ inference

    def warmup(self) -> None:
        """Run one dummy inference so the first real request is not slow."""
        self.detect(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        tiled: bool = False,
    ) -> tuple[list[Detection], float]:
        """Detect people. Returns (detections, latency in ms)."""
        start = time.perf_counter()
        _check_frame(frame)
        conf = _check_threshold("Confidence threshold", conf_threshold)
        iou = _check_threshold("IoU threshold", iou_threshold)

        with self._lock:
            if tiled:
                boxes, scores, classes = predict_tiled(
                    self.model,
                    frame,
                    conf=conf,
                    iou=iou,
                    imgsz=self.image_size,
                    tile=self.tile_size,
                    overlap=self.tile_overlap,
                    device=self.device,
                    augment=self.augment,
                )
            else:
                results = self.model.predict(source=frame, **self._predict_args(conf, iou))
                boxes, scores, classes = self._arrays(results)

        detections = self._to_detections(frame, boxes, scores, classes)
        return detections, (time.perf_counter() - start) * 1000

    def track(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        tracker: str = "bytetrack",
    ) -> tuple[list[Detection], float]:
        """Detect and track with Ultralytics ByteTrack / BoT-SORT across calls."""
        start = time.perf_counter()
        _check_frame(frame)
        conf = _check_threshold("Confidence threshold", conf_threshold)
        iou = _check_threshold("IoU threshold", iou_threshold)

        with self._lock:
            persist = not self._reset_tracks
            self._reset_tracks = False
            results = self.model.track(
                source=frame, persist=persist, tracker=f"{tracker}.yaml", **self._predict_args(conf, iou)
            )
            boxes, scores, classes = self._arrays(results)
            ids = None
            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                ids = results[0].boxes.id.detach().cpu().numpy().astype(int)

        detections = self._to_detections(frame, boxes, scores, classes, ids)
        return detections, (time.perf_counter() - start) * 1000

    def reset_tracking(self) -> None:
        """Start new track IDs on the next track() call (e.g. a new video)."""
        self._reset_tracks = True

    # ------------------------------------------------------------------ helpers

    def _predict_args(self, conf: float, iou: float) -> dict:
        args = {
            "conf": conf,
            "iou": iou,
            "classes": [PERSON_CLASS],
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.augment:
            args["augment"] = True
        if self.device is not None:
            args["device"] = self.device
        return args

    @staticmethod
    def _arrays(results) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return np.zeros((0, 4), dtype=np.float32), empty, empty
        boxes = results[0].boxes
        return (
            boxes.xyxy.detach().cpu().numpy(),
            boxes.conf.detach().cpu().numpy(),
            boxes.cls.detach().cpu().numpy(),
        )

    def _to_detections(
        self,
        frame: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        ids: Iterable[int] | None = None,
    ) -> list[Detection]:
        height, width = frame.shape[:2]
        names = self.model.names if isinstance(self.model.names, dict) else {}
        id_list = list(ids) if ids is not None else [None] * len(boxes)
        detections: list[Detection] = []

        for coords, score, cls, track_id in zip(boxes, scores, classes, id_list, strict=False):
            if len(coords) != 4 or not np.all(np.isfinite(coords)):
                continue
            x1 = max(0, min(width - 1, int(coords[0])))
            y1 = max(0, min(height - 1, int(coords[1])))
            x2 = max(0, min(width - 1, int(coords[2])))
            y2 = max(0, min(height - 1, int(coords[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            posture, triage = posture_from(BodyCheck(OFF))  # the pipeline's body check refines it
            class_id = int(cls)
            det: Detection = {
                "box": [x1, y1, x2, y2],
                "confidence": float(score),
                "class_id": class_id,
                "class_name": names.get(class_id, str(class_id)),
                "posture": posture,
                "triage_level": triage,
                "priority_rank": PRIORITY_RANK[triage],
                "aspect_ratio": round((x2 - x1) / max(1, y2 - y1), 3),
                "verification": OFF,
                "keypoints": 0,
            }
            if track_id is not None:
                det["tracker_id"] = int(track_id)
            detections.append(det)
        return detections

    # ------------------------------------------------------------------ drawing

    def draw_hud(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        latency_ms: float = 0.0,
        filter_name: str = "Normal",
        sector_name: str = "",
        fps: float | None = None,
    ) -> np.ndarray:
        output = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, det["box"])
            level = det.get("triage_level", "WARNING")
            color = HUD_COLORS.get(level, (255, 255, 0))
            label = f"ID {det.get('tracker_id', '-')} {level} {det.get('confidence', 0):.2f}"
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        status = f"{sector_name} | {filter_name} | {latency_ms:.1f} ms"
        if fps is not None:
            status += f" | {fps:.1f} FPS"
        cv2.putText(output, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return output
