"""Second stage: run a pose model on each detection to confirm a human body.

Detection -> padded crop -> pose model -> body check -> posture. Detections with no body are
rejected: never logged, never alerted, returned separately so the console can show them.
Detections too small for keypoints (aerial people a few pixels tall) are kept unchecked with
an unknown posture: removing them would lose the people a drone search exists to find.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

import numpy as np

from .schemas import PRIORITY_RANK, Detection
from .settings import Settings
from .triage import OFF, REJECTED, UNCHECKED, BodyCheck, body_check, posture_from

log = logging.getLogger(__name__)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def apply_check(det: Detection, check: BodyCheck) -> Detection:
    """Write posture, priority and evidence from a body check into a detection."""
    posture, level = posture_from(check)
    det["posture"] = posture
    det["triage_level"] = level
    det["priority_rank"] = PRIORITY_RANK[level]
    det["verification"] = check.status
    det["keypoints"] = check.visible
    return det


class PoseVerifier:
    def __init__(
        self,
        model_path: str,
        *,
        device: str | None = None,
        min_height: int = 48,
        imgsz: int = 256,
        keypoint_conf: float = 0.5,
        pad: float = 0.25,
        max_checks: int = 32,
        model=None,
    ):
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_path)
        self.model = model
        self.model_name = model_path.replace("\\", "/").rsplit("/", 1)[-1]
        self.device = device
        self.min_height = min_height
        self.imgsz = imgsz
        self.keypoint_conf = keypoint_conf
        self.pad = pad
        self.max_checks = max_checks
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, s: Settings) -> PoseVerifier:
        return cls(
            s.pose_model_path,
            device=s.device,
            min_height=s.verify_min_height,
            keypoint_conf=s.verify_keypoint_conf,
        )

    def _window(self, box: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        margin = int(self.pad * max(x2 - x1, y2 - y1))
        return max(0, x1 - margin), max(0, y1 - margin), min(width, x2 + margin), min(height, y2 + margin)

    def check(self, frame: np.ndarray, boxes: Sequence[Sequence[int]]) -> list[BodyCheck]:
        """One BodyCheck per box. Boxes shorter than ``min_height`` px are left unchecked."""
        checks = [BodyCheck(UNCHECKED) for _ in boxes]
        height, width = frame.shape[:2]
        todo = [i for i, b in enumerate(boxes) if b[3] - b[1] >= self.min_height][: self.max_checks]
        if not todo:
            return checks

        crops, windows = [], []
        for i in todo:
            window = self._window(boxes[i], width, height)
            crops.append(np.ascontiguousarray(frame[window[1] : window[3], window[0] : window[2]]))
            windows.append(window)
        args = {"imgsz": self.imgsz, "conf": 0.25, "verbose": False}
        if self.device is not None:
            args["device"] = self.device
        with self._lock:
            results = self.model.predict(crops, **args)

        for i, window, result in zip(todo, windows, results, strict=True):
            x0, y0 = window[0], window[1]
            target = [boxes[i][0] - x0, boxes[i][1] - y0, boxes[i][2] - x0, boxes[i][3] - y0]
            kpts = None
            if result.boxes is not None and len(result.boxes) and result.keypoints is not None:
                overlaps = [_iou(target, b) for b in result.boxes.xyxy.cpu().numpy()]
                best = int(np.argmax(overlaps))
                if overlaps[best] >= 0.3:
                    kpts = result.keypoints.data[best].cpu().numpy()
            checks[i] = body_check(kpts, self.keypoint_conf)
        return checks

    def apply(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> tuple[list[Detection], list[Detection]]:
        """Split detections into (people, rejected), with posture from the body check."""
        checks = self.check(frame, [d["box"] for d in detections])
        kept, rejected = [], []
        for det, check in zip(detections, checks, strict=True):
            if check.status == REJECTED:
                det["verification"] = REJECTED
                det["keypoints"] = check.visible
                det["posture"] = "No human body found"
                rejected.append(det)
            else:
                kept.append(apply_check(det, check))
        return kept, rejected


def mark_unverified(detections: list[Detection]) -> list[Detection]:
    """Body check switched off: every detection gets an unknown posture, never CRITICAL."""
    for det in detections:
        apply_check(det, BodyCheck(OFF))
    return detections
