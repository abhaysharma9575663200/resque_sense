"""Privacy filter for saved crops of people.

Modes:
- ``blur_faces``: detect faces with OpenCV's YuNet model and blur them. If the face model
  cannot be loaded, the whole crop is pixelated instead (fails closed).
- ``pixelate``: pixelate the whole crop.
- ``off``: keep the crop as captured.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE


def pixelate(image: np.ndarray, blocks: int = 8) -> np.ndarray:
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        return image
    small = cv2.resize(
        image, (max(1, width // blocks), max(1, height // blocks)), interpolation=cv2.INTER_LINEAR
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


class Anonymizer:
    def __init__(self, mode: str = "blur_faces", models_dir: Path | None = None):
        if mode not in ("blur_faces", "pixelate", "off"):
            raise ValueError(f"Unknown privacy mode: {mode}")
        self.mode = mode
        self.model_file = Path(models_dir or ".") / YUNET_FILE
        self._detector = None
        self._unavailable = False

    def apply(self, image: np.ndarray) -> np.ndarray:
        if self.mode == "off" or image.size == 0:
            return image
        if self.mode == "pixelate":
            return pixelate(image)

        faces = self._faces(image)
        if faces is None:  # no face model: hide everything rather than leak faces
            return pixelate(image)
        out = image.copy()
        height, width = image.shape[:2]
        for x, y, w, h in faces:
            pad_w, pad_h = int(w * 0.15), int(h * 0.15)
            x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
            x2, y2 = min(width, x + w + pad_w), min(height, y + h + pad_h)
            if x2 > x1 and y2 > y1:
                out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], blocks=6)
        return out

    def _faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]] | None:
        detector = self._load()
        if detector is None:
            return None
        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(image)
        if faces is None:
            return []
        return [tuple(int(v) for v in face[:4]) for face in faces]

    def _load(self):
        if self._detector is not None or self._unavailable:
            return self._detector
        try:
            if not self.model_file.exists():
                self.model_file.parent.mkdir(parents=True, exist_ok=True)
                log.info("Downloading face model to %s", self.model_file)
                urllib.request.urlretrieve(YUNET_URL, self.model_file)  # noqa: S310 (fixed https URL)
            self._detector = cv2.FaceDetectorYN.create(str(self.model_file), "", (320, 320))
        except Exception as exc:  # network down, bad file, OpenCV without DNN
            log.warning("Face model unavailable (%s); saved crops will be pixelated", exc)
            self._unavailable = True
        return self._detector
