"""Turns detections into stored incidents: privacy-filtered crop + database row + alert."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

import cv2
import numpy as np

from .alerts import WebhookAlerter
from .privacy import Anonymizer
from .settings import Settings, get_settings
from .storage import IncidentStore

log = logging.getLogger(__name__)


class IncidentLogger:
    """Logs each tracked person once, and again only if their priority changes.

    In video a track must hold one level for ``min_track_frames`` frames in a row before it is
    logged. One-frame false alarms are the commonest kind (see Remote Sensing 17(17):3032,
    2025, where tracking removed most isolated false detections), and a level flickering
    between frames is not logged twice. Single images (no track ID) are logged at once.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: IncidentStore | None = None,
        anonymizer: Anonymizer | None = None,
        alerter: WebhookAlerter | None = None,
        source: str = "app",
    ):
        s = settings or get_settings()
        s.ensure_dirs()
        self.store = store or IncidentStore(s.db_path, s.snapshots_dir)
        self.snapshots_dir = self.store.snapshots_dir
        self.anonymizer = anonymizer or Anonymizer(s.privacy, s.models_dir)
        self.alerter = alerter or WebhookAlerter(s.alert_webhook_url, s.alert_min_level)
        self.source = source
        self.min_track_frames = s.min_track_frames
        self._logged: dict[int, str] = {}
        self._streak: dict[int, tuple[str, int]] = {}

    def reset(self) -> None:
        """Forget which tracks were logged (call when tracking restarts)."""
        self._logged.clear()
        self._streak.clear()

    def log_detection(
        self, frame: np.ndarray, detection: dict, grid_sector: str = "Unspecified"
    ) -> dict | None:
        """Store the detection. Returns the incident, or None if this track was already logged."""
        track_id = detection.get("tracker_id")
        level = detection.get("triage_level")
        if track_id is not None:
            last, count = self._streak.get(track_id, (None, 0))
            count = count + 1 if last == level else 1
            self._streak[track_id] = (level, count)
            if count < self.min_track_frames or self._logged.get(track_id) == level:
                return None
            self._logged[track_id] = level

        now = datetime.now(UTC)
        x1, y1, x2, y2 = (int(v) for v in detection["box"])
        height, width = frame.shape[:2]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        crop = frame[y1:y2, x1:x2]

        snapshot = None
        if crop.size:
            snapshot = f"{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.jpg"
            cv2.imwrite(str(self.snapshots_dir / snapshot), self.anonymizer.apply(crop))

        incident = {
            "timestamp": now.isoformat(timespec="seconds"),
            "sector": grid_sector,
            "source": self.source,
            "tracker_id": track_id,
            "triage_level": level,
            "posture": detection.get("posture", ""),
            "confidence": round(float(detection.get("confidence", 0.0)), 4),
            "box": [x1, y1, x2, y2],
            "snapshot": snapshot,
            "verification": detection.get("verification", ""),
            "keypoints": int(detection.get("keypoints", 0)),
            "frame_width": int(width),
            "frame_height": int(height),
        }
        incident["id"] = self.store.add(incident)
        self.alerter.notify(incident)
        return incident
