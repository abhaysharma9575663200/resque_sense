"""One frame-processing path shared by the live HUD and the API (and so the web console).

filter -> detect (plain or tiled) -> track -> triage -> log incidents -> alert
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import ResQSenseEngine
from .incident_logger import IncidentLogger
from .schemas import Detection, level_counts
from .settings import Settings, get_settings
from .tracker import SurvivorTracker
from .vision_filters import FILTER_NORMAL, apply_filter, normalize_filter


@dataclass
class FrameResult:
    detections: list[Detection]
    latency_ms: float
    frame: np.ndarray  # the filtered frame the model saw
    filter_name: str
    tiled: bool
    new_incidents: list[dict] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return level_counts(self.detections)


class Pipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        engine: ResQSenseEngine | None = None,
        logger: IncidentLogger | None = None,
        log_incidents: bool = True,
        source: str = "pipeline",
    ):
        self.settings = settings or get_settings()
        self.engine = engine or ResQSenseEngine.from_settings(self.settings)
        if logger is None and log_incidents:
            logger = IncidentLogger(self.settings, source=source)
        self.logger = logger
        self.iou_tracker = SurvivorTracker()

    def reset(self) -> None:
        """Start fresh track IDs (e.g. new video source)."""
        self.iou_tracker = SurvivorTracker()
        self.engine.reset_tracking()
        if self.logger is not None:
            self.logger.reset()

    def process(
        self,
        frame: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
        filter_name: str = FILTER_NORMAL,
        sector: str = "Unspecified",
        tiled: bool | None = None,
        track: bool = True,
        log: bool = True,
    ) -> FrameResult:
        s = self.settings
        conf = s.conf_threshold if conf is None else conf
        iou = s.iou_threshold if iou is None else iou
        tiled = s.tiled if tiled is None else tiled
        filter_name = normalize_filter(filter_name)

        enhanced = apply_filter(frame, filter_name)
        if track and s.tracker != "iou" and not tiled:
            detections, latency = self.engine.track(enhanced, conf, iou, tracker=s.tracker)
        else:
            detections, latency = self.engine.detect(enhanced, conf, iou, tiled=tiled)
            if track:
                detections = self.iou_tracker.update(detections)

        new_incidents = []
        if log and self.logger is not None:
            for det in detections:
                incident = self.logger.log_detection(frame, det, grid_sector=sector)
                if incident:
                    new_incidents.append(incident)

        return FrameResult(detections, latency, enhanced, filter_name, tiled, new_incidents)

    def render(self, result: FrameResult, *, sector: str = "", fps: float | None = None) -> np.ndarray:
        return self.engine.draw_hud(
            result.frame,
            result.detections,
            latency_ms=result.latency_ms,
            filter_name=result.filter_name,
            sector_name=sector,
            fps=fps,
        )
