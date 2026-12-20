"""One frame-processing path shared by the live HUD and the API (and so the web console).

filter -> detect (plain or tiled) -> body check (pose) -> track -> log incidents -> alert

The body check drops detector boxes with no human body (railings, cables, a lone hand) and
reads posture from keypoints. Rejected boxes are returned so operators can see what was cut.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .engine import ResQSenseEngine
from .incident_logger import IncidentLogger
from .schemas import Detection, level_counts
from .settings import Settings, get_settings
from .tracker import SurvivorTracker
from .verify import PoseVerifier, mark_unverified
from .vision_filters import FILTER_NORMAL, apply_filter, normalize_filter


@dataclass
class FrameResult:
    detections: list[Detection]
    latency_ms: float
    frame: np.ndarray  # the filtered frame the model saw
    filter_name: str
    tiled: bool
    new_incidents: list[dict] = field(default_factory=list)
    rejected: list[Detection] = field(default_factory=list)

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
        verifier: PoseVerifier | None | bool = None,
    ):
        self.settings = settings or get_settings()
        self.engine = engine or ResQSenseEngine.from_settings(self.settings)
        # None: follow settings.verify_people; False: off; or pass a ready PoseVerifier
        if verifier is None:
            verifier = PoseVerifier.from_settings(self.settings) if self.settings.verify_people else False
        self.verifier: PoseVerifier | None = verifier or None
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
        start = time.perf_counter()
        if track and s.tracker != "iou" and not tiled:
            detections, _ = self.engine.track(enhanced, conf, iou, tracker=s.tracker)
            detections, rejected = self.verify(enhanced, detections)
        else:
            detections, _ = self.engine.detect(enhanced, conf, iou, tiled=tiled)
            detections, rejected = self.verify(enhanced, detections)
            if track:
                detections = self.iou_tracker.update(detections)
        latency = (time.perf_counter() - start) * 1000

        new_incidents = []
        if log and self.logger is not None:
            for det in detections:
                incident = self.logger.log_detection(frame, det, grid_sector=sector)
                if incident:
                    new_incidents.append(incident)

        return FrameResult(detections, latency, enhanced, filter_name, tiled, new_incidents, rejected)

    def verify(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> tuple[list[Detection], list[Detection]]:
        """Body check: (people, rejected). With the check off, posture is unknown for all."""
        if self.verifier is None:
            return mark_unverified(detections), []
        return self.verifier.apply(frame, detections)

    def render(self, result: FrameResult, *, sector: str = "", fps: float | None = None) -> np.ndarray:
        return self.engine.draw_hud(
            result.frame,
            result.detections,
            latency_ms=result.latency_ms,
            filter_name=result.filter_name,
            sector_name=sector,
            fps=fps,
        )
