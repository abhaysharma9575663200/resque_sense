"""Data shapes shared by the engine, storage and API."""

from __future__ import annotations

from enum import StrEnum
from typing import NotRequired, TypedDict

from pydantic import BaseModel, Field


class TriageLevel(StrEnum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    AMBULATORY = "AMBULATORY"


# 1 = most urgent. Apps sort and count detections by this rank.
PRIORITY_RANK: dict[str, int] = {
    TriageLevel.CRITICAL.value: 1,
    TriageLevel.WARNING.value: 2,
    TriageLevel.AMBULATORY.value: 3,
}


class Detection(TypedDict):
    """One detected person, as produced by the engine (plain dict for speed)."""

    box: list[int]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int
    class_name: str
    posture: str
    triage_level: str
    priority_rank: int
    aspect_ratio: float
    tracker_id: NotRequired[int | None]
    verification: NotRequired[str]  # verified | partial | unchecked | off | rejected
    keypoints: NotRequired[int]  # body keypoints the pose model saw


class DetectionOut(BaseModel):
    box: list[int] = Field(min_length=4, max_length=4)
    confidence: float
    class_name: str
    posture: str
    triage_level: TriageLevel
    priority_rank: int
    aspect_ratio: float
    tracker_id: int | None = None
    verification: str = "off"
    keypoints: int = 0


class RejectedOut(BaseModel):
    """A detector box in which the body check found no human body."""

    box: list[int] = Field(min_length=4, max_length=4)
    confidence: float
    reason: str = "No human body found"


class DetectResponse(BaseModel):
    count: int
    counts: dict[str, int]
    detections: list[DetectionOut]
    latency_ms: float
    image_width: int
    image_height: int
    model: str
    tiled: bool
    filter: str
    incidents_logged: int
    rejected: list[RejectedOut] = Field(default_factory=list)


class IncidentOut(BaseModel):
    id: int
    timestamp: str
    sector: str
    source: str
    tracker_id: int | None
    triage_level: TriageLevel
    posture: str
    confidence: float
    box: list[int]
    snapshot_url: str | None
    verification: str = ""
    keypoints: int = 0
    frame_width: int = Field(0, description="Width of the analysed frame in pixels; 0 if unknown")
    frame_height: int = Field(0, description="Height of the analysed frame in pixels; 0 if unknown")


class IncidentSummary(BaseModel):
    total: int
    by_level: dict[str, int]
    sectors: int
    by_sector: dict[str, int] = Field(default_factory=dict, description="Top 100 sectors by incident count")
    tracked_people: int


class HealthOut(BaseModel):
    status: str
    version: str
    model: str
    device: str | None
    tracker: str
    tiled: bool
    privacy: str
    auth_required: bool = False
    alerts_enabled: bool = False
    retention_days: int = 0
    max_upload_mb: int = 15
    verify_people: bool = False
    pose_model: str | None = None
    min_track_frames: int = 1


class ClearRequest(BaseModel):
    reason: str = Field("", max_length=200)


class ClearanceOut(BaseModel):
    timestamp: str
    cleared: int
    reason: str = ""
    archive: str | None = None


def level_counts(detections: list[Detection]) -> dict[str, int]:
    counts = {level.value: 0 for level in TriageLevel}
    for det in detections:
        counts[det["triage_level"]] += 1
    return counts
