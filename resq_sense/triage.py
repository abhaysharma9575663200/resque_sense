"""Body check and posture from pose keypoints.

Until v0.3 posture came from the box shape alone (wide box = lying = CRITICAL). The incident
log of 11 Dec 2026 showed what that does: a bridge railing over water was logged CRITICAL,
its vertical cables WARNING, a lone raised hand AMBULATORY and a face close-up CRITICAL.

Now a detection is checked for a human body first (``resq_sense.verify`` runs a pose model on
a crop) and posture is read from the body's keypoints, following the human pose filter of
Al-Kaff et al. (Sensors 19(3):652, 2019), which requires a head and an anatomically possible
skeleton. Posture assumes a level or oblique camera, where image vertical is roughly world
vertical. It is a visual cue for a rescuer, not medical triage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# COCO keypoint order used by YOLO pose models
HEAD = (0, 1, 2, 3, 4)  # nose, eyes, ears
SHOULDERS = (5, 6)
HIPS = (11, 12)
KNEES = (13, 14)
ANKLES = (15, 16)

LYING_ANGLE = 60.0  # torso at least this many degrees from vertical -> lying
BENT_ANGLE = 35.0  # between BENT and LYING -> reclining / bent
SITTING_THIGH_ANGLE = 50.0  # upright torso but thigh this far from vertical -> sitting / crouched
MIN_VISIBLE_FOR_BODY = 5  # keypoints a verified body needs
MIN_VISIBLE_FOR_PARTIAL = 3  # fewer than this and no body is found

VERIFIED, PARTIAL, REJECTED, UNCHECKED, OFF = "verified", "partial", "rejected", "unchecked", "off"


@dataclass(frozen=True)
class BodyCheck:
    """What the pose model found inside one detection."""

    status: str  # verified | partial | rejected | unchecked | off
    visible: int = 0  # keypoints at or above the confidence threshold
    parts: frozenset[str] = field(default_factory=frozenset)
    torso_angle: float | None = None  # degrees from image vertical, shoulders -> hips
    thigh_angle: float | None = None  # degrees from image vertical, hips -> knees


def _mean_point(kpts: np.ndarray, idx: tuple[int, ...], visible: np.ndarray) -> np.ndarray | None:
    chosen = [i for i in idx if visible[i]]
    if not chosen:
        return None
    return kpts[chosen, :2].mean(axis=0)


def _angle_from_vertical(a: np.ndarray, b: np.ndarray) -> float | None:
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def body_check(kpts: np.ndarray | None, keypoint_conf: float = 0.5) -> BodyCheck:
    """Judge one pose instance: ``kpts`` is (17, 3) x, y, confidence, or None if no body."""
    if kpts is None or len(kpts) < 17:
        return BodyCheck(REJECTED)
    visible = kpts[:, 2] >= keypoint_conf
    n = int(visible.sum())
    groups = {"head": HEAD, "shoulders": SHOULDERS, "hips": HIPS, "knees": KNEES, "ankles": ANKLES}
    parts = frozenset(name for name, idx in groups.items() if visible[list(idx)].any())

    if n < MIN_VISIBLE_FOR_PARTIAL:
        return BodyCheck(REJECTED, n, parts)
    is_body = n >= MIN_VISIBLE_FOR_BODY and "shoulders" in parts and ({"head", "hips"} & parts)
    if not is_body:
        return BodyCheck(PARTIAL, n, parts)

    shoulders = _mean_point(kpts, SHOULDERS, visible)
    hips = _mean_point(kpts, HIPS, visible)
    knees = _mean_point(kpts, KNEES, visible)
    torso = _angle_from_vertical(shoulders, hips) if hips is not None else None
    thigh = _angle_from_vertical(hips, knees) if hips is not None and knees is not None else None
    return BodyCheck(VERIFIED, n, parts, torso, thigh)


def posture_from(check: BodyCheck) -> tuple[str, str]:
    """Return (posture, priority level) for a detection that was not rejected."""
    if check.status == OFF:
        return "Unknown (body check off)", "WARNING"
    if check.status == UNCHECKED:
        return "Unknown (too small to check)", "WARNING"
    if check.status != VERIFIED:
        return "Partial body (posture unknown)", "WARNING"
    if check.torso_angle is None:
        return "Upper body only", "WARNING"
    if check.torso_angle >= LYING_ANGLE:
        return "Lying / Horizontal", "CRITICAL"
    if check.torso_angle >= BENT_ANGLE:
        return "Reclining / Bent", "WARNING"
    if check.thigh_angle is None:
        return "Upright (legs not visible)", "WARNING"
    if check.thigh_angle >= SITTING_THIGH_ANGLE:
        return "Sitting / Crouched", "WARNING"
    return "Standing / Upright", "AMBULATORY"
