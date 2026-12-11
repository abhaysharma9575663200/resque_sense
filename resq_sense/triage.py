"""Posture estimate from bounding-box shape.

This is a heuristic, not medical triage: box shape cannot tell a lying person from one seen
at an angle or from above, and occlusion changes the box.
"""

from __future__ import annotations

from collections.abc import Sequence

LYING_RATIO = 1.20  # width / height at or above this -> lying / horizontal
CROUCH_RATIO = 0.75  # at or above this -> crouched / partial


def assess_posture(box: Sequence[float]) -> tuple[str, str]:
    """Return (posture, triage level) for an x1, y1, x2, y2 box."""
    x1, y1, x2, y2 = map(float, box)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    ratio = width / height
    if ratio >= LYING_RATIO:
        return "Lying / Horizontal", "CRITICAL"
    if ratio >= CROUCH_RATIO:
        return "Crouched / Partial", "WARNING"
    return "Standing / Vertical", "AMBULATORY"
