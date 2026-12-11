"""Optional view filters applied to a BGR frame before detection.

The false-colour views map grayscale brightness to a colour palette. They are a visual aid
only; they do not show heat.
"""

from __future__ import annotations

import cv2
import numpy as np

FILTER_NORMAL = "Normal"
FILTER_CLAHE = "CLAHE Low-Light"
FILTER_INFERNO = "False-colour Inferno"
FILTER_IRONBOW = "False-colour Ironbow"
FILTER_EDGES = "Edge Contrast"

AVAILABLE_FILTERS = [FILTER_NORMAL, FILTER_CLAHE, FILTER_INFERNO, FILTER_IRONBOW, FILTER_EDGES]

# Names used before v0.2.0
_ALIASES = {"Thermal Inferno": FILTER_INFERNO, "Thermal Ironbow": FILTER_IRONBOW}


def normalize_filter(name: str | None) -> str:
    name = _ALIASES.get(name or FILTER_NORMAL, name or FILTER_NORMAL)
    if name not in AVAILABLE_FILTERS:
        raise ValueError(f"Unknown filter '{name}'. Choose one of: {', '.join(AVAILABLE_FILTERS)}")
    return name


def apply_filter(frame: np.ndarray | None, filter_name: str = FILTER_NORMAL) -> np.ndarray | None:
    if frame is None:
        return frame
    name = normalize_filter(filter_name)
    if name == FILTER_CLAHE:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)
    if name in (FILTER_INFERNO, FILTER_IRONBOW):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        palette = cv2.COLORMAP_INFERNO if name == FILTER_INFERNO else cv2.COLORMAP_HOT
        return cv2.applyColorMap(gray, palette)
    if name == FILTER_EDGES:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return frame.copy()
