"""Sliced (tiled) inference for small people in large or aerial images.

The frame is cut into overlapping tiles. Each tile is upscaled to the model input size, so a
person 15 px tall becomes large enough to detect. A full-frame pass catches people bigger
than a tile, and non-maximum suppression merges duplicates across tiles.
"""

from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import nms


def _starts(length: int, tile: int, step: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tile_windows(height: int, width: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) windows that cover the image with the given overlap."""
    if tile <= 0:
        raise ValueError("tile must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    step = max(1, int(tile * (1.0 - overlap)))
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in _starts(height, tile, step)
        for x in _starts(width, tile, step)
    ]


def predict_tiled(
    model,
    frame: np.ndarray,
    *,
    conf: float,
    iou: float,
    imgsz: int,
    tile: int,
    overlap: float,
    device: str | None = None,
    classes: tuple[int, ...] = (0,),
    augment: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a full-frame pass plus one pass per tile; return merged (boxes, scores, class ids)."""
    height, width = frame.shape[:2]
    windows = tile_windows(height, width, tile, overlap)
    if len(windows) > 1 or windows[0] != (0, 0, width, height):
        sources = [frame] + [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in windows]
        offsets = [(0, 0)] + [(x1, y1) for x1, y1, _, _ in windows]
    else:
        sources, offsets = [frame], [(0, 0)]

    kwargs = {"conf": conf, "iou": iou, "imgsz": imgsz, "classes": list(classes), "verbose": False}
    if augment:
        kwargs["augment"] = True
    if device is not None:
        kwargs["device"] = device
    results = model.predict(source=sources, **kwargs)

    all_boxes, all_scores, all_classes = [], [], []
    for result, (dx, dy) in zip(results, offsets, strict=True):
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.detach().cpu().float().clone()
        boxes[:, [0, 2]] += dx
        boxes[:, [1, 3]] += dy
        all_boxes.append(boxes)
        all_scores.append(result.boxes.conf.detach().cpu().float())
        all_classes.append(result.boxes.cls.detach().cpu().float())

    if not all_boxes:
        empty = np.zeros((0,), dtype=np.float32)
        return np.zeros((0, 4), dtype=np.float32), empty, empty

    boxes = torch.cat(all_boxes)
    scores = torch.cat(all_scores)
    class_ids = torch.cat(all_classes)
    keep = nms(boxes, scores, iou)
    return boxes[keep].numpy(), scores[keep].numpy(), class_ids[keep].numpy()


def clip_boxes_to_window(
    boxes: np.ndarray, window: tuple[int, int, int, int], min_visible: float = 0.5
) -> np.ndarray:
    """Boxes (N, 4 xyxy, image pixels) that fall in a tile, in tile coordinates.

    A box is kept when at least ``min_visible`` of its area lies inside the window, so tiles
    used for training do not label slivers of people cut by the tile edge.
    """
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    x1, y1, x2, y2 = window
    clipped = boxes.astype(np.float32).copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(x1, x2)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(y1, y2)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    keep = (area > 0) & (inside >= min_visible * np.maximum(area, 1e-9))
    out = clipped[keep]
    out[:, [0, 2]] -= x1
    out[:, [1, 3]] -= y1
    return out
