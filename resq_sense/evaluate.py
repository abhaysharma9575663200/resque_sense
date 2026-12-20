"""Measure person-detection accuracy against labelled images.

Dataset layouts:

- ``yolo``: ``<root>/images/*`` and ``<root>/labels/*.txt``, one ``class cx cy w h`` line per
  box (normalised). Classes listed in ``person_classes`` are people (default ``0``); other
  classes are left out of the evaluation.
- ``visdrone``: VisDrone-DET, ``<root>/images/*`` and ``<root>/annotations/*.txt`` with
  ``x,y,w,h,score,category,truncation,occlusion``. Categories 1 (pedestrian) and 2 (people) are
  people; category 0 marks ignored regions, where detections count neither way.

Metrics, for the person class at IoU 0.5 (PASCAL VOC matching):

- ``ap50``: area under the precision-recall curve, all-point interpolation.
- ``recall``, ``precision``, ``f1`` at the operating confidence threshold.
- ``ap50_small`` and ``recall_small`` for people smaller than 32 x 32 px (the COCO "small" bin),
  scored COCO-style: detections that match a larger person, or are larger themselves and match
  nothing, are ignored rather than counted as false alarms.
- ``best_f1`` and the confidence threshold that reaches it.
- ``ms_per_image``: mean wall-clock time of the detection call.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SMALL_AREA = 32 * 32
VISDRONE_PEOPLE = {1, 2}
VISDRONE_IGNORED = 0


@dataclass
class Sample:
    image: Path
    boxes: np.ndarray  # (N, 4) xyxy, people
    ignore: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))  # (M, 4)


# ---------------------------------------------------------------- loading


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _image_size(path: Path) -> tuple[int, int]:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read image {path}")
    return image.shape[1], image.shape[0]


def load_yolo(root: Path, person_classes: Iterable[int] = (0,)) -> list[Sample]:
    root = Path(root)
    people = set(person_classes)
    samples = []
    for image in _images(root / "images"):
        label = root / "labels" / f"{image.stem}.txt"
        rows = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(float(parts[0])) in people:
                    rows.append([float(v) for v in parts[1:5]])
        boxes = np.zeros((0, 4), dtype=np.float32)
        if rows:
            width, height = _image_size(image)
            cxcywh = np.asarray(rows, dtype=np.float32)
            boxes = np.stack(
                [
                    (cxcywh[:, 0] - cxcywh[:, 2] / 2) * width,
                    (cxcywh[:, 1] - cxcywh[:, 3] / 2) * height,
                    (cxcywh[:, 0] + cxcywh[:, 2] / 2) * width,
                    (cxcywh[:, 1] + cxcywh[:, 3] / 2) * height,
                ],
                axis=1,
            )
        samples.append(Sample(image, boxes))
    return samples


def load_visdrone(root: Path) -> list[Sample]:
    root = Path(root)
    samples = []
    for image in _images(root / "images"):
        people, ignore = [], []
        annotation = root / "annotations" / f"{image.stem}.txt"
        if annotation.exists():
            for line in annotation.read_text(encoding="utf-8").splitlines():
                parts = [p for p in line.strip().split(",") if p != ""]
                if len(parts) < 6:
                    continue
                x, y, w, h = (float(v) for v in parts[:4])
                category = int(parts[5])
                box = [x, y, x + w, y + h]
                if category in VISDRONE_PEOPLE:
                    people.append(box)
                elif category == VISDRONE_IGNORED:
                    ignore.append(box)
        samples.append(
            Sample(
                image,
                np.asarray(people, dtype=np.float32).reshape(-1, 4),
                np.asarray(ignore, dtype=np.float32).reshape(-1, 4),
            )
        )
    return samples


def load_dataset(root: Path, fmt: str, person_classes: Iterable[int] = (0,)) -> list[Sample]:
    if fmt == "yolo":
        return load_yolo(root, person_classes)
    if fmt == "visdrone":
        return load_visdrone(root)
    raise ValueError(f"unknown dataset format {fmt!r} (use yolo or visdrone)")


def subsample(samples: list[Sample], limit: int | None, seed: int = 0) -> list[Sample]:
    """A fixed random subset, so repeated runs and different methods see the same images."""
    if not limit or limit >= len(samples):
        return samples
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    return sorted(rng.sample(samples, limit), key=lambda s: s.image.name)


# ---------------------------------------------------------------- matching


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def _in_ignore(boxes: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """True for boxes whose centre lies inside an ignored region."""
    if len(boxes) == 0 or len(ignore) == 0:
        return np.zeros(len(boxes), dtype=bool)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return np.any(
        (cx[:, None] >= ignore[None, :, 0])
        & (cx[:, None] <= ignore[None, :, 2])
        & (cy[:, None] >= ignore[None, :, 1])
        & (cy[:, None] <= ignore[None, :, 3]),
        axis=1,
    )


def match_image(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    sample: Sample,
    iou_threshold: float = 0.5,
    small_only: bool = False,
) -> tuple[np.ndarray, int]:
    """Label each detection 1 (true positive), 0 (false positive) or -1 (ignored).

    Returns (labels in the order of det_scores, number of counted ground-truth people).
    Detections are matched greedily from the highest score; each person matches once.
    """
    gt = sample.boxes
    counted = _area(gt) < SMALL_AREA if small_only else np.ones(len(gt), dtype=bool)
    labels = np.zeros(len(det_scores), dtype=np.int8)
    if len(det_scores) == 0:
        return labels, int(counted.sum())
    order = np.argsort(-det_scores, kind="stable")
    iou = box_iou(det_boxes, gt)
    taken = np.zeros(len(gt), dtype=bool)
    ignored_region = _in_ignore(det_boxes, sample.ignore)
    det_small = _area(det_boxes) < SMALL_AREA
    for d in order:
        best, best_iou = -1, iou_threshold
        for g in range(len(gt)):
            if not taken[g] and iou[d, g] >= best_iou:
                best, best_iou = g, iou[d, g]
        if best >= 0:
            taken[best] = True
            labels[d] = 1 if counted[best] else -1
        elif ignored_region[d] or (small_only and not det_small[d]):
            labels[d] = -1
        else:
            labels[d] = 0
    return labels, int(counted.sum())


def average_precision(
    scores: np.ndarray, labels: np.ndarray, n_positive: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """All-point interpolated AP. Ignored detections (label -1) must be removed beforehand."""
    if n_positive == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    tp = (labels[order] == 1).astype(np.float64)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1 - tp)
    recall = cum_tp / n_positive
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    r = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    steps = np.where(r[1:] != r[:-1])[0]
    ap = float(np.sum((r[steps + 1] - r[steps]) * p[steps + 1]))
    return ap, recall, precision


# ---------------------------------------------------------------- evaluation

Detector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # image -> (boxes xyxy, scores)


def evaluate(
    samples: list[Sample],
    detector: Detector,
    *,
    operating_conf: float = 0.25,
    iou_threshold: float = 0.5,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Run the detector on every sample and score it. The detector should use a low
    confidence threshold (e.g. 0.01) so the precision-recall curve is complete."""
    import cv2

    all_scores, all_labels, small_scores, small_labels = [], [], [], []
    n_people = n_small = 0
    seconds = []
    for i, sample in enumerate(samples):
        image = cv2.imread(str(sample.image))
        if image is None:
            raise ValueError(f"cannot read image {sample.image}")
        start = time.perf_counter()
        boxes, scores = detector(image)
        seconds.append(time.perf_counter() - start)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        labels, counted = match_image(boxes, scores, sample, iou_threshold)
        all_scores.append(scores[labels >= 0])
        all_labels.append(labels[labels >= 0])
        n_people += counted
        labels_s, counted_s = match_image(boxes, scores, sample, iou_threshold, small_only=True)
        small_scores.append(scores[labels_s >= 0])
        small_labels.append(labels_s[labels_s >= 0])
        n_small += counted_s
        if progress:
            progress(i + 1, len(samples))

    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    labels = np.concatenate(all_labels) if all_labels else np.zeros(0)
    ap, recall_curve, precision_curve = average_precision(scores, labels, n_people)
    s_scores = np.concatenate(small_scores) if small_scores else np.zeros(0)
    s_labels = np.concatenate(small_labels) if small_labels else np.zeros(0)
    ap_small, _, _ = average_precision(s_scores, s_labels, n_small)

    def at(conf: float, sc: np.ndarray, lb: np.ndarray, n: int) -> tuple[float, float, float]:
        keep = sc >= conf
        tp = int((lb[keep] == 1).sum())
        fp = int((lb[keep] == 0).sum())
        r = tp / n if n else float("nan")
        p = tp / (tp + fp) if tp + fp else float("nan")
        f = 2 * p * r / (p + r) if tp else 0.0
        return r, p, f

    recall, precision, f1 = at(operating_conf, scores, labels, n_people)
    recall_small, _, _ = at(operating_conf, s_scores, s_labels, n_small)

    best_f1, best_conf = 0.0, operating_conf
    for conf in np.round(np.arange(0.05, 0.96, 0.05), 2):
        _, _, f = at(float(conf), scores, labels, n_people)
        if f > best_f1:
            best_f1, best_conf = f, float(conf)

    n_curve = len(recall_curve)
    idx = np.linspace(0, n_curve - 1, num=min(60, n_curve)).astype(int) if n_curve else []
    return {
        "images": len(samples),
        "people": n_people,
        "small_people": n_small,
        "ap50": round(ap, 4),
        "ap50_small": round(ap_small, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "recall_small": round(recall_small, 4),
        "operating_conf": operating_conf,
        "best_f1": round(best_f1, 4),
        "best_f1_conf": best_conf,
        "detections_counted": int(len(scores)),
        "ms_per_image": round(1000 * float(np.mean(seconds)), 1) if seconds else None,
        "pr_curve": {
            "recall": [round(float(recall_curve[i]), 4) for i in idx],
            "precision": [round(float(precision_curve[i]), 4) for i in idx],
        },
    }


def engine_detector(
    engine, *, tiled: bool, conf: float = 0.01, iou: float = 0.45, verifier=None, stats: dict | None = None
) -> Detector:
    """Adapt a ResQSenseEngine to the evaluate() detector interface.

    With a PoseVerifier, detections the body check rejects are removed before scoring;
    ``stats`` (if given) counts checked and rejected boxes.
    """

    def run(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        detections, _ = engine.detect(image, conf_threshold=conf, iou_threshold=iou, tiled=tiled)
        if verifier is not None:
            detections, rejected = verifier.apply(image, detections)
            if stats is not None:
                stats["rejected"] = stats.get("rejected", 0) + len(rejected)
                stats["kept"] = stats.get("kept", 0) + len(detections)
        boxes = np.asarray([d["box"] for d in detections], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray([d["confidence"] for d in detections], dtype=np.float32)
        return boxes, scores

    return run


def append_result(path: Path, record: dict) -> None:
    """Append one experiment as a JSON line (the report reads this file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
