"""The accuracy metric must be right before any model change is judged by it."""

import cv2
import numpy as np
import pytest

from resq_sense.evaluate import (
    Sample,
    average_precision,
    box_iou,
    evaluate,
    load_visdrone,
    load_yolo,
    match_image,
    subsample,
)

PEOPLE = np.array([[10, 10, 50, 90], [100, 100, 110, 120]], dtype=np.float32)  # big, small (10x20)


def sample(ignore=None):
    return Sample(image=None, boxes=PEOPLE.copy(), ignore=np.zeros((0, 4)) if ignore is None else ignore)


def test_box_iou_identity_and_disjoint():
    iou = box_iou(PEOPLE, PEOPLE)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == 0.0


def test_perfect_detections_score_one():
    labels, n = match_image(PEOPLE, np.array([0.9, 0.8]), sample())
    assert labels.tolist() == [1, 1] and n == 2
    ap, recall, _ = average_precision(np.array([0.9, 0.8]), labels, n)
    assert ap == pytest.approx(1.0)
    assert recall[-1] == pytest.approx(1.0)


def test_false_alarm_ranked_first_halves_precision_at_first_hit():
    boxes = np.vstack([[300, 300, 340, 380], PEOPLE])
    scores = np.array([0.95, 0.9, 0.8])
    labels, n = match_image(boxes, scores, sample())
    assert labels.tolist() == [0, 1, 1]
    ap, _, _ = average_precision(scores, labels, n)
    # precision 1/2 at recall 0.5, 2/3 at recall 1.0; interpolated: 0.5*(2/3) + 0.5*(2/3)
    assert ap == pytest.approx(2 / 3)


def test_duplicate_detection_is_a_false_positive():
    boxes = np.vstack([PEOPLE[0], PEOPLE[0] + 1])
    labels, _ = match_image(boxes, np.array([0.9, 0.8]), sample())
    assert labels.tolist() == [1, 0]


def test_detection_in_ignored_region_is_ignored():
    ignore = np.array([[280, 280, 400, 400]], dtype=np.float32)
    labels, _ = match_image(
        np.array([[300, 300, 340, 380]], dtype=np.float32), np.array([0.9]), sample(ignore)
    )
    assert labels.tolist() == [-1]


def test_small_only_counts_small_people_and_ignores_large_matches():
    labels, n = match_image(PEOPLE, np.array([0.9, 0.8]), sample(), small_only=True)
    assert n == 1  # only the 10x20 person is small
    assert labels.tolist() == [-1, 1]


def test_missed_people_lower_recall_not_precision(tmp_path):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    path = tmp_path / "a.jpg"
    cv2.imwrite(str(path), image)
    s = Sample(path, PEOPLE.copy())
    m = evaluate([s], lambda img: (PEOPLE[:1], np.array([0.9])), operating_conf=0.25)
    assert m["recall"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(1.0)
    assert m["ap50"] == pytest.approx(0.5)
    assert m["recall_small"] == pytest.approx(0.0)


def test_loaders_read_yolo_and_visdrone(tmp_path):
    for sub in ("images", "labels", "annotations"):
        (tmp_path / sub).mkdir()
    cv2.imwrite(str(tmp_path / "images" / "x.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
    (tmp_path / "labels" / "x.txt").write_text("0 0.5 0.5 0.1 0.2\n2 0.1 0.1 0.1 0.1\n")
    (tmp_path / "annotations" / "x.txt").write_text(
        "10,20,30,40,1,1,0,0\n0,0,5,5,0,0,0,0\n50,50,10,10,1,4,0,0\n"
    )
    y = load_yolo(tmp_path)[0]
    assert y.boxes.shape == (1, 4)
    assert y.boxes[0].tolist() == pytest.approx([90, 40, 110, 60])
    v = load_visdrone(tmp_path)[0]
    assert v.boxes.tolist() == [[10, 20, 40, 60]]
    assert v.ignore.tolist() == [[0, 0, 5, 5]]


def test_subsample_is_reproducible():
    samples = [Sample(image=type("P", (), {"name": f"{i:03d}"})(), boxes=np.zeros((0, 4))) for i in range(50)]
    a = [s.image.name for s in subsample(samples, 10, seed=1)]
    b = [s.image.name for s in subsample(samples, 10, seed=1)]
    assert a == b and len(a) == 10


def test_clip_boxes_keeps_mostly_visible_people_only():
    from resq_sense.tiling import clip_boxes_to_window

    boxes = np.array([[10, 10, 30, 50], [90, 10, 130, 50], [95, 60, 140, 80]], dtype=np.float32)
    out = clip_boxes_to_window(boxes, (0, 0, 100, 100))
    # first fully inside; second 25% inside -> dropped; third 11% inside -> dropped
    assert out.tolist() == [[10, 10, 30, 50]]
    shifted = clip_boxes_to_window(boxes, (80, 0, 180, 100))
    assert shifted.tolist() == [[10, 10, 50, 50], [15, 60, 60, 80]]
