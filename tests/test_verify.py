"""Body check stage with a stand-in pose model (no weights needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from conftest import make_detection
from fastapi.testclient import TestClient

from resq_sense.api import create_app
from resq_sense.incident_logger import IncidentLogger
from resq_sense.pipeline import Pipeline
from resq_sense.storage import IncidentStore
from resq_sense.verify import PoseVerifier


def standing_pose(h: int, w: int):
    """A pose result: one standing person filling a crop of h x w."""
    k = np.zeros((17, 3), dtype=np.float32)
    for i, (fx, fy) in {0: (0.5, 0.1), 5: (0.4, 0.3), 6: (0.6, 0.3), 11: (0.42, 0.6),
                        12: (0.58, 0.6), 13: (0.42, 0.8), 14: (0.58, 0.8)}.items():  # fmt: skip
        k[i] = (fx * w, fy * h, 0.9)
    return SimpleNamespace(
        boxes=FakeBoxes(torch.tensor([[0.2 * w, 0.05 * h, 0.8 * w, 0.95 * h]])),
        keypoints=SimpleNamespace(data=torch.tensor(k[None])),
    )


class FakeBoxes:
    def __init__(self, xyxy):
        self.xyxy = xyxy

    def __len__(self):
        return len(self.xyxy)


class FakePose:
    """Finds a person in crops taller than wide; nothing in wide crops (a railing)."""

    def __init__(self):
        self.calls = 0

    def predict(self, crops, **_):
        self.calls += 1
        out = []
        for crop in crops:
            h, w = crop.shape[:2]
            if h > w:
                out.append(standing_pose(h, w))
            else:
                out.append(SimpleNamespace(boxes=None, keypoints=None))
        return out


def verifier(**kw) -> PoseVerifier:
    return PoseVerifier("fake-pose.pt", model=FakePose(), **kw)


def test_apply_rejects_boxes_without_a_body_and_reads_posture():
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    person = make_detection([100, 50, 160, 250], level="WARNING")
    railing = make_detection([200, 100, 560, 180], level="CRITICAL")
    kept, rejected = verifier().apply(frame, [person, railing])
    assert [d["box"] for d in kept] == [[100, 50, 160, 250]]
    assert kept[0]["posture"] == "Standing / Upright" and kept[0]["triage_level"] == "AMBULATORY"
    assert kept[0]["verification"] == "verified" and kept[0]["keypoints"] == 7
    assert rejected[0]["box"] == [200, 100, 560, 180] and rejected[0]["verification"] == "rejected"


def test_small_people_are_kept_unchecked_not_dropped():
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    v = verifier(min_height=48)
    kept, rejected = v.apply(frame, [make_detection([10, 10, 40, 30])])  # 20 px tall, wide
    assert rejected == [] and kept[0]["verification"] == "unchecked"
    assert kept[0]["triage_level"] == "WARNING"
    assert v.model.calls == 0  # nothing large enough: the pose model is not run


class StubEngine:
    def __init__(self, detections):
        self.detections = detections

    def warmup(self):
        pass

    def detect(self, frame, conf, iou, tiled=False):
        return [dict(d) for d in self.detections], 1.0

    def reset_tracking(self):
        pass


def test_pipeline_logs_people_only_and_reports_rejected(settings):
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    engine = StubEngine([make_detection([100, 50, 160, 250]), make_detection([200, 100, 560, 180])])
    p = Pipeline(settings, engine=engine, verifier=verifier(), source="test")
    result = p.process(frame, track=False, log=True)
    assert len(result.detections) == 1 and len(result.rejected) == 1
    assert [i["posture"] for i in result.new_incidents] == ["Standing / Upright"]
    assert p.logger.store.get(result.new_incidents[0]["id"])["verification"] == "verified"


def test_pipeline_without_body_check_never_marks_critical(settings):
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    p = Pipeline(settings, engine=StubEngine([make_detection([0, 0, 300, 100])]), verifier=False)
    result = p.process(frame, track=False, log=False)
    assert result.detections[0]["triage_level"] == "WARNING"
    assert result.detections[0]["verification"] == "off"


def test_track_is_logged_only_after_holding_a_level(settings, frame):
    settings.min_track_frames = 3
    logger = IncidentLogger(settings, source="test")
    det = make_detection([100, 100, 200, 160], level="CRITICAL", tracker_id=7)
    assert logger.log_detection(frame, dict(det)) is None
    assert logger.log_detection(frame, dict(det)) is None
    assert logger.log_detection(frame, dict(det)) is not None  # third frame in a row
    assert logger.log_detection(frame, dict(det)) is None  # logged once
    flicker = make_detection([100, 100, 200, 160], level="WARNING", tracker_id=7)
    assert logger.log_detection(frame, flicker) is None  # one frame at a new level is not enough
    assert logger.store.count() == 1


def test_clear_all_archives_deletes_snapshots_and_records(settings, frame):
    logger = IncidentLogger(settings, source="test")
    incident = logger.log_detection(frame, make_detection([10, 10, 60, 90], tracker_id=None))
    snap = logger.store.snapshot_path(incident["snapshot"])
    assert snap.exists()
    result = logger.store.clear_all("webcam tests")
    assert result["cleared"] == 1 and result["reason"] == "webcam tests"
    assert (settings.data_dir / "cleared" / result["archive"]).read_text().count("\n") == 2
    assert logger.store.count() == 0 and not snap.exists()
    assert logger.store.clearances()[0]["cleared"] == 1
    assert logger.store.clear_all()["archive"] is None  # nothing to archive


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE incidents (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, "
        "sector TEXT NOT NULL, source TEXT NOT NULL, tracker_id INTEGER, triage_level TEXT NOT NULL, "
        "posture TEXT NOT NULL, confidence REAL NOT NULL, x1 INTEGER, y1 INTEGER, x2 INTEGER, "
        "y2 INTEGER, snapshot TEXT)"
    )
    con.execute(
        "INSERT INTO incidents (timestamp, sector, source, triage_level, posture, confidence, "
        "x1, y1, x2, y2) VALUES "
        "('2026-12-11T08:00:00+00:00', 'A', 'api', 'CRITICAL', 'Lying', 0.5, 0, 0, 10, 10)"
    )
    con.commit()
    con.close()
    store = IncidentStore(db, tmp_path / "snaps")
    assert store.list()[0]["verification"] == ""


def test_api_clear_endpoint(settings):
    p = Pipeline(settings, engine=StubEngine([]), verifier=False, source="api")
    p.logger.store.add(
        {
            "timestamp": "2026-12-11T08:00:00+00:00",
            "triage_level": "CRITICAL",
            "posture": "x",
            "confidence": 0.5,
            "box": [0, 0, 5, 5],
        }  # fmt: skip
    )
    with TestClient(create_app(settings, pipeline=p)) as client:
        health = client.get("/health").json()
        assert health["verify_people"] is False and health["min_track_frames"] == 1
        r = client.post("/v1/incidents/clear", json={"reason": "test run"})
        assert r.status_code == 200 and r.json()["cleared"] == 1
        assert client.get("/v1/incidents").json() == []
        history = client.get("/v1/incidents/clearances").json()
        assert history[0]["reason"] == "test run"
        assert client.post("/v1/incidents/clear", json={"reason": "x" * 201}).status_code == 422
