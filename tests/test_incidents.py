"""Storage, privacy, alerts and the incident logger. No model weights needed."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest
from conftest import make_detection

from resq_sense.alerts import WebhookAlerter
from resq_sense.incident_logger import IncidentLogger
from resq_sense.privacy import Anonymizer, pixelate
from resq_sense.storage import IncidentStore

# ---------------------------------------------------------------- storage


@pytest.fixture
def store(tmp_path):
    s = IncidentStore(tmp_path / "db.sqlite", tmp_path / "snaps")
    yield s
    s.close()


def _incident(level="CRITICAL", sector="A", ts=None, snapshot=None):
    return {
        "timestamp": ts or datetime.now(UTC).isoformat(timespec="seconds"),
        "sector": sector,
        "source": "test",
        "tracker_id": 1,
        "triage_level": level,
        "posture": "Lying / Horizontal",
        "confidence": 0.9,
        "box": [1, 2, 3, 4],
        "snapshot": snapshot,
    }


def test_store_add_get_list_filter(store):
    a = store.add(_incident("CRITICAL", "A"))
    store.add(_incident("WARNING", "B"))
    store.add(_incident("CRITICAL", "B"))

    assert store.get(a)["box"] == [1, 2, 3, 4]
    assert store.get(999) is None
    assert [r["id"] for r in store.list()] == [3, 2, 1]  # newest first
    assert len(store.list(level="CRITICAL")) == 2
    assert len(store.list(sector="B")) == 2
    assert len(store.list(limit=1, offset=1)) == 1
    assert store.count(level="WARNING") == 1


def test_store_summary_and_csv(store):
    store.add(_incident("CRITICAL"))
    store.add(_incident("AMBULATORY"))
    summary = store.summary()
    assert summary["total"] == 2
    assert summary["by_level"] == {"CRITICAL": 1, "WARNING": 0, "AMBULATORY": 1}
    assert summary["sectors"] == 1
    assert summary["by_sector"] == {"A": 2}

    lines = store.to_csv().strip().splitlines()
    assert lines[0].startswith("id,timestamp,sector")
    assert len(lines) == 3


def test_purge_removes_old_rows_and_files(store):
    old_ts = (datetime.now(UTC) - timedelta(days=40)).isoformat(timespec="seconds")
    (store.snapshots_dir / "old.jpg").write_bytes(b"x")
    store.add(_incident(ts=old_ts, snapshot="old.jpg"))
    store.add(_incident())

    assert store.purge_older_than(30) == 1
    assert store.count() == 1
    assert not (store.snapshots_dir / "old.jpg").exists()


def test_snapshot_path_cannot_escape_folder(store):
    assert store.snapshot_path("../../etc/passwd") is None
    assert store.snapshot_path("ok.jpg") == (store.snapshots_dir / "ok.jpg").resolve()


# ---------------------------------------------------------------- privacy


def test_pixelate_hides_detail(frame):
    out = pixelate(frame)
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_privacy_off_returns_same_image(frame):
    assert Anonymizer("off").apply(frame) is frame


def test_blur_faces_fails_closed_without_face_model(frame, tmp_path, monkeypatch):
    anonymizer = Anonymizer("blur_faces", tmp_path)

    def broken(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("resq_sense.privacy.urllib.request.urlretrieve", broken)
    out = anonymizer.apply(frame)
    assert np.array_equal(out, pixelate(frame))


def test_unknown_privacy_mode_rejected():
    with pytest.raises(ValueError):
        Anonymizer("blur_everything")


# ---------------------------------------------------------------- alerts


class _Capture(BaseHTTPRequestHandler):
    received: list = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Capture.received.append(json.loads(body))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def webhook():
    _Capture.received = []
    server = HTTPServer(("127.0.0.1", 0), _Capture)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/hook"
    server.shutdown()


def test_webhook_receives_critical_incident(webhook):
    alerter = WebhookAlerter(webhook, "CRITICAL")
    assert alerter.send({"event": "resq.incident", "incident": {"id": 1}})
    assert _Capture.received[0]["incident"]["id"] == 1


def test_alert_level_threshold():
    alerter = WebhookAlerter("http://example.invalid", "WARNING")
    assert alerter.should_alert({"triage_level": "CRITICAL"})
    assert alerter.should_alert({"triage_level": "WARNING"})
    assert not alerter.should_alert({"triage_level": "AMBULATORY"})
    assert not WebhookAlerter(None).should_alert({"triage_level": "CRITICAL"})


def test_failed_webhook_does_not_raise():
    assert WebhookAlerter("http://127.0.0.1:9/none", timeout=0.5).send({}) is False


# ---------------------------------------------------------------- incident logger


class _FakeAlerter:
    def __init__(self):
        self.sent = []

    def notify(self, incident):
        self.sent.append(incident)
        return True


def test_logger_stores_crop_row_and_alerts_once_per_track(settings, frame):
    alerter = _FakeAlerter()
    logger = IncidentLogger(settings, alerter=alerter, source="test")
    det = make_detection([100, 100, 250, 350])

    incident = logger.log_detection(frame, det, grid_sector="Sector A")
    assert incident["id"] == 1
    assert incident["sector"] == "Sector A"
    snapshot = settings.snapshots_dir / incident["snapshot"]
    assert cv2.imread(str(snapshot)).shape[:2] == (250, 150)

    # Same person, same level, next frame: not logged again
    assert logger.log_detection(frame, det) is None
    # Level change is logged
    assert logger.log_detection(frame, make_detection([100, 100, 250, 350], "WARNING")) is not None
    assert logger.store.count() == 2
    assert len(alerter.sent) == 2

    logger.reset()
    assert logger.log_detection(frame, det) is not None


def test_logger_stores_relative_snapshot_names(settings, frame):
    logger = IncidentLogger(settings, alerter=_FakeAlerter())
    incident = logger.log_detection(frame, make_detection([0, 0, 50, 50], tracker_id=None))
    assert "/" not in incident["snapshot"] and "\\" not in incident["snapshot"]


def test_logger_keeps_frame_size_for_the_field_heat_map(settings, frame):
    logger = IncidentLogger(settings, alerter=_FakeAlerter())
    incident = logger.log_detection(frame, make_detection([10, 20, 60, 120], tracker_id=None))
    height, width = frame.shape[:2]
    stored = logger.store.get(incident["id"])
    assert (stored["frame_width"], stored["frame_height"]) == (width, height)
    assert "frame_width" in logger.store.to_csv().splitlines()[0]


def test_old_databases_gain_frame_size_columns(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE incidents (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, "
        "sector TEXT NOT NULL, source TEXT NOT NULL, tracker_id INTEGER, triage_level TEXT NOT NULL, "
        "posture TEXT NOT NULL, confidence REAL NOT NULL, x1 INTEGER, y1 INTEGER, x2 INTEGER, "
        "y2 INTEGER, snapshot TEXT)"
    )
    con.execute(
        "INSERT INTO incidents (timestamp, sector, source, triage_level, posture, confidence, "
        "x1, y1, x2, y2) VALUES ('2026-12-01T00:00:00+00:00', 'A', 'old', 'WARNING', 'x', 0.5, 1, 2, 3, 4)"
    )
    con.commit()
    con.close()

    s = IncidentStore(db, tmp_path / "snaps")
    try:
        old = s.get(1)
        assert (old["frame_width"], old["frame_height"]) == (0, 0)  # unknown, not guessed
    finally:
        s.close()
