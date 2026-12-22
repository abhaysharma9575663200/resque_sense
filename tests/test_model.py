"""Tests that run the real YOLO model (weights download on first run)."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import TEST_IMAGE
from fastapi.testclient import TestClient

from resq_sense.api import create_app
from resq_sense.pipeline import Pipeline

pytestmark = pytest.mark.model

REQUIRED_KEYS = {
    "box", "confidence", "class_id", "class_name", "posture",
    "triage_level", "priority_rank", "aspect_ratio",
}  # fmt: skip

# ---------------------------------------------------------------- engine


def test_detect_returns_typed_detections(engine, test_image):
    detections, latency = engine.detect(test_image)
    assert latency > 0
    assert detections, "expected at least one person in the test image"
    for det in detections:
        assert REQUIRED_KEYS <= det.keys()
        assert det["class_name"] == "person"
        x1, y1, x2, y2 = det["box"]
        assert 0 <= x1 < x2 <= test_image.shape[1] and 0 <= y1 < y2 <= test_image.shape[0]


def test_tiled_detection_finds_more_small_people(engine, test_image):
    plain, _ = engine.detect(test_image)
    tiled, _ = engine.detect(test_image, tiled=True)
    # Aerial crowd of ~100 people: tiling must find many more than the plain pass
    assert len(tiled) >= len(plain) + 10


def test_bytetrack_assigns_ids(engine, test_image):
    engine.reset_tracking()
    first, _ = engine.track(test_image, conf_threshold=0.1)
    second, _ = engine.track(test_image, conf_threshold=0.1)
    if not first:
        pytest.skip("no person tracked at this confidence")
    assert all(d.get("tracker_id") is not None for d in second)


@pytest.mark.parametrize(
    ("frame", "error"),
    [
        (None, ValueError),
        ([[1, 2, 3]], TypeError),
        (np.zeros((0, 0, 3), np.uint8), ValueError),
        (np.zeros((10, 10), np.uint8), ValueError),
    ],
)
def test_detect_rejects_bad_frames(engine, frame, error):
    with pytest.raises(error):
        engine.detect(frame)


def test_detect_rejects_bad_thresholds(engine, test_image):
    with pytest.raises(ValueError):
        engine.detect(test_image, conf_threshold=1.5)


def test_draw_hud_accepts_fps(engine, test_image):
    detections, latency = engine.detect(test_image)
    hud = engine.draw_hud(test_image, detections, latency_ms=latency, fps=12.5)
    assert hud.shape == test_image.shape


# ---------------------------------------------------------------- pipeline


def test_pipeline_logs_each_tracked_person_once(settings, engine, test_image):
    pipeline = Pipeline(settings, engine=engine, source="test")
    first = pipeline.process(test_image, sector="S1")
    again = [pipeline.process(test_image, sector="S1") for _ in range(3)]
    assert len(first.new_incidents) == len(first.detections)
    assert sum(len(r.new_incidents) for r in again) == 0
    assert pipeline.logger.store.count() == len(first.detections)


# ---------------------------------------------------------------- API


@pytest.fixture
def client(settings, engine):
    settings = settings.model_copy(update={"api_key": "secret"})
    app = create_app(settings, Pipeline(settings, engine=engine, source="api"))
    with TestClient(app) as c:
        c.headers["X-API-Key"] = "secret"
        yield c


def _upload(path=TEST_IMAGE):
    with open(path, "rb") as fh:
        return {"file": ("test.jpg", fh.read(), "image/jpeg")}


def test_health_is_public(client):
    response = client.get("/health", headers={"X-API-Key": ""})
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_key_required(client):
    assert client.get("/v1/incidents", headers={"X-API-Key": "wrong"}).status_code == 401


def test_detect_json(client):
    response = client.post("/v1/detect", files=_upload(), params={"tiled": "true"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == len(body["detections"]) > 0
    assert body["tiled"] is True
    assert body["incidents_logged"] == 0


def test_detect_annotated_jpeg(client):
    response = client.post("/v1/detect", files=_upload(), params={"annotate": "true"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:2] == b"\xff\xd8"


def test_detect_rejects_non_image(client):
    files = {"file": ("x.jpg", b"not an image", "image/jpeg")}
    assert client.post("/v1/detect", files=files).status_code == 415


def test_detect_rejects_unknown_filter(client):
    assert client.post("/v1/detect", files=_upload(), params={"filter": "X-ray"}).status_code == 422


def test_incident_flow(client):
    response = client.post("/v1/detect", files=_upload(), params={"log": "true", "sector": "S9"})
    logged = response.json()["incidents_logged"]
    assert logged > 0

    incidents = client.get("/v1/incidents", params={"sector": "S9", "limit": 500}).json()
    assert len(incidents) == logged
    first = incidents[0]
    image_h, image_w = response.json()["image_height"], response.json()["image_width"]
    assert (first["frame_width"], first["frame_height"]) == (image_w, image_h)

    assert client.get(f"/v1/incidents/{first['id']}").json()["id"] == first["id"]
    snapshot = client.get(first["snapshot_url"])
    assert snapshot.status_code == 200 and snapshot.content[:2] == b"\xff\xd8"

    assert client.get("/v1/incidents/summary").json()["total"] == logged
    csv_text = client.get("/v1/incidents/export.csv").text
    assert len(csv_text.strip().splitlines()) == logged + 1
    assert client.get("/v1/incidents/999999").status_code == 404


# ---------------------------------------------------------------- video streams


def test_stream_tracking_logs_each_person_once(client):
    assert client.post("/v1/stream/reset").json() == {"status": "reset"}
    params = {"log": "true", "track": "true", "sector": "Cam-1"}
    first = client.post("/v1/detect", files=_upload(), params=params).json()
    assert first["incidents_logged"] == first["count"] > 0
    assert all(d["tracker_id"] is not None for d in first["detections"])
    for _ in range(3):
        again = client.post("/v1/detect", files=_upload(), params=params).json()
        assert again["incidents_logged"] == 0

    # A new stream forgets the old tracks, so the same people are logged again
    client.post("/v1/stream/reset")
    fresh = client.post("/v1/detect", files=_upload(), params=params).json()
    assert fresh["incidents_logged"] == fresh["count"]
    assert client.get("/v1/incidents/summary").json()["by_sector"] == {"Cam-1": 2 * first["count"]}


# ---------------------------------------------------------------- console


def test_console_page_is_served_with_strict_csp(client):
    response = client.get("/", headers={"X-API-Key": ""})
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Mission Console" in response.text
    csp = response.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/console/console.css", "text/css"),
        ("/console/console.js", "javascript"),
        ("/console/favicon.svg", "image/svg+xml"),
        ("/console/fonts/barlow-500.woff2", "font/woff2"),
    ],
)
def test_console_assets_are_public(client, path, kind):
    response = client.get(path, headers={"X-API-Key": ""})
    assert response.status_code == 200
    assert kind in response.headers["content-type"]


def test_console_references_only_shipped_assets(client):
    html = client.get("/").text
    css = client.get("/console/console.css").text
    for ref in re.findall(r'(?:href|src)="(/console/[^"]+)"', html) + [
        "/console/" + u for u in re.findall(r'url\("([^"]+)"\)', css)
    ]:
        assert client.get(ref).status_code == 200, ref


def test_health_reports_console_facts(client):
    body = client.get("/health").json()
    assert body["auth_required"] is True
    assert body["max_upload_mb"] == 15
