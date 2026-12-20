from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from resq_sense.settings import ROOT_DIR, Settings

TEST_IMAGE = Path(__file__).parent / "test_image.jpg"
MODEL_PATH = ROOT_DIR / "yolov8n.pt"  # downloaded by Ultralytics on first use


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings that write only inside a temp folder and never call out."""
    return Settings(
        _env_file=None,
        model_path=str(MODEL_PATH),
        data_dir=tmp_path / "data",
        snapshots_dir=tmp_path / "snapshots",
        models_dir=tmp_path / "models",
        privacy="pixelate",
        alert_webhook_url=None,
        retention_days=0,
        min_track_frames=1,
    )


@pytest.fixture
def frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


@pytest.fixture(scope="session")
def test_image() -> np.ndarray:
    image = cv2.imread(str(TEST_IMAGE))
    assert image is not None, "tests/test_image.jpg missing"
    return image


@pytest.fixture(scope="session")
def engine():
    from resq_sense.engine import ResQSenseEngine

    return ResQSenseEngine(str(MODEL_PATH), tile_size=256, tile_overlap=0.2)


def make_detection(box, level="CRITICAL", tracker_id=1, confidence=0.9) -> dict:
    return {
        "box": list(box),
        "confidence": confidence,
        "class_id": 0,
        "class_name": "person",
        "posture": "Lying / Horizontal",
        "triage_level": level,
        "priority_rank": {"CRITICAL": 1, "WARNING": 2, "AMBULATORY": 3}[level],
        "aspect_ratio": 1.5,
        "tracker_id": tracker_id,
    }
