"""Fast tests: no model weights needed."""

from __future__ import annotations

import pytest

from resq_sense.settings import Settings
from resq_sense.tiling import tile_windows
from resq_sense.tracker import SurvivorTracker
from resq_sense.triage import assess_posture
from resq_sense.vision_filters import AVAILABLE_FILTERS, apply_filter, normalize_filter

# ---------------------------------------------------------------- triage


@pytest.mark.parametrize(
    ("box", "posture", "level"),
    [
        ([10, 10, 150, 50], "Lying / Horizontal", "CRITICAL"),
        ([0, 0, 120, 100], "Lying / Horizontal", "CRITICAL"),  # ratio exactly 1.20
        ([10, 10, 100, 100], "Crouched / Partial", "WARNING"),
        ([0, 0, 75, 100], "Crouched / Partial", "WARNING"),  # ratio exactly 0.75
        ([10, 10, 50, 150], "Standing / Vertical", "AMBULATORY"),
    ],
)
def test_assess_posture(box, posture, level):
    assert assess_posture(box) == (posture, level)


# ---------------------------------------------------------------- tracker


def test_tracker_keeps_id_for_overlapping_box():
    tracker = SurvivorTracker()
    first = tracker.update([{"box": [100, 100, 150, 200]}])
    second = tracker.update([{"box": [105, 102, 155, 202]}])
    assert first[0]["tracker_id"] == second[0]["tracker_id"]


def test_tracker_new_id_for_distant_box():
    tracker = SurvivorTracker()
    first = tracker.update([{"box": [0, 0, 50, 100]}])
    second = tracker.update([{"box": [400, 300, 450, 400]}])
    assert first[0]["tracker_id"] != second[0]["tracker_id"]


def test_tracker_drops_track_after_max_disappeared():
    tracker = SurvivorTracker(max_disappeared=2)
    tracker.update([{"box": [0, 0, 50, 100]}])
    for _ in range(3):
        tracker.update([])
    assert tracker.tracks == {}


def test_tracker_rejects_bad_arguments():
    with pytest.raises(ValueError):
        SurvivorTracker(iou_threshold=1.5)
    with pytest.raises(ValueError):
        SurvivorTracker(max_disappeared=-1)


# ---------------------------------------------------------------- tiling


def _covered(windows, height, width):
    grid = [[False] * width for _ in range(height)]
    for x1, y1, x2, y2 in windows:
        for y in range(y1, y2):
            for x in range(x1, x2):
                grid[y][x] = True
    return all(all(row) for row in grid)


def test_tiles_cover_image_with_overlap():
    windows = tile_windows(100, 230, tile=64, overlap=0.25)
    assert _covered(windows, 100, 230)
    assert all(x2 - x1 == 64 and y2 - y1 == 64 for x1, y1, x2, y2 in windows)
    xs = sorted({w[0] for w in windows})
    assert xs[-1] == 230 - 64  # last tile ends at the edge


def test_single_tile_when_image_is_small():
    assert tile_windows(100, 120, tile=256, overlap=0.2) == [(0, 0, 120, 100)]


@pytest.mark.parametrize(("tile", "overlap"), [(0, 0.2), (64, 1.0), (64, -0.1)])
def test_tile_arguments_validated(tile, overlap):
    with pytest.raises(ValueError):
        tile_windows(100, 100, tile=tile, overlap=overlap)


# ---------------------------------------------------------------- filters


@pytest.mark.parametrize("name", AVAILABLE_FILTERS)
def test_every_filter_keeps_shape(frame, name):
    out = apply_filter(frame, name)
    assert out.shape == frame.shape


def test_old_filter_names_still_accepted():
    assert normalize_filter("Thermal Inferno") == "False-colour Inferno"


def test_unknown_filter_rejected():
    with pytest.raises(ValueError):
        normalize_filter("X-ray")


# ---------------------------------------------------------------- settings


def test_settings_read_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RESQ_CONF_THRESHOLD", "0.4")
    monkeypatch.setenv("RESQ_TRACKER", "bytetrack")
    monkeypatch.setenv("RESQ_DATA_DIR", str(tmp_path))
    s = Settings(_env_file=None)
    assert s.conf_threshold == 0.4
    assert s.tracker == "bytetrack"
    assert s.db_path == tmp_path / "resq.db"


def test_settings_reject_invalid_values(monkeypatch):
    monkeypatch.setenv("RESQ_CONF_THRESHOLD", "1.7")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
