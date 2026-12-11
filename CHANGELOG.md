# Changelog

This project follows [Semantic Versioning](https://semver.org/). Dates are YYYY-MM-DD.

## [0.2.0] - 2026-12-11

### Added
- REST API (FastAPI): `/health`, `/v1/detect` (JSON or annotated JPEG), `/v1/incidents`
  with filters and paging, `/v1/incidents/summary`, `/v1/incidents/export.csv`,
  `/v1/incidents/{id}`, `/v1/incidents/{id}/snapshot`, `/v1/models`. Optional API key.
- `resq` command line: `serve`, `live`, `detect`, `benchmark`, `export`, `purge`, `version`.
- Tiled (sliced) inference for small people in aerial images. On the bundled aerial test
  image it finds 45 people where the plain pass finds 1.
- ByteTrack and BoT-SORT tracking through Ultralytics (`RESQ_TRACKER`), next to the IoU tracker.
- SQLite incident store with indexes, CSV export and a retention purge (`RESQ_RETENTION_DAYS`).
- Privacy filter for saved crops: face blur (OpenCV YuNet) that falls back to pixelating the
  whole crop if the face model is unavailable; or pixelate; or off.
- Webhook alerts for new incidents at or above a priority level.
- Typed settings from environment variables / `.env` (pydantic-settings), see `.env.example`.
- Shared frame pipeline used by the live HUD, the dashboard and the API.
- JSON logging option, Dockerfile, GitHub Actions CI (lint, tests on 3.11 and 3.12, Docker
  build), pre-commit hooks, pytest suite (54 tests), model card, AGPL-3.0 licence.
- Video files and RTSP URLs as live sources.

### Changed
- Package metadata moved to `pyproject.toml`; `requirements.txt` kept for Streamlit Cloud.
- "Thermal" filters renamed "False-colour" (old names still accepted).
- Dashboard reads the incident database instead of a CSV and offers tiled detection.
- `app_live.py` is now a thin wrapper around `resq live`.

### Removed
- `app_dashboard_redesigned.py` (duplicate of `app_dashboard.py`; still in git history).
- Root-level test scripts (replaced by `tests/`).

## [0.1.1] - 2026-12-11

### Fixed
- Live mode and the dashboard live tab crashed on the first detection.
- Every detection was logged on every frame; now once per tracked person.

### Removed
- Unrelated files, model weights, crops and logs from the repository and its history.

## [0.1.0] - 2026-11-24

- First upload: YOLOv8 person detection, box-shape priority heuristic, view filters,
  IoU tracker, CSV incident log, OpenCV live HUD and Streamlit dashboard.
