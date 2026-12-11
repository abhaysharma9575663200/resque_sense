# ResQ Sense

[![CI](https://github.com/abhaysharma9575663200/resque_sense/actions/workflows/ci.yml/badge.svg)](https://github.com/abhaysharma9575663200/resque_sense/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)

Person detection and incident pipeline for search-and-rescue imagery. It provides a detection
engine, a REST API, an incident database with webhook alerts, a browser-based mission console
and a live video HUD, all built on one shared pipeline.

![Mission console, analytics view](docs/console-analytics.png)

> **Status: v0.2, prototype model.** The detector is the stock COCO-pretrained YOLOv8n,
> not yet trained or evaluated on disaster imagery ([model card](MODEL_CARD.md)). Priority
> labels are a box-shape heuristic, not medical triage. A person must verify every output.

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        CAM[Webcam / video / RTSP]
        IMG[Image upload]
    end
    subgraph Core["resq_sense (library)"]
        F[View filter] --> D[Detector<br/>YOLOv8, plain or tiled]
        D --> T[Tracker<br/>IoU / ByteTrack / BoT-SORT]
        T --> P[Posture heuristic]
        P --> L[Incident logger]
        L --> PR[Privacy filter<br/>face blur]
        L --> DB[(SQLite)]
        L --> W[Webhook alerts]
    end
    CAM --> LIVE[resq live]
    CAM --> CON[Mission console<br/>browser]
    IMG --> CON
    CON --> API[FastAPI service]
    LIVE & API --> F
    API --> DB
```

## Features

| Area | What it does |
|---|---|
| Detection | YOLOv8 (any Ultralytics `.pt` or exported model), person class only. |
| Tiled inference | Cuts large or aerial images into overlapping tiles so distant people are detectable, then merges results with NMS. |
| Tracking | IoU tracker, or Ultralytics ByteTrack / BoT-SORT (`RESQ_TRACKER`). |
| Priority | Width ÷ height: ≥ 1.20 CRITICAL (lying), ≥ 0.75 WARNING (crouched), otherwise AMBULATORY. |
| Incident log | One row per tracked person (again if their priority changes), in SQLite with CSV export and retention purge. |
| Privacy | Saved crops get faces blurred (OpenCV YuNet). If the face model is missing, the whole crop is pixelated. |
| Alerts | JSON webhook for new incidents at or above a chosen level, sent in the background. |
| Interfaces | Mission console (browser), REST API, `resq` CLI, OpenCV live HUD. |
| View filters | CLAHE low-light, edge contrast, false-colour palettes (a visual aid, not thermal data). |

## Quick start

```bash
git clone https://github.com/abhaysharma9575663200/resque_sense.git
cd resque_sense
pip install -e ".[api]"           # add ,dev for tests and linting
```

The default weights (`yolov8n.pt`) and the face model download on first use.

```bash
resq detect tests/test_image.jpg --tiled --out annotated.jpg   # one image
resq live --source 0                                           # webcam HUD (T: filters, S: save, Q: quit)
resq live --source rtsp://camera/stream --headless --record out.mp4
resq serve                                                     # console at http://127.0.0.1:8000, API docs at /docs
resq benchmark --tiled                                         # latency table
```

## Mission console

`resq serve` serves an operator console at http://127.0.0.1:8000. It is plain HTML, CSS and
JavaScript with bundled fonts, so it works offline and needs no build step.

| View | What it shows |
|---|---|
| Operations | Incident queue (priority or latest, level and sector filters), sensor view for images or a live browser camera with detection boxes, and the selected incident with its privacy-filtered snapshot |
| Analytics | Totals, priority mix, incidents over time, by sector and by confidence, and the incident log, for the last hour, 24 hours, 7 days or all time |
| System | Service settings, API key entry, licence and research notes |

The browser camera needs `localhost` or HTTPS. Frames go to `/v1/detect?track=true`, so each
tracked person is logged once. The page is served with a strict content security policy, and all
server data is inserted as text, never as HTML.

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, version, model, tracker (no auth) |
| POST | `/v1/detect` | Detect people in an uploaded image; `?tiled=`, `?filter=`, `?conf=`, `?log=true` to store incidents, `?track=true` for frames of one video stream, `?annotate=true` for a JPEG |
| POST | `/v1/stream/reset` | Forget track IDs before a new video stream |
| GET | `/v1/incidents` | List incidents, newest first; `?level=`, `?sector=`, `?since=`, `?limit=`, `?offset=` |
| GET | `/v1/incidents/summary` | Totals by priority level and by sector |
| GET | `/v1/incidents/export.csv` | Full log as CSV |
| GET | `/v1/incidents/{id}` | One incident |
| GET | `/v1/incidents/{id}/snapshot` | Its privacy-filtered crop |
| GET | `/v1/models` | Active and custom models, available filters |

```bash
curl -F "file=@tests/test_image.jpg" "http://127.0.0.1:8000/v1/detect?tiled=true&log=true&sector=Bravo-2"
curl "http://127.0.0.1:8000/v1/incidents?level=CRITICAL"
```

When `RESQ_API_KEY` is set, every `/v1/*` call needs the header `X-API-Key`.

## Configuration

All settings come from environment variables or a `.env` file. See [`.env.example`](.env.example)
for the full list. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `RESQ_MODEL_PATH` | `yolov8n.pt` | Weights or exported model |
| `RESQ_DEVICE` | auto | `cpu`, `0` (GPU) … |
| `RESQ_TILED` / `RESQ_TILE_SIZE` | `false` / `512` | Sliced inference |
| `RESQ_TRACKER` | `iou` | `iou`, `bytetrack`, `botsort` |
| `RESQ_PRIVACY` | `blur_faces` | `blur_faces`, `pixelate`, `off` |
| `RESQ_ALERT_WEBHOOK_URL` | none | Where to POST alerts |
| `RESQ_RETENTION_DAYS` | `30` | Delete older incidents and crops (0 = keep) |
| `RESQ_API_KEY` | none | Require `X-API-Key` on `/v1/*` |

## Docker

```bash
docker build -t resq-sense .
docker run -p 8000:8000 -v resq-data:/data resq-sense
```

The image is CPU-only, runs as a non-root user, has the weights baked in, logs JSON and has
a health check.

## Benchmarks

`resq benchmark --tiled --onnx --runs 20` with `RESQ_TILE_SIZE=256`, on an AMD Ryzen laptop CPU.
Input: `tests/test_image.jpg`, a 520×384 aerial photo of a crowd of about 100 people.

| Variant | People found | Mean ms | p95 ms | FPS |
|---|---|---|---|---|
| PyTorch, plain | 1 | 37.9 | 43.7 | 26.4 |
| PyTorch, tiled (256 px) | **45** | 347.4 | 380.8 | 2.9 |
| ONNX Runtime, plain | 1 | 45.2 | 59.2 | 22.1 |

Tiling trades speed for recall on small people. ONNX Runtime was not faster than PyTorch on this CPU.

## Development

```bash
pip install -e ".[api,dev]"
pytest -m "not model"     # 36 fast tests, no weights needed
pytest -m model           # 25 tests with the real model, API, video streams and console
ruff check . && ruff format --check .
pre-commit install        # hooks: ruff, large files, no weights or PDFs
```

CI runs lint, both test sets on Python 3.11 and 3.12, and a Docker build on every push.

## Project layout

```
resq_sense/
  settings.py         typed settings (RESQ_* env vars)
  engine.py           YOLO wrapper: detect, tiled detect, track, HUD
  tiling.py           tile windows + merged NMS
  tracker.py          IoU tracker
  triage.py           posture heuristic
  pipeline.py         filter -> detect -> track -> log -> alert
  incident_logger.py  crops + rows + alerts, once per tracked person
  storage.py          SQLite incident store
  privacy.py          face blur / pixelate
  alerts.py           webhook alerts
  api.py              FastAPI service
  cli.py              `resq` command
  live.py             OpenCV live HUD
  web/                mission console (HTML, CSS, JS, fonts)
app_live.py           wrapper for `resq live`
tests/                pytest suite and test image
```

## Limitations

- **Not evaluated:** no precision or recall figures on disaster data yet; the detector is not fine-tuned.
- **Posture heuristic:** box shape cannot tell a lying person from one seen at an angle or from above.
- **No GPS or map output** yet.
- **Test image:** `tests/test_image.jpg` is a crowd photo of unknown origin, kept only as a test
  fixture. It should be replaced with an image with a known licence.

## Licence

AGPL-3.0 ([LICENSE](LICENSE)), matching the Ultralytics YOLO library and weights it builds on.

## Research basis

> Vivek Sharma & Manish Dixit, "Human Body Detection in Disaster Environments: A Review of
> Framework Design and Development Strategies," *Journal of Global Research in Electronics
> and Communication (JGREC)*, 1(9), 01–06, September 2025.
