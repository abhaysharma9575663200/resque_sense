# ResQ_sense

Person detection for search-and-rescue imagery. Built with YOLOv8 and OpenCV, with a live
webcam HUD and a Streamlit dashboard.

> **Status: prototype.** It uses the stock COCO-pretrained YOLOv8n model (person class
> only). It has not yet been trained or evaluated on disaster imagery. The priority labels
> are a heuristic based on bounding-box shape, not medical triage. A human must verify
> every output before it informs a rescue decision.

## What it does

| Component | How it works |
|---|---|
| Detection | Ultralytics YOLOv8n pretrained on COCO, filtered to class 0 (person). Any custom `.pt` model can be swapped in. |
| Priority heuristic | Bounding-box width ÷ height: **≥ 1.20 → CRITICAL** (lying / horizontal), **≥ 0.75 → WARNING** (crouched / partial), otherwise **AMBULATORY** (standing). |
| View filters | CLAHE low-light contrast; false-colour Inferno / Ironbow colour maps on grayscale (a visual aid only, **not** thermal data); Canny edge contrast. |
| Tracking | IoU matching between frames gives each person a temporary ID. |
| Incident log | One crop plus one CSV row per tracked person, logged again only if their priority changes. Saved to `snapshots/` and `data/incident_log.csv`. |

## Quick start

```bash
pip install -r requirements.txt
```

The default model, `yolov8n.pt`, downloads automatically on first run.

**Live webcam HUD (OpenCV window)**

```bash
python app_live.py
python app_live.py --source 0 --model yolov8n.pt --conf 0.35 --sector Sector-Bravo-2
python app_live.py --source footage.mp4 --record out.mp4
```

| Key | Action |
|---|---|
| `T` | Cycle view filters |
| `S` | Save a snapshot of the current frame |
| `+` / `-` | Raise / lower the confidence threshold |
| `Q` / `Esc` | Quit |

**Streamlit dashboard**

```bash
streamlit run app_dashboard.py
```

Features: live webcam, photo upload, camera snapshot, custom model upload, analytics,
incident log with CSV export. `app_dashboard_redesigned.py` is an alternative layout of
the same features.

## Tests

```bash
python test_triage.py              # priority heuristic
python test_tracker.py             # ID kept across frames
python test_incident_logger.py     # CSV row, crop, one log per tracked person
python test_backend_integration.py # detect -> track -> triage on test_image.jpg
```

## Project layout

```
resq_sense/
  config.py           paths, thresholds, filter names
  engine.py           YOLO wrapper: detect() and draw_hud()
  triage.py           box-shape priority heuristic
  tracker.py          IoU tracker
  vision_filters.py   CLAHE, false-colour, edge filters
  incident_logger.py  crops + CSV log
app_live.py           OpenCV live HUD
app_dashboard.py      Streamlit dashboard
models/               custom weights (not committed)
```

## Known limitations

- **Aerial views:** the stock model misses most people in aerial shots. On
  `test_image.jpg`, an aerial crowd of about 100 people, it detects 1 at default settings.
- **No accuracy numbers:** there are no precision or recall figures on disaster or
  search-and-rescue data yet.
- **Shape heuristic:** box shape cannot tell a lying person from someone seen at an angle
  or from above, and occlusion changes the box.
- **Speed:** CPU and GPU frame rates have not been benchmarked.

## Research basis

The design follows the framework review in:

> Vivek Sharma & Manish Dixit, "Human Body Detection in Disaster Environments: A Review of
> Framework Design and Development Strategies," *Journal of Global Research in Electronics
> and Communication (JGREC)*, 1(9), 01–06, September 2025.

```bibtex
@article{sharma2025human,
  title={Human Body Detection in Disaster Environments: A Review of Framework Design and Development Strategies},
  author={Sharma, Vivek and Dixit, Manish},
  journal={Journal of Global Research in Electronics and Communication},
  volume={1},
  number={9},
  pages={01--06},
  year={2025}
}
```
