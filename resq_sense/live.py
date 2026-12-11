"""Live OpenCV HUD for a webcam, video file or RTSP stream.

Keys: T cycle view filters, S save frame, + / - change confidence, Q or Esc quit.
"""

from __future__ import annotations

import logging
import time

import cv2

from .pipeline import Pipeline
from .settings import Settings, get_settings
from .vision_filters import AVAILABLE_FILTERS

log = logging.getLogger(__name__)

try:
    import winsound

    HAS_WINSOUND = True
except ImportError:  # not Windows
    HAS_WINSOUND = False


def _beep(enabled: bool) -> None:
    if enabled and HAS_WINSOUND:
        try:
            winsound.Beep(1200, 150)
        except RuntimeError:
            pass


def _open(source: int | str) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened() and isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # Windows fallback
    return cap if cap.isOpened() else None


def run_live_feed(
    source: int | str = 0,
    *,
    settings: Settings | None = None,
    conf_threshold: float | None = None,
    sector_name: str = "Sector-Alpha-1",
    enable_audio_alert: bool = True,
    record_output: str | None = None,
    tiled: bool | None = None,
    show_window: bool = True,
) -> int:
    """Run until the stream ends or the user quits. Returns the number of incidents logged."""
    s = settings or get_settings()
    pipeline = Pipeline(s, source="live")
    conf = s.conf_threshold if conf_threshold is None else conf_threshold

    cap = _open(source)
    if cap is None:
        log.error("Cannot open video source %r", source)
        return 0
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer = None
    if record_output:
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(record_output, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, size)

    filter_index, fps, prev, logged = 0, 0.0, time.time(), 0
    log.info("Live feed started on %r (tracker=%s, tiled=%s)", source, s.tracker, tiled or s.tiled)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                log.info("End of stream")
                break

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, now - prev))
            prev = now

            result = pipeline.process(
                frame,
                conf=conf,
                filter_name=AVAILABLE_FILTERS[filter_index],
                sector=sector_name,
                tiled=tiled,
            )
            logged += len(result.new_incidents)
            for incident in result.new_incidents:
                if incident["triage_level"] == "CRITICAL":
                    log.warning(
                        "CRITICAL: track %s, %s, snapshot %s",
                        incident["tracker_id"], incident["posture"], incident["snapshot"],
                    )  # fmt: skip
                    _beep(enable_audio_alert)

            display = pipeline.render(result, sector=sector_name, fps=fps)
            if writer is not None:
                writer.write(display)
            if not show_window:
                continue

            cv2.imshow("ResQ Sense - live", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("t"), ord("T")):
                filter_index = (filter_index + 1) % len(AVAILABLE_FILTERS)
                log.info("Filter: %s", AVAILABLE_FILTERS[filter_index])
            elif key in (ord("s"), ord("S")):
                path = s.snapshots_dir / f"manual_{int(time.time())}.jpg"
                cv2.imwrite(str(path), display)
                log.info("Saved %s", path)
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
                log.info("Confidence: %.2f", conf)
            elif key in (ord("-"), ord("_")):
                conf = max(0.10, round(conf - 0.05, 2))
                log.info("Confidence: %.2f", conf)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
    log.info("Session ended: %d incidents logged", logged)
    return logged
