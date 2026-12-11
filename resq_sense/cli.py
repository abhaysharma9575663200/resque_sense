"""Command line: resq {serve,live,detect,benchmark,export,purge,version}."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from . import __version__
from .log import configure_logging
from .settings import ROOT_DIR, get_settings


def _source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("resq_sense.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_live(args) -> int:
    from .live import run_live_feed

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"model_path": args.model})
    run_live_feed(
        _source(args.source),
        settings=settings,
        conf_threshold=args.conf,
        sector_name=args.sector,
        enable_audio_alert=not args.no_sound,
        record_output=args.record,
        tiled=args.tiled or None,
        show_window=not args.headless,
    )
    return 0


def cmd_detect(args) -> int:
    import cv2

    from .pipeline import Pipeline

    image = cv2.imread(args.image)
    if image is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        return 2
    pipeline = Pipeline(get_settings(), log_incidents=args.log, source="cli")
    result = pipeline.process(
        image, filter_name=args.filter, tiled=args.tiled, track=False, log=args.log, sector=args.sector
    )
    if args.out:
        cv2.imwrite(args.out, pipeline.render(result, sector=args.sector))
    if args.json:
        report = {
            "count": len(result.detections),
            "counts": result.counts,
            "latency_ms": round(result.latency_ms, 1),
            "tiled": result.tiled,
            "filter": result.filter_name,
            "detections": result.detections,
        }
        print(json.dumps(report, indent=2))
    else:
        print(f"{len(result.detections)} people in {result.latency_ms:.0f} ms  {result.counts}")
    return 0


def _time_runs(fn, runs: int) -> list[float]:
    for _ in range(2):  # warm-up
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return times


def cmd_benchmark(args) -> int:
    import cv2

    from .engine import ResQSenseEngine

    settings = get_settings()
    image = cv2.imread(args.image)
    if image is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        return 2

    variants = [("PyTorch", settings.model_path, False)]
    if args.tiled:
        variants.append((f"PyTorch tiled ({settings.tile_size}px)", settings.model_path, True))
    if args.onnx:
        from ultralytics import YOLO

        onnx_path = YOLO(settings.model_path).export(format="onnx", imgsz=settings.image_size)
        variants.append(("ONNX Runtime", str(onnx_path), False))

    import platform

    cpu = platform.processor() or platform.machine()
    size = f"{image.shape[1]}x{image.shape[0]}"
    print(
        f"Image {Path(args.image).name} {size}, {args.runs} runs, {cpu}, device={settings.device or 'auto'}\n"
    )
    conf, iou = settings.conf_threshold, settings.iou_threshold
    print("| Variant | People found | Mean ms | p50 ms | p95 ms | FPS |")
    print("|---|---|---|---|---|---|")
    for name, path, tiled in variants:
        engine = ResQSenseEngine(
            path,
            device=settings.device,
            image_size=settings.image_size,
            tile_size=settings.tile_size,
            tile_overlap=settings.tile_overlap,
        )
        found = len(engine.detect(image, settings.conf_threshold, settings.iou_threshold, tiled)[0])
        times = sorted(_time_runs(lambda e=engine, t=tiled: e.detect(image, conf, iou, t), args.runs))
        mean = statistics.fmean(times)
        p50 = statistics.median(times)
        p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
        print(f"| {name} | {found} | {mean:.1f} | {p50:.1f} | {p95:.1f} | {1000 / mean:.1f} |")
    return 0


def cmd_export(args) -> int:
    from ultralytics import YOLO

    settings = get_settings()
    path = YOLO(settings.model_path).export(format=args.format, imgsz=settings.image_size)
    print(path)
    return 0


def cmd_purge(args) -> int:
    from .storage import IncidentStore

    settings = get_settings()
    days = settings.retention_days if args.days is None else args.days
    removed = IncidentStore(settings.db_path, settings.snapshots_dir).purge_older_than(days)
    print(f"Removed {removed} incidents older than {days} days")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="resq", description="ResQ Sense command line")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("live", help="live HUD on a webcam, video file or RTSP URL")
    s.add_argument("--source", default="0", help="camera index, file path or rtsp:// URL")
    s.add_argument("--model", help="weights path (default from settings)")
    s.add_argument("--conf", type=float)
    s.add_argument("--sector", default="Sector-Alpha-1")
    s.add_argument("--tiled", action="store_true", help="sliced inference for small people")
    s.add_argument("--record", help="save the annotated stream to this .mp4")
    s.add_argument("--no-sound", action="store_true")
    s.add_argument("--headless", action="store_true", help="no window (record/log only)")
    s.set_defaults(fn=cmd_live)

    s = sub.add_parser("detect", help="detect people in one image")
    s.add_argument("image")
    s.add_argument("--tiled", action="store_true")
    s.add_argument("--filter", default="Normal")
    s.add_argument("--sector", default="Unspecified")
    s.add_argument("--out", help="write the annotated image here")
    s.add_argument("--log", action="store_true", help="store detections as incidents")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_detect)

    s = sub.add_parser("benchmark", help="latency / FPS table on one image")
    s.add_argument("--image", default=str(ROOT_DIR / "tests" / "test_image.jpg"))
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--tiled", action="store_true", help="also time tiled inference")
    s.add_argument("--onnx", action="store_true", help="also export and time ONNX Runtime")
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("export", help="export the model (onnx, openvino, torchscript, ...)")
    s.add_argument("--format", default="onnx")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("purge", help="delete incidents older than the retention period")
    s.add_argument("--days", type=int)
    s.set_defaults(fn=cmd_purge)

    s = sub.add_parser("version", help="print the version")
    s.set_defaults(fn=lambda a: print(__version__) or 0)
    return p


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
