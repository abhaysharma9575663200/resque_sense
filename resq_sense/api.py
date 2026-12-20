"""REST API.

Run with ``resq serve`` or ``uvicorn resq_sense.api:app``.
The operator console is served at /, interactive API docs at /docs.
"""

from __future__ import annotations

import logging
import mimetypes
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .log import configure_logging
from .pipeline import Pipeline
from .schemas import (
    ClearanceOut,
    ClearRequest,
    DetectionOut,
    DetectResponse,
    HealthOut,
    IncidentOut,
    IncidentSummary,
    RejectedOut,
    TriageLevel,
)
from .settings import Settings, get_settings
from .vision_filters import AVAILABLE_FILTERS, FILTER_NORMAL, normalize_filter

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"

# Do not rely on the OS registry (Windows maps some of these wrongly); browsers reject
# module scripts and fonts served with the wrong type when nosniff is set.
for _type, _ext in (
    ("text/javascript", ".js"),
    ("text/css", ".css"),
    ("image/svg+xml", ".svg"),
    ("font/woff2", ".woff2"),
):
    mimetypes.add_type(_type, _ext)

# The console loads only its own files; everything else is refused by the browser.
CONSOLE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
        "style-src 'self'; script-src 'self'; connect-src 'self'; font-src 'self'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
}


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(s.log_level, s.log_json)
        p = pipeline or Pipeline(s, source="api")
        p.engine.warmup()
        if s.retention_days and p.logger is not None:
            p.logger.store.purge_older_than(s.retention_days)
        app.state.pipeline = p
        log.info("ResQ Sense API %s ready (model %s)", __version__, s.model_path)
        yield
        if p.logger is not None:
            p.logger.store.close()

    app = FastAPI(
        title="ResQ Sense API",
        version=__version__,
        description="Person detection and incident log for search-and-rescue imagery. "
        "Each detection is checked for a human body with a pose model; priority comes from "
        "the body's posture. It is a visual cue for rescuers, not medical triage.",
        lifespan=lifespan,
    )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if s.api_key and not secrets.compare_digest(x_api_key or "", s.api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")

    def get_pipeline(request: Request) -> Pipeline:
        return request.app.state.pipeline

    def p_verifier(request: Request):
        p = getattr(request.app.state, "pipeline", None)
        return getattr(p, "verifier", None)

    def store(p: Pipeline):
        if p.logger is None:
            raise HTTPException(status_code=503, detail="Incident logging is disabled")
        return p.logger.store

    def incident_out(incident: dict, request: Request) -> IncidentOut:
        url = None
        if incident.get("snapshot"):
            url = str(request.url_for("incident_snapshot", incident_id=incident["id"]))
        return IncidentOut(**{k: v for k, v in incident.items() if k != "snapshot"}, snapshot_url=url)

    auth = [Depends(require_api_key)]
    stream_lock = threading.Lock()  # tracker state is shared by one video stream at a time

    # ------------------------------------------------------------------ console

    @app.get("/", include_in_schema=False)
    def console() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=CONSOLE_HEADERS)

    app.mount("/console", StaticFiles(directory=WEB_DIR), name="console")

    # ------------------------------------------------------------------ system

    @app.get("/health", response_model=HealthOut, tags=["system"])
    def health(request: Request) -> HealthOut:
        return HealthOut(
            status="ok",
            version=__version__,
            model=Path(s.model_path).name,
            device=s.device,
            tracker=s.tracker,
            tiled=s.tiled,
            privacy=s.privacy,
            auth_required=bool(s.api_key),
            alerts_enabled=bool(s.alert_webhook_url),
            retention_days=s.retention_days,
            max_upload_mb=s.max_upload_mb,
            verify_people=p_verifier(request) is not None,
            pose_model=getattr(p_verifier(request), "model_name", None),
            min_track_frames=s.min_track_frames,
        )

    @app.get("/v1/models", dependencies=auth, tags=["system"])
    def models() -> dict:
        custom = sorted(p.name for p in s.models_dir.glob("*.pt")) if s.models_dir.exists() else []
        return {"active": Path(s.model_path).name, "custom": custom, "filters": AVAILABLE_FILTERS}

    # ------------------------------------------------------------------ detection

    @app.post("/v1/detect", dependencies=auth, tags=["detection"], response_model=DetectResponse)
    def detect(
        file: UploadFile = File(..., description="JPEG / PNG / BMP image"),
        conf: float | None = Query(None, ge=0.0, le=1.0),
        iou: float | None = Query(None, ge=0.0, le=1.0),
        filter_name: str = Query(FILTER_NORMAL, alias="filter"),
        tiled: bool | None = Query(None, description="Sliced inference for small/aerial people"),
        sector: str = Query("Unspecified", max_length=64),
        log_incidents: bool = Query(False, alias="log", description="Store detections as incidents"),
        track: bool = Query(
            False,
            description="Keep track IDs across calls, for frames of one video stream. "
            "With log=true each tracked person is then logged once, not on every frame.",
        ),
        annotate: bool = Query(False, description="Return the annotated JPEG instead of JSON"),
        p: Pipeline = Depends(get_pipeline),
    ):
        limit = s.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"Image larger than {s.max_upload_mb} MB")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise HTTPException(status_code=415, detail="File is not a readable image")
        try:
            filter_name = normalize_filter(filter_name)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        options = {
            "conf": conf,
            "iou": iou,
            "filter_name": filter_name,
            "sector": sector,
            "tiled": tiled,
            "log": log_incidents,
        }
        if track:
            with stream_lock:
                result = p.process(image, track=True, **options)
        else:
            result = p.process(image, track=False, **options)
        if annotate:
            ok, jpeg = cv2.imencode(".jpg", p.render(result, sector=sector))
            if not ok:
                raise HTTPException(status_code=500, detail="Could not encode image")
            return Response(
                content=jpeg.tobytes(),
                media_type="image/jpeg",
                headers={"X-Detections": str(len(result.detections))},
            )

        height, width = image.shape[:2]
        return DetectResponse(
            count=len(result.detections),
            counts=result.counts,
            detections=[DetectionOut(**d) for d in result.detections],
            latency_ms=round(result.latency_ms, 2),
            image_width=width,
            image_height=height,
            model=Path(s.model_path).name,
            tiled=result.tiled,
            filter=result.filter_name,
            incidents_logged=len(result.new_incidents),
            rejected=[
                RejectedOut(box=d["box"], confidence=round(d["confidence"], 4)) for d in result.rejected
            ],
        )

    @app.post("/v1/stream/reset", dependencies=auth, tags=["detection"])
    def reset_stream(p: Pipeline = Depends(get_pipeline)) -> dict:
        """Forget track IDs before a new video stream, so its people are logged afresh."""
        with stream_lock:
            p.reset()
        return {"status": "reset"}

    # ------------------------------------------------------------------ incidents
    # Fixed paths are declared before /v1/incidents/{incident_id}.

    @app.get("/v1/incidents", dependencies=auth, tags=["incidents"], response_model=list[IncidentOut])
    def list_incidents(
        request: Request,
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        level: TriageLevel | None = None,
        sector: str | None = None,
        since: str | None = Query(None, description="ISO-8601 timestamp, e.g. 2026-12-11T00:00:00"),
        p: Pipeline = Depends(get_pipeline),
    ):
        rows = store(p).list(
            limit=limit, offset=offset, level=level.value if level else None, sector=sector, since=since
        )
        return [incident_out(r, request) for r in rows]

    @app.get("/v1/incidents/summary", dependencies=auth, tags=["incidents"], response_model=IncidentSummary)
    def incident_summary(p: Pipeline = Depends(get_pipeline)):
        return IncidentSummary(**store(p).summary())

    @app.get("/v1/incidents/export.csv", dependencies=auth, tags=["incidents"])
    def export_csv(p: Pipeline = Depends(get_pipeline)):
        return Response(
            content=store(p).to_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="resq_incidents.csv"'},
        )

    @app.post("/v1/incidents/clear", dependencies=auth, tags=["incidents"], response_model=ClearanceOut)
    def clear_incidents(body: ClearRequest, p: Pipeline = Depends(get_pipeline)):
        """Empty the incident log. Rows are archived as CSV on the server first; snapshot
        files are deleted; the clearance is recorded and listed by /v1/incidents/clearances."""
        result = store(p).clear_all(body.reason.strip())
        if p.logger is not None:
            p.logger.reset()
        return ClearanceOut(**result)

    @app.get(
        "/v1/incidents/clearances", dependencies=auth, tags=["incidents"], response_model=list[ClearanceOut]
    )
    def list_clearances(limit: int = Query(20, ge=1, le=200), p: Pipeline = Depends(get_pipeline)):
        return [ClearanceOut(**c) for c in store(p).clearances(limit)]

    @app.get("/v1/incidents/{incident_id}", dependencies=auth, tags=["incidents"], response_model=IncidentOut)
    def get_incident(incident_id: int, request: Request, p: Pipeline = Depends(get_pipeline)):
        incident = store(p).get(incident_id)
        if incident is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        return incident_out(incident, request)

    @app.get("/v1/incidents/{incident_id}/snapshot", dependencies=auth, tags=["incidents"])
    def incident_snapshot(incident_id: int, p: Pipeline = Depends(get_pipeline)):
        st = store(p)
        incident = st.get(incident_id)
        path = st.snapshot_path(incident["snapshot"]) if incident else None
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(path, media_type="image/jpeg")

    return app


app = create_app()
