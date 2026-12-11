"""REST API.

Run with ``resq serve`` or ``uvicorn resq_sense.api:app``. Interactive docs at /docs.
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response

from . import __version__
from .log import configure_logging
from .pipeline import Pipeline
from .schemas import (
    DetectionOut,
    DetectResponse,
    HealthOut,
    IncidentOut,
    IncidentSummary,
    TriageLevel,
)
from .settings import Settings, get_settings
from .vision_filters import AVAILABLE_FILTERS, FILTER_NORMAL, normalize_filter

log = logging.getLogger(__name__)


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
        "Priority labels are a box-shape heuristic, not medical triage.",
        lifespan=lifespan,
    )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if s.api_key and not secrets.compare_digest(x_api_key or "", s.api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")

    def get_pipeline(request: Request) -> Pipeline:
        return request.app.state.pipeline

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

    # ------------------------------------------------------------------ system

    @app.get("/health", response_model=HealthOut, tags=["system"])
    def health() -> HealthOut:
        return HealthOut(
            status="ok",
            version=__version__,
            model=Path(s.model_path).name,
            device=s.device,
            tracker=s.tracker,
            tiled=s.tiled,
            privacy=s.privacy,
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

        result = p.process(
            image,
            conf=conf,
            iou=iou,
            filter_name=filter_name,
            sector=sector,
            tiled=tiled,
            track=False,
            log=log_incidents,
        )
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
        )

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
