"""FastAPI application for First Hour Agentic AI Disaster Assessment & Emergency Response."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from backend.ai_agents import FirstHourEngine, TIMESTEP_LABELS
from backend.geo_engine import export_detections_csv, export_detections_geojson
from backend.models import (
    AnalyzeResponse,
    BriefingQueryRequest,
    BriefingResponse,
    CommanderDecisionRequest,
    DecisionResponse,
    GNSSTelemetry,
    MAX_UPLOAD_BYTES,
    RoadToggleRequest,
    RoadToggleResponse,
    ScenarioName,
    SystemStateResponse,
    sanitize_upload_filename,
    validate_safe_identifier,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="First Hour — Agentic AI Disaster Assessment & Emergency Response",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url=None,
)

_engine_lock = threading.RLock()
_engine = FirstHourEngine()


# ---------------------------------------------------------------------------
# Security-Hardened Error Handlers (Zero Stack-Trace Leakage)
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    safe_errors = [
        {"field": ".".join(str(p) for p in err.get("loc", [])), "message": str(err.get("msg", "Invalid input"))}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": "Validation failed", "errors": safe_errors})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal processing error occurred."},
    )


# ---------------------------------------------------------------------------
# Frontend Static Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/styles.css", include_in_schema=False)
def serve_styles() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css; charset=utf-8")


@app.get("/app.js", include_in_schema=False)
def serve_app_js() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript; charset=utf-8")


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "first-hour"}


# ---------------------------------------------------------------------------
# Core API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/state", response_model=SystemStateResponse)
def get_state(
    timestep: Optional[str] = Query(default=None, description="Optional timestep: Before, T+15m, T+30m, T+60m"),
) -> SystemStateResponse:
    if timestep is not None and timestep not in TIMESTEP_LABELS:
        raise HTTPException(status_code=422, detail="Invalid timestep; expected Before, T+15m, T+30m, or T+60m.")
    with _engine_lock:
        return _engine.get_state(timestep=timestep)


@app.post("/api/scenario/{name}", response_model=SystemStateResponse)
def switch_scenario(name: ScenarioName) -> SystemStateResponse:
    with _engine_lock:
        try:
            return _engine.load_scenario(name)
        except KeyError:
            raise HTTPException(status_code=404, detail="Requested disaster scenario was not found.")


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_uav_upload(
    file: UploadFile = File(...),
    lat: Optional[float] = Form(default=None),
    lon: Optional[float] = Form(default=None),
    altitude_m: Optional[float] = Form(default=None),
    yaw_deg: Optional[float] = Form(default=None),
    pitch_deg: Optional[float] = Form(default=None),
    roll_deg: Optional[float] = Form(default=None),
    focal_length_px: Optional[float] = Form(default=None),
) -> AnalyzeResponse:
    try:
        safe_name = sanitize_upload_filename(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Strict bounded read (10 MB + 1 byte sentinel to reject oversized files immediately)
    chunks = []
    total_read = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds the 10 MB maximum size limit.")
        chunks.append(chunk)
    image_bytes = b"".join(chunks)

    if len(image_bytes) < 16:
        raise HTTPException(status_code=400, detail="Uploaded file is empty or too small to be a valid image.")

    # Verify magic bytes, dimensions, and image integrity via Pillow without trusting filename alone
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = (img.format or "").upper()
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > 40_000_000:
                raise HTTPException(status_code=400, detail="Image dimensions exceed safe processing bounds.")
            img.verify()
        if img_format not in ("JPEG", "PNG"):
            raise HTTPException(status_code=400, detail="Invalid image payload; only JPEG and PNG images are accepted.")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Corrupted or unsupported image payload.")

    # Validate GNSS telemetry overrides against strict Pydantic v2 bounds
    with _engine_lock:
        base_tel = _engine._scenarios[_engine.scenario_id]["telemetry"]
        tel_updates = {}
        if lat is not None:
            tel_updates["lat"] = lat
        if lon is not None:
            tel_updates["lon"] = lon
        if altitude_m is not None:
            tel_updates["altitude_m"] = altitude_m
        if yaw_deg is not None:
            tel_updates["yaw_deg"] = yaw_deg
        if pitch_deg is not None:
            tel_updates["pitch_deg"] = pitch_deg
        if roll_deg is not None:
            tel_updates["roll_deg"] = roll_deg
        if focal_length_px is not None:
            tel_updates["focal_length_px"] = focal_length_px

        try:
            telemetry = GNSSTelemetry(**{**base_tel.model_dump(), **tel_updates})
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid GNSS telemetry parameters: {exc.errors()[0]['msg']}")

        classification, updated_state = _engine.analyze_uploaded_frame(
            image_bytes=image_bytes,
            filename=safe_name,
            telemetry=telemetry,
        )
        return AnalyzeResponse(
            filename=safe_name,
            classification=classification,
            state=updated_state,
        )


@app.post("/api/roads/{edge_id}/toggle", response_model=RoadToggleResponse)
def toggle_road_block(
    edge_id: str,
    payload: Optional[RoadToggleRequest] = Body(default=None),
) -> RoadToggleResponse:
    try:
        safe_edge_id = validate_safe_identifier(edge_id, "edge_id")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    with _engine_lock:
        try:
            edge, snap, entry = _engine.toggle_road(
                safe_edge_id,
                blocked=payload.blocked if payload else None,
                reason=payload.reason if payload else None,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Road segment not found.")
        return RoadToggleResponse(
            edge=edge,
            road_edges=list(_engine.road_network.edges.values()),
            routes=snap.routes,
            dispatches=snap.dispatches,
            case_files=snap.case_files,
            debate_entry=entry,
        )


@app.post("/api/decisions/{challenge_id}", response_model=DecisionResponse)
def submit_commander_decision(
    challenge_id: str,
    decision: CommanderDecisionRequest,
) -> DecisionResponse:
    try:
        safe_challenge_id = validate_safe_identifier(challenge_id, "challenge_id")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    with _engine_lock:
        try:
            updated_chg, snap, entry = _engine.apply_commander_decision(safe_challenge_id, decision)
        except KeyError:
            raise HTTPException(status_code=404, detail="Challenge item not found in active scenario step.")
        return DecisionResponse(
            challenge=updated_chg,
            dispatches=snap.dispatches,
            case_files=snap.case_files,
            debate_entry=entry,
        )


@app.post("/api/briefing", response_model=BriefingResponse)
def commander_briefing(request: BriefingQueryRequest) -> BriefingResponse:
    with _engine_lock:
        result = _engine.answer_briefing(request)
        return BriefingResponse(**result)


@app.get("/api/export/geojson")
def export_geojson() -> Response:
    with _engine_lock:
        state = _engine.get_state()
        geojson_str = export_detections_geojson(state.snapshot.detections)
    return Response(
        content=geojson_str,
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="first_hour_detections.geojson"'},
    )


@app.get("/api/export/csv")
def export_csv() -> Response:
    with _engine_lock:
        state = _engine.get_state()
        csv_str = export_detections_csv(state.snapshot.detections)
    return Response(
        content=csv_str,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="first_hour_detections.csv"'},
    )
