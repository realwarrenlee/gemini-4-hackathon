"""FastAPI application and single-container Cloud Run entrypoint for DeadZone."""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.config import get_auth_status, is_gemini_configured
from backend.gemini_audio import process_voice_command
from backend.gemini_vision import VisionRateLimitError, vectorize_floorplan_image
from backend.managed_agent import stream_optimize_floorplan
from backend.presets import get_preset, get_preset_summaries
from backend.rf_engine import simulate_floorplan
from backend.schemas import (
    FloorplanGeometry,
    OptimizeRequest,
    PresetSummary,
    SampleFloorplanInfo,
    SimulateRequest,
    SimulationResponse,
    VoiceCommandRequest,
    VoiceCommandResponse,
)

logger = logging.getLogger("deadzone.api")

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "sample_floorplans"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _humanize_sample_label(filename: str) -> str:
    """Convert sample filename like 'hdb_4room_kim_keat_crest.jpg' to a clean UI label."""
    stem = Path(filename).stem
    tokens = [t for t in re.split(r"[_\-\s]+", stem) if t]
    formatted: list[str] = []
    for token in tokens:
        lower = token.lower()
        if lower in {"hdb", "bto", "sg"}:
            formatted.append(lower.upper())
        elif re.fullmatch(r"\d+room", lower):
            formatted.append(f"{lower[:-4]}-Room")
        else:
            formatted.append(token.capitalize())
    return " ".join(formatted) if formatted else filename


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    auth = get_auth_status()
    logger.info(
        "DeadZone API starting | gemini_configured=%s auth_mode=%s models=%s frontend_dist=%s",
        auth["configured"],
        auth["mode"],
        auth["models"],
        FRONTEND_DIST_DIR.is_dir(),
    )
    yield


app = FastAPI(
    title="DeadZone RF Studio API",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:8089",
        "http://127.0.0.1:8089",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    """Return service health, Gemini configuration state, and active model names."""
    auth_status = get_auth_status()
    return {
        "status": "ok",
        "gemini_configured": is_gemini_configured(),
        "auth_mode": auth_status["mode"],
        "models": auth_status["models"],
    }


@app.get("/api/presets", response_model=list[PresetSummary])
async def list_presets() -> list[PresetSummary]:
    """List built-in architectural floorplan presets."""
    return get_preset_summaries()


@app.get("/api/presets/{preset_id}", response_model=FloorplanGeometry)
async def fetch_preset(preset_id: str) -> FloorplanGeometry:
    """Return full FloorplanGeometry for a built-in preset."""
    try:
        return get_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/samples", response_model=list[SampleFloorplanInfo])
async def list_samples() -> list[SampleFloorplanInfo]:
    """Dynamically list sample floorplan images in sample_floorplans/."""
    if not SAMPLE_DIR.is_dir():
        return []
    samples: list[SampleFloorplanInfo] = []
    for entry in sorted(SAMPLE_DIR.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
            samples.append(
                SampleFloorplanInfo(
                    filename=entry.name,
                    label=_humanize_sample_label(entry.name),
                    url=f"/sample_floorplans/{entry.name}",
                )
            )
    return samples


@app.post("/api/simulate", response_model=SimulationResponse)
async def run_simulation(req: SimulateRequest) -> SimulationResponse:
    """Run deterministic multi-wall RF propagation & 5-gate verification."""
    return await asyncio.to_thread(
        simulate_floorplan,
        req.floorplan,
        req.nodes,
        req.band_ghz,
        req.grid_width,
        req.grid_height,
    )


@app.post("/api/vision/vectorize", response_model=FloorplanGeometry)
async def vectorize_floorplan(
    file: UploadFile | None = File(default=None),
    sample_filename: str | None = Form(default=None),
) -> FloorplanGeometry:
    """Vectorize an uploaded or sample floorplan image into RF FloorplanGeometry."""
    image_bytes: bytes
    mime_type: str
    filename: str
    underlay_url: str

    if file is not None:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded floorplan image is empty.")
        filename = Path(file.filename or "floorplan.jpg").name
        guessed_mime, _ = mimetypes.guess_type(filename)
        mime_type = file.content_type or guessed_mime or "image/jpeg"
        b64_data = base64.b64encode(image_bytes).decode("ascii")
        underlay_url = f"data:{mime_type};base64,{b64_data}"
    elif sample_filename:
        clean_name = sample_filename.strip()
        if (
            not clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or Path(clean_name).name != clean_name
        ):
            raise HTTPException(status_code=400, detail="Invalid sample_filename.")

        sample_root = SAMPLE_DIR.resolve()
        candidate = (SAMPLE_DIR / clean_name).resolve()
        if sample_root not in candidate.parents or not candidate.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Sample floorplan '{clean_name}' not found.",
            )
        if candidate.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported sample image format.")

        image_bytes = await asyncio.to_thread(candidate.read_bytes)
        filename = candidate.name
        guessed_mime, _ = mimetypes.guess_type(filename)
        mime_type = guessed_mime or "image/jpeg"
        underlay_url = f"/sample_floorplans/{candidate.name}"
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either a 'file' upload or a 'sample_filename'.",
        )

    try:
        return await vectorize_floorplan_image(
            image_bytes=image_bytes,
            mime_type=mime_type,
            filename=filename,
            underlay_url=underlay_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VisionRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/optimize/stream")
async def optimize_stream(req: OptimizeRequest) -> StreamingResponse:
    """Stream live Managed Agent / local fallback RF optimization steps over SSE."""

    async def _event_generator() -> AsyncGenerator[str, None]:
        async for event in stream_optimize_floorplan(req):
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/voice/command", response_model=VoiceCommandResponse)
async def voice_command(
    payload: str = Form(...),
    audio: UploadFile | None = File(default=None),
) -> VoiceCommandResponse:
    """Process a spoken audio or typed voice command via Gemini Audio dual-speed router."""
    try:
        req = VoiceCommandRequest.model_validate_json(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid voice payload: {exc}") from exc

    audio_bytes: bytes | None = None
    audio_mime: str | None = None
    if audio is not None:
        raw_bytes = await audio.read()
        if raw_bytes:
            audio_bytes = raw_bytes
            guessed_mime, _ = mimetypes.guess_type(audio.filename or "")
            audio_mime = audio.content_type or guessed_mime or "audio/webm"

    try:
        return await process_voice_command(req, audio_bytes=audio_bytes, audio_mime=audio_mime)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VisionRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Static mounts for sample floorplans and built Vite frontend assets
if SAMPLE_DIR.is_dir():
    app.mount(
        "/sample_floorplans",
        StaticFiles(directory=str(SAMPLE_DIR)),
        name="sample_floorplans",
    )

if FRONTEND_ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_ASSETS_DIR)),
        name="frontend_assets",
    )


@app.get("/", include_in_schema=False)
async def serve_spa_root() -> FileResponse:
    """Serve built frontend SPA index.html at root."""
    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend build not found. Run 'npm run build' inside frontend/.",
        )
    return FileResponse(index_file)


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa_fallback(full_path: str) -> FileResponse:
    """Serve static files from frontend/dist or fallback to index.html for SPA routes."""
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")

    if not FRONTEND_DIST_DIR.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Frontend build not found. Run 'npm run build' inside frontend/.",
        )

    dist_root = FRONTEND_DIST_DIR.resolve()
    candidate = (FRONTEND_DIST_DIR / full_path).resolve()
    if dist_root in candidate.parents and candidate.is_file():
        return FileResponse(candidate)

    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)
