"""Gemini 4 Vision service for vectorizing uploaded floorplan images into RF geometry."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import re
from typing import Iterable

from google.genai import types
from pydantic import BaseModel, Field

from backend.config import (
    GEMINI_VISION_FALLBACK_MODEL,
    GEMINI_VISION_MODEL,
    get_genai_client,
    is_gemini_configured,
)
from backend.schemas import (
    DoorSegment,
    FloorplanConstraints,
    FloorplanGeometry,
    PriorityTarget,
    RoomPolygon,
    WallSegment,
)

logger = logging.getLogger("deadzone.vision")

_MAX_VISION_RETRIES = 4
_RETRY_BASE_DELAY_SECONDS = 1.5
_MAX_CACHE_ENTRIES = 32
_VISION_CACHE: dict[tuple[str, str], FloorplanGeometry] = {}


class VisionRateLimitError(RuntimeError):
    """Raised when Gemini Vision stays rate-limited (429 RESOURCE_EXHAUSTED) after retries."""


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _is_retryable_vision_error(exc: Exception) -> bool:
    if _is_rate_limit_error(exc):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {500, 503, 504}:
        return True
    msg = str(exc).upper()
    return any(token in msg for token in ("503", "UNAVAILABLE", "500", "INTERNAL", "504", "DEADLINE_EXCEEDED"))


class VisionPoint2D(BaseModel):
    """Gemini-compatible 2D coordinate point in meters."""

    x: float
    y: float


class VisionRoomPolygon(BaseModel):
    id: str
    name: str
    polygon: list[VisionPoint2D]
    is_forbidden_default: bool = False
    center: VisionPoint2D


class VisionFloorplanConstraints(BaseModel):
    fixed_ont: VisionPoint2D
    priority_targets: list[PriorityTarget] = Field(default_factory=list)
    forbidden_zones: list[str] = Field(default_factory=list)
    max_nodes: int = 3


class VisionFloorplanExtraction(BaseModel):
    """Gemini Structured Output schema converted into the public FloorplanGeometry contract."""

    id: str
    name: str
    width_m: float
    height_m: float
    walls: list[WallSegment]
    doors: list[DoorSegment]
    rooms: list[VisionRoomPolygon]
    constraints: VisionFloorplanConstraints


def _to_floorplan_geometry(extracted: VisionFloorplanExtraction) -> FloorplanGeometry:
    """Convert Gemini-compatible VisionFloorplanExtraction into FloorplanGeometry."""
    return FloorplanGeometry(
        id=extracted.id,
        name=extracted.name,
        width_m=extracted.width_m,
        height_m=extracted.height_m,
        walls=extracted.walls,
        doors=extracted.doors,
        rooms=[
            RoomPolygon(
                id=r.id,
                name=r.name,
                polygon=[(p.x, p.y) for p in r.polygon],
                is_forbidden_default=r.is_forbidden_default,
                center=(r.center.x, r.center.y),
            )
            for r in extracted.rooms
        ],
        constraints=FloorplanConstraints(
            fixed_ont=(extracted.constraints.fixed_ont.x, extracted.constraints.fixed_ont.y),
            priority_targets=extracted.constraints.priority_targets,
            forbidden_zones=extracted.constraints.forbidden_zones,
            max_nodes=extracted.constraints.max_nodes,
        ),
    )

VISION_SYSTEM_PROMPT = """You are an expert Singapore architectural and RF (Wi-Fi) floorplan vectorizer.
Given a floorplan image (HDB BTO/resale flat, condominium, house, or office layout), extract a clean,
topologically accurate 2D FloorplanGeometry JSON object for electromagnetic wave simulation.

CRITICAL COORDINATE & PHYSICS RULES:
1. Estimate realistic real-world physical dimensions width_m and height_m in meters
   (e.g., 4-Room HDB ~12.0m x 9.0m, 5-Room HDB ~14.0m x 9.5m, office ~22.0m x 14.0m).
2. All x and y coordinates MUST be in physical METERS within [0.0, width_m] and [0.0, height_m]:
   - x=0.0 is left edge, x=width_m is right edge
   - y=0.0 is top edge, y=height_m is bottom edge
3. Classify every wall segment material accurately from:
   - "reinforced_concrete_shelter": Singapore HDB Household Shelter / Bomb Shelter (thick dark/hatched enclosed box with blast door; thickness_m=0.28). ALWAYS identify this if present!
   - "structural_concrete": Exterior perimeter shear walls, structural columns/cores (thickness_m=0.20).
   - "brick": Solid masonry/brick interior partitions separating bedrooms/bathrooms/kitchen (thickness_m=0.15).
   - "drywall": Light gypsum partitions or closets (thickness_m=0.10).
   - "glass": Balcony sliding doors, exterior windows, glass meeting room walls (thickness_m=0.05).
4. Extract all interior doors as DoorSegment entries (is_open=true by default) with descriptive labels
   such as "Master Bedroom Door", "Study Door", "Bathroom Door", "Shelter Blast Door".
5. Extract all major rooms as RoomPolygon entries with counter-clockwise polygon vertices (at least 4 points of {"x": ..., "y": ...}),
   room center {"x": ..., "y": ...}, and is_forbidden_default=true for Household Shelter / Bomb Shelter, Bathrooms/WC,
   and Kitchen/Service Yard wet zones.
6. Set constraints:
   - fixed_ont: realistic fibre ONT termination point {"x": ..., "y": ...} near the Living Room TV console or main entrance.
   - priority_targets: 2 to 4 key work/sleep points (e.g., Master Bedroom Bed/Desk, Study Desk, Living Room)
     with min_rssi_dbm=-62.0 and realistic usage ("4K Zoom", "Gaming", "Streaming").
   - forbidden_zones: list of room names where mesh nodes should NOT be placed (Shelter, Baths, Wet Kitchen).
   - max_nodes: 3.
7. Ensure every wall, door, room, and target has a unique short string id (e.g. "w1", "d1", "r1", "t1").
"""


def _slugify_filename(filename: str) -> str:
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem.strip().lower()).strip("-")
    return f"upload-{slug}" if slug else "upload-floorplan"


def _clamp(value: float, hi: float) -> float:
    return max(0.0, min(hi, float(value)))


def _detect_meter_factors(
    xs: Iterable[float], ys: Iterable[float], width_m: float, height_m: float
) -> tuple[float, float]:
    """Return (fx, fy) multipliers that map raw coordinates into [0, width_m] x [0, height_m]."""
    vals = [abs(v) for v in xs] + [abs(v) for v in ys]
    if not vals:
        return 1.0, 1.0
    max_val = max(vals)
    # Model returned normalized [0, 1] coordinates -> scale up to meters
    if max_val <= 1.05:
        return width_m, height_m
    # Model returned meter-space coordinates -> keep 1:1
    if max_val <= max(width_m, height_m) * 1.15:
        return 1.0, 1.0
    # Model returned 0..1000 bounding-box space -> map to meters
    if max_val <= 1000.5:
        return width_m / 1000.0, height_m / 1000.0
    # Arbitrary pixel space -> normalize by max_x / max_y
    max_x = max((abs(v) for v in xs), default=1.0) or 1.0
    max_y = max((abs(v) for v in ys), default=1.0) or 1.0
    return width_m / max_x, height_m / max_y


def _normalize_geometry(
    geom: FloorplanGeometry,
    filename: str,
    underlay_url: str | None,
) -> FloorplanGeometry:
    """Validate and convert extracted geometry into valid meter coordinates [0, width_m] x [0, height_m]."""
    width_m = round(max(3.0, min(100.0, float(geom.width_m or 12.0))), 2)
    height_m = round(max(3.0, min(100.0, float(geom.height_m or 9.0))), 2)

    all_x: list[float] = []
    all_y: list[float] = []
    for w in geom.walls:
        all_x.extend([w.x1, w.x2])
        all_y.extend([w.y1, w.y2])
    for d in geom.doors:
        all_x.extend([d.x1, d.x2])
        all_y.extend([d.y1, d.y2])
    for r in geom.rooms:
        all_x.append(r.center[0])
        all_y.append(r.center[1])
        for px, py in r.polygon:
            all_x.append(px)
            all_y.append(py)
    all_x.append(geom.constraints.fixed_ont[0])
    all_y.append(geom.constraints.fixed_ont[1])
    for t in geom.constraints.priority_targets:
        all_x.append(t.x)
        all_y.append(t.y)

    fx, fy = _detect_meter_factors(all_x, all_y, width_m, height_m)

    def nx(v: float) -> float:
        return round(_clamp(v * fx, width_m), 3)

    def ny(v: float) -> float:
        return round(_clamp(v * fy, height_m), 3)

    walls = [
        WallSegment(
            id=w.id or f"w{idx + 1}",
            x1=nx(w.x1),
            y1=ny(w.y1),
            x2=nx(w.x2),
            y2=ny(w.y2),
            material=w.material,
            thickness_m=max(0.03, min(0.6, float(w.thickness_m or 0.15))),
        )
        for idx, w in enumerate(geom.walls)
    ]

    if not walls:
        raise ValueError("Vision extraction returned zero wall segments.")

    doors = [
        DoorSegment(
            id=d.id or f"d{idx + 1}",
            x1=nx(d.x1),
            y1=ny(d.y1),
            x2=nx(d.x2),
            y2=ny(d.y2),
            is_open=bool(d.is_open),
            label=d.label or f"Door {idx + 1}",
        )
        for idx, d in enumerate(geom.doors)
    ]

    rooms: list[RoomPolygon] = []
    for idx, r in enumerate(geom.rooms):
        poly = [(nx(px), ny(py)) for px, py in r.polygon]
        if len(poly) < 3:
            cx, cy = nx(r.center[0]), ny(r.center[1])
            dx, dy = width_m * 0.08, height_m * 0.08
            poly = [
                (round(_clamp(cx - dx, width_m), 3), round(_clamp(cy - dy, height_m), 3)),
                (round(_clamp(cx + dx, width_m), 3), round(_clamp(cy - dy, height_m), 3)),
                (round(_clamp(cx + dx, width_m), 3), round(_clamp(cy + dy, height_m), 3)),
                (round(_clamp(cx - dx, width_m), 3), round(_clamp(cy + dy, height_m), 3)),
            ]
        cx = nx(r.center[0]) if r.center else round(sum(p[0] for p in poly) / len(poly), 4)
        cy = ny(r.center[1]) if r.center else round(sum(p[1] for p in poly) / len(poly), 4)
        rooms.append(
            RoomPolygon(
                id=r.id or f"r{idx + 1}",
                name=r.name or f"Room {idx + 1}",
                polygon=poly,
                is_forbidden_default=bool(r.is_forbidden_default),
                center=(cx, cy),
            )
        )

    if not rooms:
        raise ValueError("Vision extraction returned zero room polygons.")

    targets = [
        PriorityTarget(
            id=t.id or f"t{idx + 1}",
            room_name=t.room_name or f"Target {idx + 1}",
            x=nx(t.x),
            y=ny(t.y),
            min_rssi_dbm=float(t.min_rssi_dbm or -62.0),
            usage=t.usage or "Video Call",
        )
        for idx, t in enumerate(geom.constraints.priority_targets)
    ]

    if not targets:
        habitable = [r for r in rooms if not r.is_forbidden_default] or rooms
        targets = [
            PriorityTarget(
                id=f"t{idx + 1}",
                room_name=r.name,
                x=r.center[0],
                y=r.center[1],
                min_rssi_dbm=-62.0,
                usage="Video Call",
            )
            for idx, r in enumerate(habitable[:2])
        ]

    forbidden_zones = list(geom.constraints.forbidden_zones)
    if not forbidden_zones:
        forbidden_zones = [r.name for r in rooms if r.is_forbidden_default]

    constraints = FloorplanConstraints(
        fixed_ont=(nx(geom.constraints.fixed_ont[0]), ny(geom.constraints.fixed_ont[1])),
        priority_targets=targets,
        forbidden_zones=forbidden_zones,
        max_nodes=max(1, min(5, int(geom.constraints.max_nodes or 3))),
    )

    return FloorplanGeometry(
        id=geom.id.strip() if geom.id and geom.id.strip() else _slugify_filename(filename),
        name=geom.name.strip() if geom.name and geom.name.strip() else filename,
        width_m=round(width_m, 2),
        height_m=round(height_m, 2),
        walls=walls,
        doors=doors,
        rooms=rooms,
        constraints=constraints,
        underlay_image_url=underlay_url,
    )


async def vectorize_floorplan_image(
    image_bytes: bytes,
    mime_type: str,
    filename: str,
    underlay_url: str | None = None,
) -> FloorplanGeometry:
    """Vectorize a floorplan image into a validated FloorplanGeometry using Gemini 4 Vision."""
    if not image_bytes:
        raise ValueError("Uploaded floorplan image is empty.")

    cache_key = (hashlib.sha256(image_bytes).hexdigest(), GEMINI_VISION_MODEL)
    cached = _VISION_CACHE.get(cache_key)
    if cached is not None:
        return cached.model_copy(deep=True, update={"underlay_image_url": underlay_url})

    if not is_gemini_configured():
        raise RuntimeError(
            "Gemini credentials are not configured. Set GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT "
            "to enable live Gemini 4 floorplan vectorization."
        )

    client = get_genai_client()
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type or "image/jpeg",
    )
    user_prompt = (
        f"Vectorize the uploaded floorplan image '{filename}' into FloorplanGeometry JSON. "
        "Pay special attention to any thick reinforced concrete HDB Household Shelter / Bomb Shelter "
        "walls, structural walls, doors, and realistic fibre ONT + bedroom/study priority targets."
    )

    def _call_vision(model_name: str) -> object:
        return client.models.generate_content(
            model=model_name,
            contents=[user_prompt, image_part],
            config=types.GenerateContentConfig(
                system_instruction=VISION_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=VisionFloorplanExtraction,
                temperature=0.1,
            ),
        )

    response: object | None = None
    last_exc: Exception | None = None
    active_model = GEMINI_VISION_MODEL
    switched_to_fallback = False
    for attempt in range(1, _MAX_VISION_RETRIES + 1):
        try:
            response = await asyncio.to_thread(_call_vision, active_model)
            break
        except Exception as exc:
            last_exc = exc
            if attempt < _MAX_VISION_RETRIES and _is_retryable_vision_error(exc):
                if (
                    _is_rate_limit_error(exc)
                    and not switched_to_fallback
                    and GEMINI_VISION_FALLBACK_MODEL
                    and GEMINI_VISION_FALLBACK_MODEL != active_model
                ):
                    logger.warning(
                        "Gemini Vision model '%s' rate-limited for '%s' (attempt %d/%d); "
                        "falling back immediately to '%s'",
                        active_model,
                        filename,
                        attempt,
                        _MAX_VISION_RETRIES,
                        GEMINI_VISION_FALLBACK_MODEL,
                    )
                    active_model = GEMINI_VISION_FALLBACK_MODEL
                    switched_to_fallback = True
                    continue

                delay = _RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                if delay > 0:
                    delay += random.uniform(0.0, delay * 0.25)
                logger.warning(
                    "Gemini Vision transient error on '%s' for '%s' (attempt %d/%d): %s; retrying in %.2fs",
                    active_model,
                    filename,
                    attempt,
                    _MAX_VISION_RETRIES,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            break

    if response is None:
        assert last_exc is not None
        if _is_rate_limit_error(last_exc):
            raise VisionRateLimitError(
                f"Gemini Vision is temporarily rate-limited (429 RESOURCE_EXHAUSTED) for '{filename}' "
                f"after {_MAX_VISION_RETRIES} attempts. Please wait a few seconds and try again."
            ) from last_exc
        raise RuntimeError(f"Gemini Vision API call failed for '{filename}': {last_exc}") from last_exc

    parsed = getattr(response, "parsed", None)
    try:
        if isinstance(parsed, VisionFloorplanExtraction):
            raw_geom = _to_floorplan_geometry(parsed)
        elif isinstance(parsed, FloorplanGeometry):
            raw_geom = parsed
        elif parsed is not None:
            raw_geom = _to_floorplan_geometry(VisionFloorplanExtraction.model_validate(parsed))
        else:
            raw_text = getattr(response, "text", None) or ""
            if not raw_text.strip():
                raise ValueError("Gemini Vision returned an empty response.")
            raw_geom = _to_floorplan_geometry(VisionFloorplanExtraction.model_validate_json(raw_text))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse FloorplanGeometry from Gemini Vision output: {exc}") from exc

    normalized = _normalize_geometry(raw_geom, filename=filename, underlay_url=underlay_url)
    if len(_VISION_CACHE) >= _MAX_CACHE_ENTRIES:
        _VISION_CACHE.pop(next(iter(_VISION_CACHE)))
    _VISION_CACHE[cache_key] = normalized.model_copy(deep=True)
    return normalized
