"""Gemini 4 Audio (native audio + text fallback) dual-speed router and Gemini TTS synthesizer."""

from __future__ import annotations

import asyncio
import base64
import logging
import random
import re
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.config import (
    GEMINI_AUDIO_FALLBACK_MODEL,
    GEMINI_AUDIO_MODEL,
    GEMINI_TTS_MODEL,
    get_genai_client,
    is_gemini_configured,
)
from backend.gemini_vision import (
    VisionRateLimitError,
    _is_rate_limit_error,
    _is_retryable_vision_error,
)

logger = logging.getLogger("deadzone.audio")
_MAX_AUDIO_RETRIES = 3
_AUDIO_RETRY_BASE_DELAY_SECONDS = 1.0
from backend.schemas import (
    FloorplanConstraints,
    FloorplanGeometry,
    PriorityTarget,
    RouterNode,
    VoiceCommandRequest,
    VoiceCommandResponse,
)


class _DoorAction(BaseModel):
    door_id: str = Field(description="Exact door id from the floorplan, or 'ALL' for every door.")
    is_open: bool = Field(description="True to open the door, False to close/shut it.")


class _VoiceIntent(BaseModel):
    transcript: str = Field(description="Clean English transcription of the user's spoken or typed command (understand Singlish naturally).")
    route: Literal["instant_tweak", "reoptimize", "query"] = Field(
        description=(
            "'instant_tweak' for switching Wi-Fi band (2.4/5/6 GHz), opening/closing doors, or moving the router; "
            "'reoptimize' for adding priority rooms, forbidding rooms (e.g. 'don't put router in kitchen'), "
            "or explicitly asking to optimize/fix dead zones; "
            "'query' for asking about current coverage, signal strength, dead zones, or Mbps."
        )
    )
    band_ghz: float | None = Field(default=None, description="Target Wi-Fi band in GHz if requested: 2.4, 5.0, or 6.0.")
    door_actions: list[_DoorAction] = Field(default_factory=list)
    move_ont_room: str | None = Field(default=None, description="Room name if user asks to move the Wi-Fi router.")
    add_priority_rooms: list[str] = Field(default_factory=list, description="Room names to prioritize for Zoom/gaming/high speed.")
    add_forbidden_rooms: list[str] = Field(default_factory=list, description="Room names where the Wi-Fi router must NOT be placed.")
    remove_forbidden_rooms: list[str] = Field(default_factory=list)
    max_nodes: int | None = Field(default=None, description="Unused in single-router mode.")
    spoken_answer_hint: str = Field(default="", description="Optional short 1-sentence tone/context hint.")


VOICE_SYSTEM_PROMPT = """You are DeadZone's RF voice command interpreter for Singapore homes and offices (single Wi-Fi router setup).
Understand natural English and Singlish (e.g. "lah", "leh", "can anot", "bomb shelter", "close the master door", "don't put in kitchen", "switch to 6 gigahertz Wi-Fi 7").

Classify the user's request into exactly ONE route:
1. "instant_tweak": Immediate physical/radio toggle without full re-optimization:
   - Switching frequency band (2.4 GHz, 5 GHz, 6 GHz / Wi-Fi 7)
   - Opening or closing specific doors or all doors
   - Moving the Wi-Fi router to a named room
2. "reoptimize": Spatial constraint change or optimization request requiring the Managed Agent:
   - Adding a priority room/desk (e.g. "I take Zoom calls in the Study and Master Bedroom")
   - Adding/removing a forbidden zone (e.g. "don't put the router in the kitchen or bathroom")
   - Explicit request to optimize router placement or fix dead zones
3. "query": Asking about current Wi-Fi coverage, dead zones, dBm, or Mbps.

Always match room names and door IDs against the provided floorplan context.
Return strictly valid JSON matching the _VoiceIntent schema.
"""


def _normalize_band(band: float | None) -> float | None:
    if band is None:
        return None
    if band < 3.5:
        return 2.4
    if band < 5.5:
        return 5.0
    return 6.0


def _match_room(floorplan: FloorplanGeometry, query: str) -> tuple[str, tuple[float, float]] | None:
    q = query.strip().lower()
    if not q:
        return None
    for room in floorplan.rooms:
        if room.name.lower() == q or room.id.lower() == q:
            return room.name, room.center
    for room in floorplan.rooms:
        if q in room.name.lower() or room.name.lower() in q:
            return room.name, room.center
    return None


def _local_parse_text_intent(text: str, floorplan: FloorplanGeometry) -> _VoiceIntent:
    """Lightweight deterministic fallback parser for text commands when Gemini is unconfigured."""
    low = text.lower()
    band: float | None = None
    if "2.4" in low:
        band = 2.4
    elif "6 ghz" in low or "6ghz" in low or "wi-fi 7" in low or "wifi 7" in low:
        band = 6.0
    elif "5 ghz" in low or "5ghz" in low:
        band = 5.0

    door_actions: list[_DoorAction] = []
    if "door" in low:
        want_open = any(w in low for w in ("open", "unlock")) and not any(
            w in low for w in ("close", "shut", "slam")
        )
        matched_any = False
        if "all door" in low or "every door" in low:
            door_actions.append(_DoorAction(door_id="ALL", is_open=want_open))
            matched_any = True
        else:
            for d in floorplan.doors:
                label_tokens = [tok for tok in re.split(r"\W+", d.label.lower()) if tok and tok != "door"]
                if d.id.lower() in low or (label_tokens and all(tok in low for tok in label_tokens)):
                    door_actions.append(_DoorAction(door_id=d.id, is_open=want_open))
                    matched_any = True
            if not matched_any:
                door_actions.append(_DoorAction(door_id="ALL", is_open=want_open))

    add_forbidden: list[str] = []
    add_priority: list[str] = []
    if any(p in low for p in ("don't put", "do not put", "avoid", "no repeater", "forbid", "ban")):
        for room in floorplan.rooms:
            if room.name.lower() in low:
                add_forbidden.append(room.name)
    if any(p in low for p in ("zoom", "gaming", "priority", "prioritize", "work from", "call in")):
        for room in floorplan.rooms:
            if room.name.lower() in low:
                add_priority.append(room.name)

    if add_forbidden or add_priority or any(p in low for p in ("optimiz", "re-optimiz", "fix dead", "add mesh", "place mesh")):
        route: Literal["instant_tweak", "reoptimize", "query"] = "reoptimize"
    elif band is not None or door_actions:
        route = "instant_tweak"
    else:
        route = "query"

    return _VoiceIntent(
        transcript=text.strip(),
        route=route,
        band_ghz=band,
        door_actions=door_actions,
        add_priority_rooms=add_priority,
        add_forbidden_rooms=add_forbidden,
    )


async def synthesize_speech_tts(text: str) -> tuple[str | None, str]:
    """Synthesize spoken WAV audio using gemini-3.8-flash-lite-tts. Gracefully degrades on error."""
    cleaned = (text or "").strip()
    if not cleaned or not is_gemini_configured():
        return None, "audio/wav"

    client = get_genai_client()

    def _call_tts() -> object:
        return client.models.generate_content(
            model=GEMINI_TTS_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=cleaned,
                            speech_metadata=types.SpeechMetadata(
                                style="clear, concise, and helpful RF engineering assistant"
                            ),
                        )
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                    )
                ),
            ),
        )

    try:
        response = await asyncio.to_thread(_call_tts)
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None, "audio/wav"
        parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                raw_bytes = inline_data.data
                if isinstance(raw_bytes, str):
                    b64 = raw_bytes
                else:
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                mime = getattr(inline_data, "mime_type", None) or "audio/wav"
                return b64, mime
    except Exception:
        return None, "audio/wav"

    return None, "audio/wav"


async def process_voice_command(
    req: VoiceCommandRequest,
    audio_bytes: bytes | None = None,
    audio_mime: str | None = None,
) -> VoiceCommandResponse:
    """Parse native audio or text command via Gemini 4 and execute dual-speed RF routing + TTS."""
    from backend.rf_engine import verify_layout

    if not audio_bytes and not (req.text and req.text.strip()):
        raise ValueError("Provide either an audio recording or a non-empty text command.")

    rooms_ctx = ", ".join(f"{r.name} (id={r.id})" for r in req.floorplan.rooms)
    doors_ctx = ", ".join(
        f"{d.label or d.id} (id={d.id}, currently={'open' if d.is_open else 'closed'})"
        for d in req.floorplan.doors
    )
    context_prompt = (
        f"Current Wi-Fi band: {req.band_ghz} GHz. Active nodes: {len(req.current_nodes)}.\n"
        f"Rooms: {rooms_ctx or 'None'}.\n"
        f"Doors: {doors_ctx or 'None'}.\n"
        f"Current forbidden zones: {', '.join(req.floorplan.constraints.forbidden_zones) or 'None'}.\n"
        "Transcribe the user's command and output the structured _VoiceIntent JSON."
    )

    intent: _VoiceIntent
    if is_gemini_configured():
        client = get_genai_client()
        contents: list[object] = [context_prompt]
        if audio_bytes:
            contents.append(
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=audio_mime or "audio/webm",
                )
            )
        else:
            contents.append(f"User text command: {req.text.strip()}")

        def _call_audio_intent(model_name: str) -> object:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=VOICE_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=_VoiceIntent,
                    temperature=0.1,
                ),
            )

        response: object | None = None
        last_exc: Exception | None = None
        active_model = GEMINI_AUDIO_MODEL
        switched_to_fallback = False
        for attempt in range(1, _MAX_AUDIO_RETRIES + 1):
            try:
                response = await asyncio.to_thread(_call_audio_intent, active_model)
                break
            except Exception as exc:
                last_exc = exc
                if attempt < _MAX_AUDIO_RETRIES and _is_retryable_vision_error(exc):
                    if (
                        _is_rate_limit_error(exc)
                        and not switched_to_fallback
                        and GEMINI_AUDIO_FALLBACK_MODEL
                        and GEMINI_AUDIO_FALLBACK_MODEL != active_model
                    ):
                        logger.warning(
                            "Gemini Audio model '%s' rate-limited (attempt %d/%d); "
                            "falling back immediately to '%s'",
                            active_model,
                            attempt,
                            _MAX_AUDIO_RETRIES,
                            GEMINI_AUDIO_FALLBACK_MODEL,
                        )
                        active_model = GEMINI_AUDIO_FALLBACK_MODEL
                        switched_to_fallback = True
                        continue

                    delay = _AUDIO_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                    if delay > 0:
                        delay += random.uniform(0.0, delay * 0.25)
                    await asyncio.sleep(delay)
                    continue
                break

        if response is not None:
            try:
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, _VoiceIntent):
                    intent = parsed
                elif parsed is not None:
                    intent = _VoiceIntent.model_validate(parsed)
                else:
                    intent = _VoiceIntent.model_validate_json(getattr(response, "text", "") or "{}")
            except Exception as exc:
                if req.text and req.text.strip():
                    intent = _local_parse_text_intent(req.text, req.floorplan)
                else:
                    raise RuntimeError(f"Gemini Audio command parsing failed: {exc}") from exc
        else:
            assert last_exc is not None
            if req.text and req.text.strip():
                intent = _local_parse_text_intent(req.text, req.floorplan)
            elif _is_rate_limit_error(last_exc):
                raise VisionRateLimitError(
                    f"Gemini Audio is temporarily rate-limited (429 RESOURCE_EXHAUSTED) "
                    f"after {_MAX_AUDIO_RETRIES} attempts. Please wait a few seconds and try again."
                ) from last_exc
            else:
                raise RuntimeError(f"Gemini Audio command parsing failed: {last_exc}") from last_exc
    else:
        if req.text and req.text.strip():
            intent = _local_parse_text_intent(req.text, req.floorplan)
        else:
            raise RuntimeError(
                "Gemini credentials are not configured. Set GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT "
                "for native audio transcription, or use text fallback."
            )

    transcript = intent.transcript.strip() or (req.text.strip() if req.text else "")

    updated_band: float | None = None
    toggled_doors: dict[str, bool] | None = None
    updated_constraints: FloorplanConstraints | None = None
    updated_nodes: list[RouterNode] | None = None

    if intent.route == "instant_tweak":
        floorplan = req.floorplan.model_copy(deep=True)
        nodes = [n.model_copy(deep=True) for n in req.current_nodes]
        active_band = _normalize_band(intent.band_ghz) or req.band_ghz
        changes: list[str] = []

        if _normalize_band(intent.band_ghz) is not None:
            updated_band = active_band
            for n in nodes:
                n.band_ghz = active_band
            changes.append(f"switched to {active_band:g} GHz")

        if intent.door_actions:
            toggled_doors = {}
            for action in intent.door_actions:
                if action.door_id.strip().upper() == "ALL":
                    for d in floorplan.doors:
                        d.is_open = action.is_open
                        toggled_doors[d.id] = action.is_open
                    changes.append("opened all doors" if action.is_open else "closed all doors")
                else:
                    q = action.door_id.strip().lower()
                    for d in floorplan.doors:
                        if d.id.lower() == q or q in d.label.lower():
                            d.is_open = action.is_open
                            toggled_doors[d.id] = action.is_open
                            state_word = "opened" if action.is_open else "closed"
                            changes.append(f"{state_word} {d.label or d.id}")

        if intent.move_ont_room:
            matched = _match_room(floorplan, intent.move_ont_room)
            if matched:
                room_name, center = matched
                floorplan.constraints.fixed_ont = center
                updated_constraints = floorplan.constraints
                for n in nodes:
                    if n.is_primary:
                        n.x, n.y = center
                        break
                updated_nodes = nodes[:1]
                changes.append(f"moved Wi-Fi router to {room_name}")

        if updated_band is not None and updated_nodes is None:
            updated_nodes = nodes

        scorecard, _backhaul, target_metrics = await asyncio.to_thread(
            verify_layout, floorplan, nodes, active_band
        )
        action_desc = ", ".join(changes) if changes else "applied instant tweak"
        worst_target = min(target_metrics, key=lambda t: t.rssi_dbm) if target_metrics else None
        if worst_target:
            summary_text = (
                f"Done — {action_desc}. Habitable coverage is now {scorecard.habitable_coverage_pct:.0f}% "
                f"with {worst_target.room_name} at {worst_target.rssi_dbm:.1f} dBm ({worst_target.est_mbps:.0f} Mbps)."
            )
        else:
            summary_text = (
                f"Done — {action_desc}. Habitable coverage is now {scorecard.habitable_coverage_pct:.0f}% "
                f"with {scorecard.dead_zone_pct:.0f}% dead zones."
            )

    elif intent.route == "reoptimize":
        constraints = req.floorplan.constraints.model_copy(deep=True)
        notes: list[str] = []

        for room_query in intent.add_priority_rooms:
            matched = _match_room(req.floorplan, room_query)
            if matched:
                room_name, center = matched
                if not any(t.room_name.lower() == room_name.lower() for t in constraints.priority_targets):
                    constraints.priority_targets.append(
                        PriorityTarget(
                            id=f"t-voice-{len(constraints.priority_targets) + 1}",
                            room_name=room_name,
                            x=center[0],
                            y=center[1],
                            min_rssi_dbm=-62.0,
                            usage="Priority Voice Target",
                        )
                    )
                    notes.append(f"prioritized {room_name}")

        for room_query in intent.add_forbidden_rooms:
            matched = _match_room(req.floorplan, room_query)
            zone_name = matched[0] if matched else room_query.strip()
            if zone_name and not any(z.lower() == zone_name.lower() for z in constraints.forbidden_zones):
                constraints.forbidden_zones.append(zone_name)
                notes.append(f"excluded {zone_name}")

        for room_query in intent.remove_forbidden_rooms:
            q = room_query.strip().lower()
            before_len = len(constraints.forbidden_zones)
            constraints.forbidden_zones = [
                z for z in constraints.forbidden_zones if q not in z.lower() and z.lower() not in q
            ]
            if len(constraints.forbidden_zones) < before_len:
                notes.append(f"allowed {room_query.strip()}")

        constraints.max_nodes = 1
        updated_constraints = constraints
        if notes:
            summary_text = (
                f"Updated constraints: {', '.join(notes)}. "
                "Re-running the optimizer to find the best Wi-Fi router spot."
            )
        else:
            summary_text = (
                "Constraints locked in. Re-running the optimizer to find the best Wi-Fi router spot."
            )

    else:  # query
        scorecard, _backhaul_links, target_metrics = await asyncio.to_thread(
            verify_layout, req.floorplan, req.current_nodes, req.band_ghz
        )
        worst_target = min(target_metrics, key=lambda t: t.rssi_dbm) if target_metrics else None
        status_phrase = "passing all 4 verification gates" if scorecard.all_passed else "currently failing RF gates"
        if worst_target:
            summary_text = (
                f"On {req.band_ghz:g} GHz, habitable coverage is {scorecard.habitable_coverage_pct:.0f}% "
                f"({status_phrase}), averaging {scorecard.avg_target_mbps:.0f} Mbps across priority rooms; "
                f"the weakest target is {worst_target.room_name} at {worst_target.rssi_dbm:.1f} dBm ({worst_target.est_mbps:.0f} Mbps)."
            )
        else:
            summary_text = (
                f"On {req.band_ghz:g} GHz, habitable coverage is {scorecard.habitable_coverage_pct:.0f}% "
                f"with {scorecard.dead_zone_pct:.0f}% dead zones ({status_phrase})."
            )

    tts_b64, tts_mime = await synthesize_speech_tts(summary_text)

    return VoiceCommandResponse(
        transcript=transcript,
        route=intent.route,
        summary_text=summary_text,
        updated_band_ghz=updated_band,
        toggled_doors=toggled_doors,
        updated_constraints=updated_constraints,
        updated_nodes=updated_nodes,
        tts_audio_base64=tts_b64,
        tts_mime_type=tts_mime,
    )
