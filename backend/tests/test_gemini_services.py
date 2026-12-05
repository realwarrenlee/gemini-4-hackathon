"""Unit tests for DeadZone Gemini 4 Vision, Managed Agent, Audio, and TTS services."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend import gemini_audio, gemini_vision, managed_agent
from backend.schemas import (
    BackhaulLink,
    DoorSegment,
    FloorplanConstraints,
    FloorplanGeometry,
    GateResult,
    OptimizeRequest,
    OptimizeStepEvent,
    PriorityTarget,
    RoomPolygon,
    RouterNode,
    TargetMetrics,
    VerificationScorecard,
    VoiceCommandRequest,
    WallSegment,
)


def _sample_floorplan() -> FloorplanGeometry:
    return FloorplanGeometry(
        id="hdb-4room-test",
        name="4-Room HDB BTO Test",
        width_m=12.0,
        height_m=9.0,
        walls=[
            WallSegment(id="w1", x1=0.0, y1=0.0, x2=12.0, y2=0.0, material="structural_concrete", thickness_m=0.2),
            WallSegment(id="w2", x1=4.8, y1=2.0, x2=7.2, y2=2.0, material="reinforced_concrete_shelter", thickness_m=0.3),
            WallSegment(id="w3", x1=8.2, y1=0.0, x2=8.2, y2=9.0, material="brick", thickness_m=0.14),
        ],
        doors=[
            DoorSegment(id="door-master", x1=8.2, y1=4.7, x2=8.2, y2=5.7, is_open=True, label="Master Bedroom Door"),
            DoorSegment(id="door-study", x1=8.2, y1=1.1, x2=8.2, y2=2.1, is_open=True, label="Study Door"),
        ],
        rooms=[
            RoomPolygon(
                id="r-living",
                name="Living Room",
                polygon=[(0.0, 0.0), (4.8, 0.0), (4.8, 6.2), (0.0, 6.2)],
                is_forbidden_default=False,
                center=(2.4, 3.1),
            ),
            RoomPolygon(
                id="r-kitchen",
                name="Kitchen",
                polygon=[(0.0, 6.2), (4.8, 6.2), (4.8, 9.0), (0.0, 9.0)],
                is_forbidden_default=False,
                center=(2.4, 7.6),
            ),
            RoomPolygon(
                id="r-shelter",
                name="Household Shelter",
                polygon=[(4.8, 2.0), (7.2, 2.0), (7.2, 5.6), (4.8, 5.6)],
                is_forbidden_default=True,
                center=(6.0, 3.8),
            ),
            RoomPolygon(
                id="r-study",
                name="Study",
                polygon=[(8.2, 0.0), (12.0, 0.0), (12.0, 4.4), (8.2, 4.4)],
                is_forbidden_default=False,
                center=(10.1, 2.2),
            ),
            RoomPolygon(
                id="r-master",
                name="Master Bedroom",
                polygon=[(8.2, 4.4), (12.0, 4.4), (12.0, 9.0), (8.2, 9.0)],
                is_forbidden_default=False,
                center=(10.1, 6.7),
            ),
        ],
        constraints=FloorplanConstraints(
            fixed_ont=(0.35, 3.6),
            priority_targets=[
                PriorityTarget(id="t1", room_name="Master Bedroom", x=10.4, y=7.0, min_rssi_dbm=-62.0, usage="4K Zoom"),
            ],
            forbidden_zones=["Household Shelter"],
            max_nodes=3,
        ),
    )


def _passing_scorecard() -> VerificationScorecard:
    return VerificationScorecard(
        all_passed=True,
        gates=[
            GateResult(gate_id=i, name=f"Gate {i}", passed=True, detail="OK", measured_value="PASS", threshold="PASS")
            for i in range(1, 6)
        ],
        habitable_coverage_pct=97.5,
        dead_zone_pct=0.0,
        avg_target_mbps=610.0,
        min_target_rssi_dbm=-56.2,
    )


def _sample_nodes() -> list[RouterNode]:
    return [
        RouterNode(id="ont-1", label="Primary ONT", x=0.35, y=3.6, is_primary=True, tx_power_dbm=20.0, band_ghz=5.0),
        RouterNode(id="mesh-1", label="Hallway Relay", x=7.4, y=1.7, is_primary=False, tx_power_dbm=20.0, band_ghz=5.0),
    ]


# ---------------------------------------------------------------------------
# 1. Gemini Vision Tests
# ---------------------------------------------------------------------------


def test_vectorize_floorplan_image_parses_and_scales_normalized_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model returns [0, 1] normalized coordinates via VisionFloorplanExtraction;
    # service should convert to FloorplanGeometry and scale to [0, width_m] x [0, height_m]
    pt = gemini_vision.VisionPoint2D
    raw_extracted = gemini_vision.VisionFloorplanExtraction(
        id="",
        name="HDB 4-Room Upload",
        width_m=12.0,
        height_m=9.0,
        walls=[
            WallSegment(id="w1", x1=0.4, y1=0.2, x2=0.6, y2=0.2, material="reinforced_concrete_shelter", thickness_m=0.28),
        ],
        doors=[
            DoorSegment(id="d1", x1=0.68, y1=0.5, x2=0.68, y2=0.6, is_open=True, label="Master Door"),
        ],
        rooms=[
            gemini_vision.VisionRoomPolygon(
                id="r1",
                name="Household Shelter",
                polygon=[pt(x=0.4, y=0.2), pt(x=0.6, y=0.2), pt(x=0.6, y=0.6), pt(x=0.4, y=0.6)],
                is_forbidden_default=True,
                center=pt(x=0.5, y=0.4),
            ),
            gemini_vision.VisionRoomPolygon(
                id="r2",
                name="Living Room",
                polygon=[pt(x=0.0, y=0.0), pt(x=0.4, y=0.0), pt(x=0.4, y=0.7), pt(x=0.0, y=0.7)],
                is_forbidden_default=False,
                center=pt(x=0.2, y=0.35),
            ),
        ],
        constraints=gemini_vision.VisionFloorplanConstraints(
            fixed_ont=pt(x=0.05, y=0.4),
            priority_targets=[],  # Should auto-synthesize from habitable room
            forbidden_zones=[],   # Should auto-populate from is_forbidden_default
            max_nodes=3,
        ),
    )

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        parsed=raw_extracted,
        text=raw_extracted.model_dump_json(),
    )

    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_vision, "get_genai_client", lambda: fake_client)

    result = asyncio.run(
        gemini_vision.vectorize_floorplan_image(
            image_bytes=b"\xff\xd8\xff\xe0fake-jpeg-bytes",
            mime_type="image/jpeg",
            filename="HDB_4Room_BTO.jpg",
            underlay_url="/sample_floorplans/HDB_4Room_BTO.jpg",
        )
    )

    assert isinstance(result, FloorplanGeometry)
    assert result.id == "upload-hdb-4room-bto"
    assert result.underlay_image_url == "/sample_floorplans/HDB_4Room_BTO.jpg"
    assert result.walls[0].material == "reinforced_concrete_shelter"
    # 0.4 * 12.0 = 4.8m, 0.2 * 9.0 = 1.8m
    assert result.walls[0].x1 == pytest.approx(4.8, abs=0.01)
    assert result.walls[0].y1 == pytest.approx(1.8, abs=0.01)
    assert result.rooms[0].center == (pytest.approx(6.0, abs=0.01), pytest.approx(3.6, abs=0.01))
    assert result.constraints.fixed_ont == (pytest.approx(0.6, abs=0.01), pytest.approx(3.6, abs=0.01))
    assert len(result.constraints.priority_targets) >= 1
    assert "Household Shelter" in result.constraints.forbidden_zones

    call_kwargs = fake_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == gemini_vision.GEMINI_VISION_MODEL
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert call_kwargs["config"].response_schema is gemini_vision.VisionFloorplanExtraction


def test_vision_extraction_schema_compatible_with_genai_sdk() -> None:
    """Regression test: VisionFloorplanExtraction must not emit JSON Schema prefixItems."""
    from google.genai import _transformers, types

    json_schema_str = json.dumps(gemini_vision.VisionFloorplanExtraction.model_json_schema())
    assert "prefixItems" not in json_schema_str

    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=gemini_vision.VisionFloorplanExtraction,
    )
    assert cfg.response_schema is gemini_vision.VisionFloorplanExtraction

    # Run the exact google-genai SDK Schema transformer used by client.models.generate_content
    sdk_schema = _transformers.t_schema(None, gemini_vision.VisionFloorplanExtraction)
    assert sdk_schema is not None
    assert "rooms" in (sdk_schema.properties or {})
    assert "constraints" in (sdk_schema.properties or {})


def test_vectorize_floorplan_image_errors_when_unconfigured_or_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    gemini_vision._VISION_CACHE.clear()
    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: False)
    with pytest.raises(RuntimeError, match="not configured"):
        asyncio.run(gemini_vision.vectorize_floorplan_image(b"abc", "image/png", "test.png"))

    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: True)
    with pytest.raises(ValueError, match="empty"):
        asyncio.run(gemini_vision.vectorize_floorplan_image(b"", "image/png", "test.png"))


def test_vectorize_floorplan_retries_429_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    gemini_vision._VISION_CACHE.clear()
    pt = gemini_vision.VisionPoint2D
    raw_extracted = gemini_vision.VisionFloorplanExtraction(
        id="kim-keat",
        name="HDB 4-Room Kim Keat Crest",
        width_m=12.0,
        height_m=9.0,
        walls=[
            WallSegment(id="w1", x1=0.0, y1=0.0, x2=12.0, y2=0.0, material="structural_concrete", thickness_m=0.2),
        ],
        doors=[],
        rooms=[
            gemini_vision.VisionRoomPolygon(
                id="r1",
                name="Living Room",
                polygon=[pt(x=0.0, y=0.0), pt(x=6.0, y=0.0), pt(x=6.0, y=5.0), pt(x=0.0, y=5.0)],
                is_forbidden_default=False,
                center=pt(x=3.0, y=2.5),
            ),
        ],
        constraints=gemini_vision.VisionFloorplanConstraints(
            fixed_ont=pt(x=0.5, y=2.5),
            priority_targets=[],
            forbidden_zones=[],
            max_nodes=3,
        ),
    )

    calls = {"count": 0}

    def _flaky_generate_content(**_kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED'}}")
        return SimpleNamespace(parsed=raw_extracted, text=raw_extracted.model_dump_json())

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _flaky_generate_content

    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_vision, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(gemini_vision, "_RETRY_BASE_DELAY_SECONDS", 0.0)

    img = b"\xff\xd8\xff\xe0kim-keat-bytes"
    first = asyncio.run(
        gemini_vision.vectorize_floorplan_image(img, "image/jpeg", "hdb_4room_kim_keat_crest.jpg", "/a.jpg")
    )
    second = asyncio.run(
        gemini_vision.vectorize_floorplan_image(img, "image/jpeg", "hdb_4room_kim_keat_crest.jpg", "/b.jpg")
    )

    assert calls["count"] == 3
    assert first.underlay_image_url == "/a.jpg"
    assert second.underlay_image_url == "/b.jpg"


def test_vectorize_floorplan_raises_rate_limit_error_when_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    gemini_vision._VISION_CACHE.clear()
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_vision, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(gemini_vision, "_RETRY_BASE_DELAY_SECONDS", 0.0)

    with pytest.raises(gemini_vision.VisionRateLimitError, match="429 RESOURCE_EXHAUSTED"):
        asyncio.run(
            gemini_vision.vectorize_floorplan_image(b"\xff\xd8exhausted", "image/jpeg", "plan.jpg")
        )
    assert fake_client.models.generate_content.call_count == gemini_vision._MAX_VISION_RETRIES


def test_vectorize_floorplan_falls_back_to_secondary_model_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    gemini_vision._VISION_CACHE.clear()
    pt = gemini_vision.VisionPoint2D
    raw_extracted = gemini_vision.VisionFloorplanExtraction(
        id="fallback-plan",
        name="Fallback Plan",
        width_m=10.0,
        height_m=8.0,
        walls=[
            WallSegment(id="w1", x1=0.0, y1=0.0, x2=10.0, y2=0.0, material="structural_concrete", thickness_m=0.2),
        ],
        doors=[],
        rooms=[
            gemini_vision.VisionRoomPolygon(
                id="r1",
                name="Living Room",
                polygon=[pt(x=0.0, y=0.0), pt(x=5.0, y=0.0), pt(x=5.0, y=4.0), pt(x=0.0, y=4.0)],
                is_forbidden_default=False,
                center=pt(x=2.5, y=2.0),
            ),
        ],
        constraints=gemini_vision.VisionFloorplanConstraints(
            fixed_ont=pt(x=1.0, y=2.0),
            priority_targets=[],
            forbidden_zones=[],
            max_nodes=1,
        ),
    )

    models_called: list[str] = []

    def _fallback_on_429(*, model, **_kwargs):
        models_called.append(model)
        if model == gemini_vision.GEMINI_VISION_MODEL:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(parsed=raw_extracted, text=raw_extracted.model_dump_json())

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fallback_on_429

    monkeypatch.setattr(gemini_vision, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_vision, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(gemini_vision, "_RETRY_BASE_DELAY_SECONDS", 0.0)

    result = asyncio.run(
        gemini_vision.vectorize_floorplan_image(b"\xff\xd8fallback-img", "image/jpeg", "plan.jpg")
    )
    assert result.id == "fallback-plan"
    assert models_called == [gemini_vision.GEMINI_VISION_MODEL, gemini_vision.GEMINI_VISION_FALLBACK_MODEL]


# ---------------------------------------------------------------------------
# 2. Managed Agent Streaming + Timeout Fallback Tests
# ---------------------------------------------------------------------------


def test_managed_agent_stream_success_and_local_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = _sample_nodes()
    final_json = json.dumps({"nodes": [n.model_dump() for n in nodes]})

    stream_events = [
        SimpleNamespace(event_type="interaction.created", interaction=SimpleNamespace(id="int-abc-123")),
        SimpleNamespace(event_type="step.start", step=SimpleNamespace(type="code_execution_call")),
        SimpleNamespace(event_type="step.start", step=SimpleNamespace(type="code_execution_result")),
        SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(type="text", text=f"All 5 gates passed!\n```json\n{final_json}\n```"),
        ),
        SimpleNamespace(event_type="interaction.completed", interaction_id="int-abc-123"),
    ]

    fake_client = MagicMock()
    fake_client.interactions.create.return_value = iter(stream_events)

    monkeypatch.setattr(managed_agent, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(managed_agent, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(managed_agent, "MANAGED_AGENT_TIMEOUT_SECONDS", 10)

    import backend.rf_engine as rf_engine

    monkeypatch.setattr(rf_engine, "get_compact_verifier_source", lambda: "def verify(): pass")
    monkeypatch.setattr(
        rf_engine,
        "verify_layout",
        lambda fp, ns, band: (_passing_scorecard(), [], []),
    )

    req = OptimizeRequest(
        floorplan=_sample_floorplan(),
        band_ghz=5.0,
        previous_interaction_id="prev-001",
        user_instruction="Avoid kitchen",
        use_managed_agent=True,
    )

    async def _collect() -> list[OptimizeStepEvent]:
        return [ev async for ev in managed_agent.stream_optimize_floorplan(req)]

    events = asyncio.run(_collect())

    assert len(events) >= 4
    assert events[-1].status == "done"
    assert events[-1].interaction_id == "int-abc-123"
    assert events[-1].engine_used == managed_agent.GEMINI_MANAGED_AGENT
    assert events[-1].scorecard is not None and events[-1].scorecard.all_passed is True
    assert events[-1].candidate_nodes is not None and len(events[-1].candidate_nodes) == 1
    assert events[-1].candidate_nodes[0].is_primary is True

    create_kwargs = fake_client.interactions.create.call_args.kwargs
    assert create_kwargs["agent"] == managed_agent.GEMINI_MANAGED_AGENT
    assert create_kwargs["environment"] == "remote"
    assert create_kwargs["stream"] is True
    assert create_kwargs["previous_interaction_id"] == "prev-001"
    assert create_kwargs["generation_config"]["thinking_level"] == "medium"


def test_managed_agent_timeout_falls_back_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    def _hanging_stream():
        yield SimpleNamespace(event_type="interaction.created", interaction_id="int-slow")
        time.sleep(3.0)
        yield SimpleNamespace(event_type="interaction.completed")

    fake_client = MagicMock()
    fake_client.interactions.create.return_value = _hanging_stream()

    monkeypatch.setattr(managed_agent, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(managed_agent, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(managed_agent, "MANAGED_AGENT_TIMEOUT_SECONDS", 1)

    import backend.rf_engine as rf_engine

    monkeypatch.setattr(rf_engine, "get_compact_verifier_source", lambda: "def verify(): pass")
    monkeypatch.setattr(
        rf_engine,
        "optimize_local",
        lambda fp, band: [
            OptimizeStepEvent(
                step=1,
                phase="local_done",
                message="Local optimizer passed all 5 gates.",
                status="done",
                candidate_nodes=_sample_nodes(),
                scorecard=_passing_scorecard(),
                engine_used="local_fallback",
            )
        ],
    )

    req = OptimizeRequest(floorplan=_sample_floorplan(), band_ghz=5.0, use_managed_agent=True)

    async def _collect() -> list[OptimizeStepEvent]:
        return [ev async for ev in managed_agent.stream_optimize_floorplan(req)]

    events = asyncio.run(_collect())
    assert any("timed out" in ev.message.lower() for ev in events)
    assert events[-1].status == "done"
    assert events[-1].engine_used == "local_fallback"
    assert events[-1].scorecard is not None and events[-1].scorecard.all_passed is True


# ---------------------------------------------------------------------------
# 3. Gemini Audio Dual-Speed Routing + TTS Tests
# ---------------------------------------------------------------------------


def test_voice_command_instant_tweak_with_audio_and_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_intent = gemini_audio._VoiceIntent(
        transcript="Close the Master Bedroom door and switch to 6 GHz Wi-Fi 7",
        route="instant_tweak",
        band_ghz=6.0,
        door_actions=[gemini_audio._DoorAction(door_id="door-master", is_open=False)],
    )
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "

    fake_client = MagicMock()

    def _fake_generate_content(*, model, contents, config):
        if model == gemini_audio.GEMINI_TTS_MODEL:
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    inline_data=SimpleNamespace(data=wav_bytes, mime_type="audio/wav")
                                )
                            ]
                        )
                    )
                ]
            )
        return SimpleNamespace(parsed=fake_intent, text=fake_intent.model_dump_json())

    fake_client.models.generate_content.side_effect = _fake_generate_content

    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_audio, "get_genai_client", lambda: fake_client)

    import backend.rf_engine as rf_engine

    monkeypatch.setattr(
        rf_engine,
        "verify_layout",
        lambda fp, ns, band: (
            _passing_scorecard(),
            [BackhaulLink(from_id="ont-1", to_id="mesh-1", rssi_dbm=-51.0, status="EXCELLENT")],
            [TargetMetrics(target_id="t1", room_name="Master Bedroom", rssi_dbm=-61.5, est_mbps=340.0, passed=True)],
        ),
    )

    req = VoiceCommandRequest(
        floorplan=_sample_floorplan(),
        current_nodes=_sample_nodes(),
        band_ghz=5.0,
    )

    resp = asyncio.run(
        gemini_audio.process_voice_command(req, audio_bytes=b"webm-audio-bytes", audio_mime="audio/webm")
    )

    assert resp.route == "instant_tweak"
    assert resp.updated_band_ghz == 6.0
    assert resp.toggled_doors == {"door-master": False}
    assert "6 GHz" in resp.summary_text
    assert resp.tts_audio_base64 == base64.b64encode(wav_bytes).decode("ascii")
    assert resp.tts_mime_type == "audio/wav"


def test_voice_command_reoptimize_updates_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_intent = gemini_audio._VoiceIntent(
        transcript="Don't put any repeater in the kitchen, prioritize Study for gaming",
        route="reoptimize",
        add_priority_rooms=["Study"],
        add_forbidden_rooms=["Kitchen"],
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        parsed=fake_intent,
        text=fake_intent.model_dump_json(),
    )

    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_audio, "get_genai_client", lambda: fake_client)

    async def _no_tts(_text: str) -> tuple[str | None, str]:
        return None, "audio/wav"

    monkeypatch.setattr(gemini_audio, "synthesize_speech_tts", _no_tts)

    req = VoiceCommandRequest(
        floorplan=_sample_floorplan(),
        current_nodes=_sample_nodes(),
        band_ghz=5.0,
        text="Don't put any repeater in the kitchen, prioritize Study for gaming",
    )

    resp = asyncio.run(gemini_audio.process_voice_command(req))

    assert resp.route == "reoptimize"
    assert resp.updated_constraints is not None
    assert "Kitchen" in resp.updated_constraints.forbidden_zones
    assert any(t.room_name == "Study" for t in resp.updated_constraints.priority_targets)


def test_voice_command_query_reports_live_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_intent = gemini_audio._VoiceIntent(
        transcript="How is the Wi-Fi speed in the Master Bedroom?",
        route="query",
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        parsed=fake_intent,
        text=fake_intent.model_dump_json(),
    )

    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_audio, "get_genai_client", lambda: fake_client)

    async def _no_tts(_text: str) -> tuple[str | None, str]:
        return None, "audio/wav"

    monkeypatch.setattr(gemini_audio, "synthesize_speech_tts", _no_tts)

    import backend.rf_engine as rf_engine

    monkeypatch.setattr(
        rf_engine,
        "verify_layout",
        lambda fp, ns, band: (
            _passing_scorecard(),
            [],
            [TargetMetrics(target_id="t1", room_name="Master Bedroom", rssi_dbm=-56.2, est_mbps=610.0, passed=True)],
        ),
    )

    req = VoiceCommandRequest(
        floorplan=_sample_floorplan(),
        current_nodes=_sample_nodes(),
        band_ghz=5.0,
        text="How is the Wi-Fi speed in the Master Bedroom?",
    )

    resp = asyncio.run(gemini_audio.process_voice_command(req))

    assert resp.route == "query"
    assert "Master Bedroom" in resp.summary_text
    assert "610 Mbps" in resp.summary_text


def test_synthesize_speech_tts_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: False)
    b64, mime = asyncio.run(gemini_audio.synthesize_speech_tts("Hello DeadZone"))
    assert b64 is None
    assert mime == "audio/wav"

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError("TTS transient error")
    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_audio, "get_genai_client", lambda: fake_client)
    b64, mime = asyncio.run(gemini_audio.synthesize_speech_tts("Hello DeadZone"))
    assert b64 is None
    assert mime == "audio/wav"


def test_voice_command_audio_falls_back_to_secondary_model_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_intent = gemini_audio._VoiceIntent(
        transcript="Switch to 2.4 GHz",
        route="instant_tweak",
        band_ghz=2.4,
    )
    models_called: list[str] = []

    def _fallback_on_429(*, model, **_kwargs):
        models_called.append(model)
        if model == gemini_audio.GEMINI_AUDIO_MODEL:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(parsed=fake_intent, text=fake_intent.model_dump_json())

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fallback_on_429

    monkeypatch.setattr(gemini_audio, "is_gemini_configured", lambda: True)
    monkeypatch.setattr(gemini_audio, "get_genai_client", lambda: fake_client)
    monkeypatch.setattr(gemini_audio, "_AUDIO_RETRY_BASE_DELAY_SECONDS", 0.0)

    async def _no_tts(_text: str) -> tuple[str | None, str]:
        return None, "audio/wav"

    monkeypatch.setattr(gemini_audio, "synthesize_speech_tts", _no_tts)

    req = VoiceCommandRequest(
        floorplan=_sample_floorplan(),
        current_nodes=_sample_nodes(),
        band_ghz=5.0,
    )
    resp = asyncio.run(
        gemini_audio.process_voice_command(req, audio_bytes=b"fake-wav", audio_mime="audio/wav")
    )
    assert resp.updated_band_ghz == 2.4
    assert models_called == [gemini_audio.GEMINI_AUDIO_MODEL, gemini_audio.GEMINI_AUDIO_FALLBACK_MODEL]
