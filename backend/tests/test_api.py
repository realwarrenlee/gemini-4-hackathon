"""FastAPI TestClient integration tests for DeadZone backend API."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.main import app
from backend.presets import get_preset
from backend.schemas import OptimizeStepEvent, RouterNode, VoiceCommandRequest

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["gemini_configured"], bool)
    assert isinstance(data["auth_mode"], str)
    assert "models" in data
    assert "vision" in data["models"]
    assert "managed_agent" in data["models"]


def test_presets_list_and_fetch() -> None:
    resp = client.get("/api/presets")
    assert resp.status_code == 200
    presets = resp.json()
    assert len(presets) == 2
    ids = {p["id"] for p in presets}
    assert ids == {"hdb-4room-bto", "hdb-5room-study"}

    detail = client.get("/api/presets/hdb-4room-bto")
    assert detail.status_code == 200
    geom = detail.json()
    assert geom["id"] == "hdb-4room-bto"
    assert geom["width_m"] == 12.0
    assert geom["height_m"] == 8.8
    assert geom["underlay_image_url"] == "/sample_floorplans/hdb_4room_bangkit_breeze.jpg"
    assert len(geom["walls"]) > 0
    assert len(geom["doors"]) > 0

    missing = client.get("/api/presets/does-not-exist")
    assert missing.status_code == 404


def test_samples_lists_all_five_hdb_jpgs() -> None:
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    samples = resp.json()
    assert len(samples) == 5
    filenames = {s["filename"] for s in samples}
    expected = {
        "hdb_2room_flexi.jpg",
        "hdb_3room_bto.jpg",
        "hdb_4room_bangkit_breeze.jpg",
        "hdb_4room_kim_keat_crest.jpg",
        "hdb_5room_bto_study.jpg",
    }
    assert filenames == expected
    for item in samples:
        assert item["url"] == f"/sample_floorplans/{item['filename']}"
        assert len(item["label"]) > 3

    img_resp = client.get("/sample_floorplans/hdb_4room_kim_keat_crest.jpg")
    assert img_resp.status_code == 200
    assert len(img_resp.content) > 1000


def test_simulate_endpoint() -> None:
    fp = get_preset("hdb-4room-bto")
    ont_x, ont_y = fp.constraints.fixed_ont
    nodes = [
        RouterNode(
            id="ont-1",
            label="Primary ONT",
            x=ont_x,
            y=ont_y,
            is_primary=True,
            tx_power_dbm=20.0,
            band_ghz=5.0,
        )
    ]
    payload = {
        "floorplan": fp.model_dump(),
        "nodes": [n.model_dump() for n in nodes],
        "band_ghz": 5.0,
        "grid_width": 60,
        "grid_height": 45,
    }
    resp = client.post("/api/simulate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["grid_width"] == 60
    assert data["grid_height"] == 45
    assert len(data["rssi_grid"]) == 45
    assert len(data["rssi_grid"][0]) == 60
    assert "scorecard" in data
    assert len(data["scorecard"]["gates"]) == 4
    assert data["scorecard"]["all_passed"] is False


def test_optimize_stream_sse_local_optimizes_single_router() -> None:
    fp = get_preset("hdb-4room-bto")
    req_body = {
        "floorplan": fp.model_dump(),
        "band_ghz": 5.0,
        "use_managed_agent": False,
    }
    with client.stream("POST", "/api/optimize/stream", json=req_body) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        events: list[OptimizeStepEvent] = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
            if line.startswith("data:"):
                event_json = line[5:].strip()
                if event_json:
                    events.append(OptimizeStepEvent.model_validate_json(event_json))

    assert len(events) >= 3
    final_event = events[-1]
    assert final_event.status == "done"
    assert final_event.scorecard is not None
    assert final_event.scorecard.habitable_coverage_pct > 80.0
    assert final_event.candidate_nodes is not None
    assert len(final_event.candidate_nodes) == 1
    assert final_event.candidate_nodes[0].is_primary is True


def test_voice_command_text_fallback(monkeypatch) -> None:
    # Ensure deterministic offline test without hitting live Gemini API
    monkeypatch.setattr("backend.gemini_audio.is_gemini_configured", lambda: False)

    fp = get_preset("hdb-4room-bto")
    ont_x, ont_y = fp.constraints.fixed_ont
    req = VoiceCommandRequest(
        floorplan=fp,
        current_nodes=[
            RouterNode(
                id="ont-1",
                label="Primary ONT",
                x=ont_x,
                y=ont_y,
                is_primary=True,
                tx_power_dbm=20.0,
                band_ghz=5.0,
            )
        ],
        band_ghz=5.0,
        text="Switch to 6 GHz Wi-Fi 7 and close the master bedroom door",
    )

    resp = client.post(
        "/api/voice/command",
        data={"payload": req.model_dump_json()},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "instant_tweak"
    assert data["updated_band_ghz"] == 6.0
    assert data["toggled_doors"] is not None
    assert any(is_open is False for is_open in data["toggled_doors"].values())
    assert len(data["summary_text"]) > 10


def test_vision_vectorize_rejects_path_traversal() -> None:
    resp = client.post(
        "/api/vision/vectorize",
        data={"sample_filename": "../backend/config.py"},
    )
    assert resp.status_code == 400
    assert "Invalid" in resp.json()["detail"]
