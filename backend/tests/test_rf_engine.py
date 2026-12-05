"""Unit tests for DeadZone deterministic RF propagation engine and Singapore presets."""

from __future__ import annotations

import pytest

from backend.presets import get_preset, get_preset_summaries
from backend.rf_engine import (
    WALL_ATTENUATION_DB,
    get_compact_verifier_source,
    optimize_local,
    rssi_to_mbps,
    simulate_floorplan,
    verify_layout,
)
from backend.schemas import RouterNode


def _primary_node_for(fp, tx_power_dbm: float = 20.0, band_ghz: float = 5.0) -> RouterNode:
    ox, oy = fp.constraints.fixed_ont
    return RouterNode(
        id="ont-primary",
        label="ONT Primary",
        x=ox,
        y=oy,
        is_primary=True,
        tx_power_dbm=tx_power_dbm,
        band_ghz=band_ghz,
    )


def test_presets_load_and_simulate_fast():
    summaries = get_preset_summaries()
    assert len(summaries) == 2
    ids = [s.id for s in summaries]
    assert ids == ["hdb-4room-bto", "hdb-5room-study"]

    for preset_id in ids:
        fp = get_preset(preset_id)
        assert fp.id == preset_id
        assert fp.width_m > 0 and fp.height_m > 0
        assert len(fp.walls) >= 8
        assert len(fp.rooms) >= 4
        assert len(fp.constraints.priority_targets) >= 3

        node = _primary_node_for(fp)
        sim = simulate_floorplan(fp, [node], band_ghz=5.0, grid_width=120, grid_height=90)
        assert sim.grid_width == 120
        assert sim.grid_height == 90
        assert len(sim.rssi_grid) == 90
        assert len(sim.rssi_grid[0]) == 120
        assert len(sim.best_node_grid) == 90
        assert sim.compute_ms < 150.0, f"{preset_id} took {sim.compute_ms}ms (>= 150ms)"


def test_hdb_4room_single_router_has_dead_zones():
    fp = get_preset("hdb-4room-bto")
    primary = _primary_node_for(fp)
    sim = simulate_floorplan(fp, [primary], band_ghz=5.0)

    assert not sim.scorecard.all_passed
    assert sim.scorecard.dead_zone_pct > 5.0
    assert sim.scorecard.habitable_coverage_pct < 92.0
    # Master Bedroom behind the bomb shelter should fail target SLA
    master_tm = next(tm for tm in sim.target_metrics if "Master" in tm.room_name)
    assert not master_tm.passed
    assert master_tm.rssi_dbm < -62.0


def test_hdb_4room_single_router_optimize_improves_coverage_and_targets():
    fp = get_preset("hdb-4room-bto")
    events = optimize_local(fp, band_ghz=5.0)
    assert len(events) == 3

    baseline_ev = events[0]
    opt_ev = events[1]
    done_ev = events[2]

    assert baseline_ev.phase == "baseline"
    assert baseline_ev.scorecard is not None
    assert not baseline_ev.scorecard.all_passed

    assert opt_ev.phase == "optimized_router"
    assert opt_ev.scorecard is not None
    assert opt_ev.candidate_nodes is not None
    assert len(opt_ev.candidate_nodes) == 1
    assert opt_ev.candidate_nodes[0].is_primary is True
    assert opt_ev.scorecard.habitable_coverage_pct > baseline_ev.scorecard.habitable_coverage_pct + 10.0
    assert opt_ev.scorecard.avg_target_mbps > baseline_ev.scorecard.avg_target_mbps
    # Target Zone SLA, Placement DRC, and IMDA SG gates must pass
    g1 = next(g for g in opt_ev.scorecard.gates if g.gate_id == 1)
    g3 = next(g for g in opt_ev.scorecard.gates if g.gate_id == 3)
    g4 = next(g for g in opt_ev.scorecard.gates if g.gate_id == 4)
    assert g1.passed and g3.passed and g4.passed
    assert done_ev.phase == "complete"
    assert done_ev.status == "done"


@pytest.mark.parametrize("preset_id", ["hdb-5room-study"])
def test_other_presets_optimize_pass_all_5_gates(preset_id: str):
    fp = get_preset(preset_id)
    events = optimize_local(fp, band_ghz=5.0)
    final_ev = events[-1]
    assert final_ev.scorecard is not None
    assert final_ev.scorecard.all_passed, (
        f"{preset_id} failed gates: "
        f"{[(g.gate_id, g.name, g.detail) for g in final_ev.scorecard.gates if not g.passed]}"
    )


def test_closing_door_drops_rssi():
    fp = get_preset("hdb-4room-bto")
    # Place a relay right in the hallway outside the Master Bedroom door
    primary = _primary_node_for(fp)
    relay = RouterNode(
        id="mesh-hall",
        label="Hallway Relay",
        x=7.2,
        y=4.0,
        is_primary=False,
        tx_power_dbm=20.0,
        band_ghz=5.0,
    )
    # Open door
    for d in fp.doors:
        if d.id == "door-master":
            d.is_open = True
    _, _, tm_open = verify_layout(fp, [primary, relay], band_ghz=5.0)
    master_open = next(t for t in tm_open if "Master" in t.room_name)

    # Close Master Bedroom door
    for d in fp.doors:
        if d.id == "door-master":
            d.is_open = False
    _, _, tm_closed = verify_layout(fp, [primary, relay], band_ghz=5.0)
    master_closed = next(t for t in tm_closed if "Master" in t.room_name)

    assert master_closed.rssi_dbm < master_open.rssi_dbm - 1.5, (
        f"Expected closing door to drop Master RSSI: open={master_open.rssi_dbm}, closed={master_closed.rssi_dbm}"
    )


def test_imda_power_limit_fails_gate4():
    fp = get_preset("hdb-4room-bto")
    illegal_node = _primary_node_for(fp, tx_power_dbm=25.0)
    scorecard, _, _ = verify_layout(fp, [illegal_node], band_ghz=5.0)
    g4 = next(g for g in scorecard.gates if g.gate_id == 4)
    assert not g4.passed
    assert not scorecard.all_passed


def test_rssi_to_mbps_and_wall_constants():
    assert WALL_ATTENUATION_DB["reinforced_concrete_shelter"][5.0] == 28.0
    assert WALL_ATTENUATION_DB["brick"][5.0] == 10.0
    assert 700.0 <= rssi_to_mbps(-50.0, 5.0) <= 800.0
    assert 290.0 <= rssi_to_mbps(-62.0, 5.0) <= 350.0
    assert 35.0 <= rssi_to_mbps(-75.0, 5.0) <= 55.0
    assert 1.0 <= rssi_to_mbps(-85.0, 5.0) <= 10.0
    assert rssi_to_mbps(-50.0, 6.0) > rssi_to_mbps(-50.0, 5.0) > rssi_to_mbps(-50.0, 2.4)


def test_compact_verifier_parity():
    src = get_compact_verifier_source()
    assert "verify_5gates" in src
    ns: dict = {}
    exec(src, ns)

    fp = get_preset("hdb-4room-bto")
    events = optimize_local(fp, band_ghz=5.0)
    opt_nodes = events[-1].candidate_nodes
    assert opt_nodes is not None

    local_sc, _, _ = verify_layout(fp, opt_nodes, band_ghz=5.0)
    compact_res = ns["verify_5gates"](
        fp.model_dump(), [n.model_dump() for n in opt_nodes], 5.0
    )

    assert compact_res["all_passed"] == local_sc.all_passed
    assert compact_res["gates"] == [g.passed for g in local_sc.gates]
    assert abs(compact_res["coverage_pct"] - local_sc.habitable_coverage_pct) <= 0.2
    assert abs(compact_res["min_target_rssi"] - local_sc.min_target_rssi_dbm) <= 0.2
