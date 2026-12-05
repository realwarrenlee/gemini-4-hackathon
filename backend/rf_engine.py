"""Deterministic RF propagation solver, 5-Gate DRC verifier, and local optimizer for DeadZone.

Physics model:
  - ITU-R P.1238 / Free-Space Path Loss (indoor path-loss exponent n = 2.1)
  - Keenan-Motley Multi-Wall & Door Attenuation (2.4 / 5.0 / 6.0 GHz)
  - Knife-Edge Corner Diffraction around wall endpoints (signals bend around
    reinforced concrete HDB household shelters through open hallways)

All grid evaluations are vectorized in NumPy (<50ms for 120x90 grids).
"""

from __future__ import annotations

import math
import time
from typing import Iterable

import numpy as np
from scipy.optimize import minimize_scalar

from backend.schemas import (
    BackhaulLink,
    FloorplanGeometry,
    GateResult,
    OptimizeStepEvent,
    RoomPolygon,
    RouterNode,
    SimulationResponse,
    TargetMetrics,
    VerificationScorecard,
)

# ---------------------------------------------------------------------------
# RF Material Attenuation Constants (dB)
# ---------------------------------------------------------------------------

WALL_ATTENUATION_DB: dict[str, dict[float, float]] = {
    "reinforced_concrete_shelter": {2.4: 18.0, 5.0: 28.0, 6.0: 35.0},
    "structural_concrete": {2.4: 11.0, 5.0: 16.0, 6.0: 21.0},
    "brick": {2.4: 6.0, 5.0: 10.0, 6.0: 14.0},
    "drywall": {2.4: 2.5, 5.0: 3.5, 6.0: 5.0},
    "glass": {2.4: 3.5, 5.0: 6.0, 6.0: 8.5},
}

DOOR_ATTENUATION_DB: dict[str, dict[float, float]] = {
    "open": {2.4: 0.3, 5.0: 0.5, 6.0: 0.7},
    "closed": {2.4: 3.0, 5.0: 4.5, 6.0: 6.0},
}

# Verification Gate Thresholds
GATE2_RSSI_THRESHOLD_DBM = -67.0
GATE2_COVERAGE_MIN_PCT = 92.0
DEAD_ZONE_THRESHOLD_DBM = -70.0
GATE3_BACKHAUL_MIN_DBM = -58.0
GATE4_MAX_WALL_DIST_M = 0.65
GATE5_IMDA_MAX_EIRP_DBM = 23.0

# Path-loss parameters
INDOOR_PATH_LOSS_EXP = 2.1
MIN_DISTANCE_M = 0.5
DIFFRACTION_MIN_WALL_LOSS_DB = 6.0
MAX_DIFFRACTION_CORNERS = 16


def _lookup_band(table: dict[float, float], band_ghz: float) -> float:
    if band_ghz in table:
        return table[band_ghz]
    nearest = min(table.keys(), key=lambda k: abs(k - band_ghz))
    return table[nearest]


def rssi_to_mbps(rssi_dbm: float, band_ghz: float = 5.0) -> float:
    """Map RSSI (dBm) to realistic 802.11ax/be application throughput (Mbps).

    Anchor points on 5 GHz (80 MHz, 2x2 MIMO):
      -50 dBm -> ~750 Mbps
      -62 dBm -> ~320 Mbps
      -75 dBm -> ~45 Mbps
      -85 dBm -> ~5 Mbps
    """
    rssi_knots = np.array(
        [-92.0, -85.0, -80.0, -75.0, -70.0, -67.0, -62.0, -55.0, -50.0, -40.0],
        dtype=np.float64,
    )
    mbps_5ghz = np.array(
        [0.0, 5.0, 18.0, 45.0, 120.0, 185.0, 320.0, 580.0, 750.0, 860.0],
        dtype=np.float64,
    )
    base = float(np.interp(rssi_dbm, rssi_knots, mbps_5ghz))
    if band_ghz <= 3.0:
        scale = 0.38
    elif band_ghz >= 5.8:
        scale = 1.42
    else:
        scale = 1.0
    return round(base * scale, 1)


# ---------------------------------------------------------------------------
# Geometry & Segment Packing
# ---------------------------------------------------------------------------


def _pack_segments(
    floorplan: FloorplanGeometry, band_ghz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack walls and doors into contiguous float32 arrays.

    Returns:
      ax, ay, bx, by, losses  (each shape (S,))
    """
    ax_list: list[float] = []
    ay_list: list[float] = []
    bx_list: list[float] = []
    by_list: list[float] = []
    loss_list: list[float] = []

    for w in floorplan.walls:
        ax_list.append(w.x1)
        ay_list.append(w.y1)
        bx_list.append(w.x2)
        by_list.append(w.y2)
        mat_table = WALL_ATTENUATION_DB.get(w.material, WALL_ATTENUATION_DB["drywall"])
        loss_list.append(_lookup_band(mat_table, band_ghz))

    for d in floorplan.doors:
        ax_list.append(d.x1)
        ay_list.append(d.y1)
        bx_list.append(d.x2)
        by_list.append(d.y2)
        state = "open" if d.is_open else "closed"
        loss_list.append(_lookup_band(DOOR_ATTENUATION_DB[state], band_ghz))

    if not ax_list:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty, empty, empty

    return (
        np.asarray(ax_list, dtype=np.float32),
        np.asarray(ay_list, dtype=np.float32),
        np.asarray(bx_list, dtype=np.float32),
        np.asarray(by_list, dtype=np.float32),
        np.asarray(loss_list, dtype=np.float32),
    )


def _extract_diffraction_corners(
    floorplan: FloorplanGeometry, band_ghz: float
) -> np.ndarray:
    """Extract deduplicated corner endpoints of significant attenuating walls.

    Returns array of shape (K, 2) float32.
    """
    raw: list[tuple[float, float, float]] = []
    for w in floorplan.walls:
        mat_table = WALL_ATTENUATION_DB.get(w.material, WALL_ATTENUATION_DB["drywall"])
        loss = _lookup_band(mat_table, band_ghz)
        if loss >= DIFFRACTION_MIN_WALL_LOSS_DB:
            # Exclude outer perimeter corners where diffraction cannot bypass
            for x, y in ((w.x1, w.y1), (w.x2, w.y2)):
                on_outer = (
                    (x <= 0.15 or x >= floorplan.width_m - 0.15)
                    and (y <= 0.15 or y >= floorplan.height_m - 0.15)
                )
                if not on_outer:
                    raw.append((x, y, loss))

    # Prioritize highest-attenuation corners (e.g. reinforced concrete shelter)
    raw.sort(key=lambda item: item[2], reverse=True)

    corners: list[tuple[float, float]] = []
    for x, y, _ in raw:
        if all((x - cx) ** 2 + (y - cy) ** 2 > 0.25**2 for cx, cy in corners):
            corners.append((x, y))
            if len(corners) >= MAX_DIFFRACTION_CORNERS:
                break

    if not corners:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(corners, dtype=np.float32)


def _segment_wall_loss(
    tx: float,
    ty: float,
    rx: np.ndarray,
    ry: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    losses: np.ndarray,
    eps_u: float = 1e-3,
) -> np.ndarray:
    """Vectorized Keenan-Motley wall attenuation from (tx, ty) to arrays (rx, ry)."""
    m = rx.shape[0]
    s = ax.shape[0]
    if m == 0 or s == 0:
        return np.zeros((m,), dtype=np.float32)

    dx = (rx - tx)[:, None]  # (M, 1)
    dy = (ry - ty)[:, None]  # (M, 1)
    sx = (bx - ax)[None, :]  # (1, S)
    sy = (by - ay)[None, :]  # (1, S)
    px = (ax - tx)[None, :]  # (1, S)
    py = (ay - ty)[None, :]  # (1, S)

    denom = dx * sy - dy * sx  # (M, S)
    valid = np.abs(denom) > 1e-9
    safe_denom = np.where(valid, denom, 1.0)

    u = (px * sy - py * sx) / safe_denom
    v = (px * dy - py * dx) / safe_denom

    hits = (
        valid
        & (u > eps_u)
        & (u < 1.0 - eps_u)
        & (v >= -1e-4)
        & (v <= 1.0 + 1e-4)
    )
    return hits.astype(np.float32) @ losses


def _fspl_indoor_db(dist_m: np.ndarray, band_ghz: float) -> np.ndarray:
    """ITU-R P.1238 / FSPL indoor path loss at given distance array (meters)."""
    d = np.maximum(dist_m, MIN_DISTANCE_M)
    f_mhz = band_ghz * 1000.0
    l0 = 20.0 * math.log10(f_mhz) - 27.55
    return l0 + (10.0 * INDOOR_PATH_LOSS_EXP) * np.log10(d)


def _compute_node_rssi_points(
    tx: float,
    ty: float,
    tx_power_dbm: float,
    rx: np.ndarray,
    ry: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    losses: np.ndarray,
    corners: np.ndarray,
    band_ghz: float,
) -> np.ndarray:
    """Compute RSSI (dBm) from one transmitter to M receiver points (rx, ry).

    Combines:
      1. Direct ray: ITU-R P.1238 indoor path loss + Keenan-Motley multi-wall loss
      2. Single-corner knife-edge diffraction around significant wall endpoints
    """
    rx32 = np.asarray(rx, dtype=np.float32)
    ry32 = np.asarray(ry, dtype=np.float32)
    d_direct = np.hypot(rx32 - tx, ry32 - ty)
    wall_loss = _segment_wall_loss(tx, ty, rx32, ry32, ax, ay, bx, by, losses)
    direct_loss = _fspl_indoor_db(d_direct, band_ghz) + wall_loss
    rssi_best = tx_power_dbm - direct_loss

    # Corner diffraction only helps points with significant direct wall blocking
    if corners.shape[0] > 0:
        shadow_idx = np.flatnonzero(wall_loss > 8.0)
        if shadow_idx.size > 0:
            cx = corners[:, 0]
            cy = corners[:, 1]
            d_tc = np.hypot(cx - tx, cy - ty)
            # Exclude segments right at the corner endpoint (eps_u=0.02)
            loss_tc_walls = _segment_wall_loss(
                tx, ty, cx, cy, ax, ay, bx, by, losses, eps_u=0.02
            )
            # Keep corners reasonably illuminated by the transmitter
            active_corners = np.flatnonzero(loss_tc_walls < 24.0)
            if active_corners.size > 0:
                srx = rx32[shadow_idx]
                sry = ry32[shadow_idx]
                sd_direct = d_direct[shadow_idx]
                best_shadow = rssi_best[shadow_idx].copy()
                wavelength = 0.3 / max(band_ghz, 0.5)

                for k in active_corners:
                    ckx = float(cx[k])
                    cky = float(cy[k])
                    d_cr = np.hypot(srx - ckx, sry - cky)
                    d_total = float(d_tc[k]) + d_cr
                    delta_d = np.maximum(d_total - sd_direct, 0.0)
                    # Knife-edge Fresnel parameter + indoor corner diffraction loss
                    nu = np.sqrt(2.0 * delta_d / wavelength)
                    knife_edge_db = 6.9 + 10.0 * np.log10(
                        np.sqrt(np.maximum(nu - 0.1, 0.0) ** 2 + 1.0)
                        + np.maximum(nu - 0.1, 0.0)
                    )
                    loss_cr_walls = _segment_wall_loss(
                        ckx, cky, srx, sry, ax, ay, bx, by, losses, eps_u=0.02
                    )
                    total_diff_loss = (
                        _fspl_indoor_db(d_total, band_ghz)
                        + float(loss_tc_walls[k])
                        + loss_cr_walls
                        + knife_edge_db
                    )
                    rssi_diff = tx_power_dbm - total_diff_loss
                    best_shadow = np.maximum(best_shadow, rssi_diff)

                rssi_best[shadow_idx] = best_shadow

    return rssi_best.astype(np.float32)


def _point_in_polygon_batch(
    px: np.ndarray, py: np.ndarray, polygon: list[tuple[float, float]]
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test."""
    n = len(polygon)
    inside = np.zeros(px.shape, dtype=bool)
    if n < 3:
        return inside
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersect = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi
        )
        inside ^= intersect
        j = i
    return inside


def _point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _forbidden_rooms(floorplan: FloorplanGeometry) -> list[RoomPolygon]:
    forbidden_names = {z.strip().lower() for z in floorplan.constraints.forbidden_zones}
    return [
        r
        for r in floorplan.rooms
        if r.name.strip().lower() in forbidden_names or r.is_forbidden_default
    ]


def _distance_to_nearest_wall(
    x: float, y: float, floorplan: FloorplanGeometry
) -> float:
    if not floorplan.walls:
        return 0.0
    min_d2 = float("inf")
    for w in floorplan.walls:
        vx = w.x2 - w.x1
        vy = w.y2 - w.y1
        len2 = vx * vx + vy * vy
        if len2 < 1e-9:
            d2 = (x - w.x1) ** 2 + (y - w.y1) ** 2
        else:
            t = max(0.0, min(1.0, ((x - w.x1) * vx + (y - w.y1) * vy) / len2))
            proj_x = w.x1 + t * vx
            proj_y = w.y1 + t * vy
            d2 = (x - proj_x) ** 2 + (y - proj_y) ** 2
        if d2 < min_d2:
            min_d2 = d2
    return math.sqrt(min_d2)


def _evaluate_grid(
    floorplan: FloorplanGeometry,
    nodes: list[RouterNode],
    band_ghz: float,
    grid_width: int,
    grid_height: int,
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None = None,
    corners: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate best RSSI and best node index on a (grid_height, grid_width) grid.

    Returns:
      rssi_2d: shape (grid_height, grid_width) float32
      best_node_2d: shape (grid_height, grid_width) int32
      habitable_mask: shape (grid_height, grid_width) bool
    """
    if packed is None:
        packed = _pack_segments(floorplan, band_ghz)
    if corners is None:
        corners = _extract_diffraction_corners(floorplan, band_ghz)
    ax, ay, bx, by, losses = packed

    xs = np.linspace(
        0.5 * floorplan.width_m / grid_width,
        floorplan.width_m * (1.0 - 0.5 / grid_width),
        grid_width,
        dtype=np.float32,
    )
    ys = np.linspace(
        0.5 * floorplan.height_m / grid_height,
        floorplan.height_m * (1.0 - 0.5 / grid_height),
        grid_height,
        dtype=np.float32,
    )
    gx, gy = np.meshgrid(xs, ys)
    flat_x = gx.ravel()
    flat_y = gy.ravel()

    if not nodes:
        rssi_flat = np.full(flat_x.shape, -100.0, dtype=np.float32)
        best_flat = np.zeros(flat_x.shape, dtype=np.int32)
    else:
        rssi_stack = np.empty((len(nodes), flat_x.shape[0]), dtype=np.float32)
        for idx, node in enumerate(nodes):
            rssi_stack[idx] = _compute_node_rssi_points(
                node.x,
                node.y,
                node.tx_power_dbm,
                flat_x,
                flat_y,
                ax,
                ay,
                bx,
                by,
                losses,
                corners,
                band_ghz,
            )
        best_flat = np.argmax(rssi_stack, axis=0).astype(np.int32)
        rssi_flat = np.max(rssi_stack, axis=0)

    forbidden_mask = np.zeros(flat_x.shape, dtype=bool)
    for room in _forbidden_rooms(floorplan):
        forbidden_mask |= _point_in_polygon_batch(flat_x, flat_y, room.polygon)

    habitable_mask = (~forbidden_mask).reshape((grid_height, grid_width))
    return (
        rssi_flat.reshape((grid_height, grid_width)),
        best_flat.reshape((grid_height, grid_width)),
        habitable_mask,
    )


# ---------------------------------------------------------------------------
# 5-Gate Deterministic Verification Suite
# ---------------------------------------------------------------------------


def _backhaul_status(rssi_dbm: float) -> str:
    if rssi_dbm >= -52.0:
        return "EXCELLENT"
    if rssi_dbm >= GATE3_BACKHAUL_MIN_DBM:
        return "GOOD"
    if rssi_dbm >= -65.0:
        return "WEAK"
    return "FAILED"


def _compute_backhaul_links(
    nodes: list[RouterNode],
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    losses: np.ndarray,
    corners: np.ndarray,
    band_ghz: float,
) -> list[BackhaulLink]:
    """Compute spanning-tree wireless backhaul links from primary node(s)."""
    if len(nodes) <= 1:
        return []

    primaries = [i for i, n in enumerate(nodes) if n.is_primary]
    if not primaries:
        primaries = [0]

    # Precompute pairwise RSSI matrix (i -> j)
    n_count = len(nodes)
    xs = np.array([n.x for n in nodes], dtype=np.float32)
    ys = np.array([n.y for n in nodes], dtype=np.float32)
    pair_rssi = np.full((n_count, n_count), -120.0, dtype=np.float32)
    for i, node in enumerate(nodes):
        pair_rssi[i] = _compute_node_rssi_points(
            node.x,
            node.y,
            node.tx_power_dbm,
            xs,
            ys,
            ax,
            ay,
            bx,
            by,
            losses,
            corners,
            band_ghz,
        )

    connected: set[int] = set(primaries)
    remaining: set[int] = {i for i in range(n_count) if i not in connected}
    links: list[BackhaulLink] = []

    while remaining:
        best_from = -1
        best_to = -1
        best_val = -999.0
        for src in connected:
            for dst in remaining:
                # Symmetric link quality: min of uplink & downlink
                val = float(min(pair_rssi[src, dst], pair_rssi[dst, src]))
                if val > best_val:
                    best_val = val
                    best_from = src
                    best_to = dst

        status = _backhaul_status(best_val)
        links.append(
            BackhaulLink(
                from_id=nodes[best_from].id,
                to_id=nodes[best_to].id,
                rssi_dbm=round(best_val, 1),
                status=status,  # type: ignore[arg-type]
            )
        )
        # Only allow nodes with viable backhaul to act as relays for further hops
        remaining.remove(best_to)
        if best_val >= GATE3_BACKHAUL_MIN_DBM:
            connected.add(best_to)

    return links


def _verify_from_grid(
    floorplan: FloorplanGeometry,
    nodes: list[RouterNode],
    band_ghz: float,
    rssi_2d: np.ndarray,
    habitable_mask: np.ndarray,
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    corners: np.ndarray,
) -> tuple[VerificationScorecard, list[BackhaulLink], list[TargetMetrics]]:
    ax, ay, bx, by, losses = packed

    # --- Gate 1: Target Zone SLA ---
    targets = floorplan.constraints.priority_targets
    target_metrics: list[TargetMetrics] = []
    if targets:
        tx_arr = np.array([t.x for t in targets], dtype=np.float32)
        ty_arr = np.array([t.y for t in targets], dtype=np.float32)
        if nodes:
            t_stack = np.empty((len(nodes), len(targets)), dtype=np.float32)
            for idx, node in enumerate(nodes):
                t_stack[idx] = _compute_node_rssi_points(
                    node.x,
                    node.y,
                    node.tx_power_dbm,
                    tx_arr,
                    ty_arr,
                    ax,
                    ay,
                    bx,
                    by,
                    losses,
                    corners,
                    band_ghz,
                )
            t_best = np.max(t_stack, axis=0)
        else:
            t_best = np.full((len(targets),), -100.0, dtype=np.float32)

        for t, rssi_val in zip(targets, t_best):
            val = round(float(rssi_val), 1)
            mbps = float(round(rssi_to_mbps(val, band_ghz)))
            target_metrics.append(
                TargetMetrics(
                    target_id=t.id,
                    room_name=t.room_name,
                    rssi_dbm=val,
                    est_mbps=mbps,
                    passed=val >= t.min_rssi_dbm,
                )
            )
        min_target_rssi = min(tm.rssi_dbm for tm in target_metrics)
        avg_target_mbps = round(
            sum(tm.est_mbps for tm in target_metrics) / len(target_metrics), 1
        )
        passed_count = sum(1 for tm in target_metrics if tm.passed)
        g1_pass = passed_count == len(target_metrics)
        worst_t = min(target_metrics, key=lambda tm: tm.rssi_dbm)
        g1_detail = (
            f"All {len(target_metrics)} targets meet SLA (min {worst_t.room_name} {worst_t.rssi_dbm:.1f} dBm / {worst_t.est_mbps:.0f} Mbps)."
            if g1_pass
            else f"{passed_count}/{len(target_metrics)} targets pass; worst: {worst_t.room_name} at {worst_t.rssi_dbm:.1f} dBm ({worst_t.est_mbps:.0f} Mbps)."
        )
        req_min = max(t.min_rssi_dbm for t in targets)
        g1 = GateResult(
            gate_id=1,
            name="Target Zone SLA",
            passed=g1_pass,
            detail=g1_detail,
            measured_value=f"{min_target_rssi:.1f} dBm ({passed_count}/{len(target_metrics)})",
            threshold=f">= {req_min:.0f} dBm",
        )
    else:
        min_target_rssi = float(np.min(rssi_2d))
        avg_target_mbps = rssi_to_mbps(float(np.mean(rssi_2d)), band_ghz)
        g1 = GateResult(
            gate_id=1,
            name="Target Zone SLA",
            passed=True,
            detail="No priority target pins configured.",
            measured_value="N/A",
            threshold=">= -62 dBm",
        )

    # --- Gate 2: Whole-Home Habitable Coverage ---
    hab_vals = rssi_2d[habitable_mask]
    if hab_vals.size > 0:
        cov_pct = round(float(np.mean(hab_vals >= GATE2_RSSI_THRESHOLD_DBM) * 100.0), 1)
        dead_pct = round(float(np.mean(hab_vals < DEAD_ZONE_THRESHOLD_DBM) * 100.0), 1)
    else:
        cov_pct = 100.0
        dead_pct = 0.0
    g2_pass = cov_pct >= GATE2_COVERAGE_MIN_PCT
    g2 = GateResult(
        gate_id=2,
        name="Whole-Home Coverage",
        passed=g2_pass,
        detail=(
            f"{cov_pct:.1f}% of habitable area >= {GATE2_RSSI_THRESHOLD_DBM:.0f} dBm (dead zones {dead_pct:.1f}%)."
        ),
        measured_value=f"{cov_pct:.1f}%",
        threshold=f">= {GATE2_COVERAGE_MIN_PCT:.0f}% @ -67 dBm",
    )

    # Single-router mode: no wireless mesh backhaul links
    backhaul_links: list[BackhaulLink] = []

    # --- Gate 3: Physical Placement DRC ---
    drc_violations: list[str] = []
    forbidden = _forbidden_rooms(floorplan)
    max_wall_dist = 0.0
    for node in nodes:
        if not (0.0 <= node.x <= floorplan.width_m and 0.0 <= node.y <= floorplan.height_m):
            drc_violations.append(f"{node.label} out of floorplan bounds")
            continue
        for room in forbidden:
            if _point_in_polygon(node.x, node.y, room.polygon):
                drc_violations.append(f"{node.label} inside forbidden zone ({room.name})")
        dist_wall = _distance_to_nearest_wall(node.x, node.y, floorplan)
        if dist_wall > max_wall_dist:
            max_wall_dist = dist_wall
        if dist_wall > GATE4_MAX_WALL_DIST_M:
            drc_violations.append(
                f"{node.label} is {dist_wall:.2f}m from nearest wall (> {GATE4_MAX_WALL_DIST_M:.2f}m)"
            )
    g3_pass = len(drc_violations) == 0
    g3 = GateResult(
        gate_id=3,
        name="Physical Placement DRC",
        passed=g3_pass,
        detail=(
            f"Router in bounds, outside forbidden zones, and wall-snapped ({max_wall_dist:.2f}m from wall)."
            if g3_pass
            else "; ".join(drc_violations)
        ),
        measured_value=f"{max_wall_dist:.2f}m wall" if g3_pass else f"{len(drc_violations)} violation(s)",
        threshold=f"<= {GATE4_MAX_WALL_DIST_M:.2f}m & valid",
    )

    # --- Gate 4: Conservation & IMDA SG Legal Limit ---
    finite_ok = bool(np.all(np.isfinite(rssi_2d))) and all(
        math.isfinite(tm.rssi_dbm) for tm in target_metrics
    )
    max_tx = max((n.tx_power_dbm for n in nodes), default=0.0)
    min_tx = min((n.tx_power_dbm for n in nodes), default=0.0)
    imda_ok = max_tx <= GATE5_IMDA_MAX_EIRP_DBM and min_tx >= 0.0
    conservation_ok = bool(np.max(rssi_2d) <= max_tx + 1e-3) if nodes else True
    g4_pass = finite_ok and imda_ok and conservation_ok
    if not imda_ok:
        g4_detail = f"Transmit power {max_tx:.1f} dBm exceeds IMDA Singapore {GATE5_IMDA_MAX_EIRP_DBM:.0f} dBm EIRP limit."
    elif not finite_ok or not conservation_ok:
        g4_detail = "Numerical conservation check failed (NaN/Inf or unphysical gain)."
    else:
        g4_detail = f"Zero NaNs/Infs; max EIRP {max_tx:.1f} dBm complies with IMDA SG <= {GATE5_IMDA_MAX_EIRP_DBM:.0f} dBm."
    g4 = GateResult(
        gate_id=4,
        name="IMDA SG & Physics Sanity",
        passed=g4_pass,
        detail=g4_detail,
        measured_value=f"{max_tx:.1f} dBm EIRP",
        threshold=f"<= {GATE5_IMDA_MAX_EIRP_DBM:.0f} dBm",
    )

    gates = [g1, g2, g3, g4]
    scorecard = VerificationScorecard(
        all_passed=all(g.passed for g in gates),
        gates=gates,
        habitable_coverage_pct=cov_pct,
        dead_zone_pct=dead_pct,
        avg_target_mbps=avg_target_mbps,
        min_target_rssi_dbm=round(min_target_rssi, 1),
    )
    return scorecard, backhaul_links, target_metrics


def verify_layout(
    floorplan: FloorplanGeometry,
    nodes: list[RouterNode],
    band_ghz: float = 5.0,
) -> tuple[VerificationScorecard, list[BackhaulLink], list[TargetMetrics]]:
    """Run all 5 deterministic verification gates on a candidate router layout."""
    packed = _pack_segments(floorplan, band_ghz)
    corners = _extract_diffraction_corners(floorplan, band_ghz)
    rssi_2d, _, habitable_mask = _evaluate_grid(
        floorplan, nodes, band_ghz, 96, 72, packed=packed, corners=corners
    )
    return _verify_from_grid(
        floorplan, nodes, band_ghz, rssi_2d, habitable_mask, packed, corners
    )


def simulate_floorplan(
    floorplan: FloorplanGeometry,
    nodes: list[RouterNode],
    band_ghz: float = 5.0,
    grid_width: int = 120,
    grid_height: int = 90,
) -> SimulationResponse:
    """Vectorized RF propagation simulation + 5-Gate verification scorecard."""
    t0 = time.perf_counter()
    packed = _pack_segments(floorplan, band_ghz)
    corners = _extract_diffraction_corners(floorplan, band_ghz)
    rssi_2d, best_node_2d, habitable_mask = _evaluate_grid(
        floorplan,
        nodes,
        band_ghz,
        grid_width,
        grid_height,
        packed=packed,
        corners=corners,
    )
    scorecard, backhaul_links, target_metrics = _verify_from_grid(
        floorplan, nodes, band_ghz, rssi_2d, habitable_mask, packed, corners
    )
    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return SimulationResponse(
        grid_width=grid_width,
        grid_height=grid_height,
        rssi_grid=np.round(rssi_2d, 1).tolist(),
        best_node_grid=best_node_2d.tolist(),
        scorecard=scorecard,
        backhaul_links=backhaul_links,
        target_metrics=target_metrics,
        compute_ms=compute_ms,
    )


# ---------------------------------------------------------------------------
# Local Wall-Snapped Relay Optimizer (Multi-Step Trace)
# ---------------------------------------------------------------------------


def _generate_wall_candidates(
    floorplan: FloorplanGeometry, step_m: float = 0.6, offset_m: float = 0.25
) -> list[tuple[float, float]]:
    """Generate physical DRC-compliant placement candidates snapped along walls."""
    forbidden = _forbidden_rooms(floorplan)
    candidates: list[tuple[float, float]] = []
    margin = 0.18

    for w in floorplan.walls:
        dx = w.x2 - w.x1
        dy = w.y2 - w.y1
        length = math.hypot(dx, dy)
        if length < 0.35:
            continue
        nx = -dy / length
        ny = dx / length
        n_steps = max(2, int(length / step_m) + 1)
        for s_idx in range(n_steps):
            t = (s_idx + 0.5) / n_steps
            bx = w.x1 + t * dx
            by = w.y1 + t * dy
            for sign in (-1.0, 1.0):
                cx = round(bx + sign * offset_m * nx, 2)
                cy = round(by + sign * offset_m * ny, 2)
                if not (
                    margin <= cx <= floorplan.width_m - margin
                    and margin <= cy <= floorplan.height_m - margin
                ):
                    continue
                if any(_point_in_polygon(cx, cy, r.polygon) for r in forbidden):
                    continue
                if all((cx - ox) ** 2 + (cy - oy) ** 2 > 0.32**2 for ox, oy in candidates):
                    candidates.append((cx, cy))

    return candidates


def _snap_near_point(
    x: float, y: float, candidates: Iterable[tuple[float, float]]
) -> tuple[float, float]:
    return min(candidates, key=lambda c: (c[0] - x) ** 2 + (c[1] - y) ** 2)


def _refine_node_along_wall(
    floorplan: FloorplanGeometry,
    base_nodes: list[RouterNode],
    cand_x: float,
    cand_y: float,
    band_ghz: float,
    packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    corners: np.ndarray,
) -> tuple[float, float]:
    """Use SciPy scalar optimization to nudge a candidate slightly along its nearest wall."""
    if not floorplan.walls:
        return cand_x, cand_y

    # Find nearest wall segment
    best_w = min(
        floorplan.walls,
        key=lambda w: _distance_to_nearest_wall(
            cand_x,
            cand_y,
            FloorplanGeometry(
                id="tmp",
                name="tmp",
                width_m=floorplan.width_m,
                height_m=floorplan.height_m,
                walls=[w],
                doors=[],
                rooms=[],
                constraints=floorplan.constraints,
            ),
        ),
    )
    dx = best_w.x2 - best_w.x1
    dy = best_w.y2 - best_w.y1
    length = math.hypot(dx, dy)
    if length < 0.5:
        return cand_x, cand_y
    ux, uy = dx / length, dy / length
    forbidden = _forbidden_rooms(floorplan)
    ax, ay, bx, by, losses = packed
    targets = floorplan.constraints.priority_targets
    if not targets:
        return cand_x, cand_y
    tx_arr = np.array([t.x for t in targets], dtype=np.float32)
    ty_arr = np.array([t.y for t in targets], dtype=np.float32)
    req_arr = np.array([t.min_rssi_dbm for t in targets], dtype=np.float32)

    def objective(shift: float) -> float:
        nx = cand_x + shift * ux
        ny = cand_y + shift * uy
        if not (0.18 <= nx <= floorplan.width_m - 0.18 and 0.18 <= ny <= floorplan.height_m - 0.18):
            return 1e6
        if any(_point_in_polygon(nx, ny, r.polygon) for r in forbidden):
            return 1e6
        if _distance_to_nearest_wall(nx, ny, floorplan) > GATE4_MAX_WALL_DIST_M:
            return 1e6
        nr = _compute_node_rssi_points(
            nx, ny, 20.0, tx_arr, ty_arr, ax, ay, bx, by, losses, corners, band_ghz
        )
        min_margin = float(np.min(nr - req_arr))
        avg_margin = float(np.mean(nr - req_arr))
        return -(min_margin * 2.0 + avg_margin * 0.5)

    res = minimize_scalar(objective, bounds=(-0.6, 0.6), method="bounded")
    if res.success and res.fun < objective(0.0):
        return round(cand_x + float(res.x) * ux, 2), round(cand_y + float(res.x) * uy, 2)
    return cand_x, cand_y


def optimize_local(
    floorplan: FloorplanGeometry, band_ghz: float = 5.0
) -> list[OptimizeStepEvent]:
    """Deterministic single-router placement optimizer with before/after verification trace.

    Steps:
      1. Baseline single Wi-Fi router at its starting position
      2. Wall-snapped single-router placement optimization maximizing coverage & priority targets
      3. Final completion summary
    """
    events: list[OptimizeStepEvent] = []
    ont_x, ont_y = floorplan.constraints.fixed_ont
    baseline_router = RouterNode(
        id="router-primary",
        label="Wi-Fi Router",
        x=ont_x,
        y=ont_y,
        is_primary=True,
        tx_power_dbm=20.0,
        band_ghz=band_ghz,
    )

    packed = _pack_segments(floorplan, band_ghz)
    corners = _extract_diffraction_corners(floorplan, band_ghz)
    ax, ay, bx, by, losses = packed

    # --- Step 1: Baseline single Wi-Fi router ---
    base_sc, _, base_targets = verify_layout(floorplan, [baseline_router], band_ghz)
    worst_tm = min(base_targets, key=lambda t: t.rssi_dbm) if base_targets else None
    if worst_tm is not None:
        base_msg = (
            f"Baseline router at ({ont_x:.1f}m, {ont_y:.1f}m): "
            f"{worst_tm.room_name} drops to {worst_tm.rssi_dbm:.1f} dBm ({worst_tm.est_mbps:.0f} Mbps); "
            f"habitable coverage {base_sc.habitable_coverage_pct:.1f}% (dead zones {base_sc.dead_zone_pct:.1f}%)."
        )
    else:
        base_msg = f"Baseline router coverage: {base_sc.habitable_coverage_pct:.1f}%."

    events.append(
        OptimizeStepEvent(
            step=1,
            phase="baseline",
            message=base_msg,
            status="pass" if base_sc.all_passed else "fail",
            candidate_nodes=[baseline_router],
            scorecard=base_sc,
            engine_used="local-verifier",
        )
    )

    # --- Step 2: Wall-Snapped Single-Router Optimization ---
    candidates = _generate_wall_candidates(floorplan)
    if not candidates:
        candidates = [(round(floorplan.width_m * 0.5, 2), round(floorplan.height_m * 0.5, 2))]

    cand_arr = np.asarray(candidates, dtype=np.float32)
    cx_all = cand_arr[:, 0]
    cy_all = cand_arr[:, 1]

    # Precompute coarse habitable grid for fast candidate screening
    coarse_w, coarse_h = 36, 27
    _, _, hab_coarse = _evaluate_grid(
        floorplan, [baseline_router], band_ghz, coarse_w, coarse_h, packed=packed, corners=corners
    )
    xs_c = np.linspace(
        0.5 * floorplan.width_m / coarse_w,
        floorplan.width_m * (1.0 - 0.5 / coarse_w),
        coarse_w,
        dtype=np.float32,
    )
    ys_c = np.linspace(
        0.5 * floorplan.height_m / coarse_h,
        floorplan.height_m * (1.0 - 0.5 / coarse_h),
        coarse_h,
        dtype=np.float32,
    )
    gxc, gyc = np.meshgrid(xs_c, ys_c)
    hab_x = gxc[hab_coarse]
    hab_y = gyc[hab_coarse]

    targets = floorplan.constraints.priority_targets
    tx_arr = np.array([t.x for t in targets], dtype=np.float32)
    ty_arr = np.array([t.y for t in targets], dtype=np.float32)
    req_arr = np.array([t.min_rssi_dbm for t in targets], dtype=np.float32)

    ranked_candidates: list[tuple[float, int]] = []
    for idx in range(len(candidates)):
        nx, ny = float(cx_all[idx]), float(cy_all[idx])
        hab_r = _compute_node_rssi_points(
            nx, ny, 20.0, hab_x, hab_y, ax, ay, bx, by, losses, corners, band_ghz
        )
        cov = float(np.mean(hab_r >= GATE2_RSSI_THRESHOLD_DBM))
        dead = float(np.mean(hab_r < DEAD_ZONE_THRESHOLD_DBM))
        if targets:
            tr = _compute_node_rssi_points(
                nx, ny, 20.0, tx_arr, ty_arr, ax, ay, bx, by, losses, corners, band_ghz
            )
            min_m = float(np.min(tr - req_arr))
            avg_m = float(np.mean(tr - req_arr))
        else:
            min_m = 5.0
            avg_m = 5.0
        score = (
            cov * 100.0
            - dead * 30.0
            + min(min_m, 8.0) * 4.0
            + avg_m * 0.8
            + (25.0 if min_m >= 0.0 and cov >= 0.92 else 0.0)
        )
        ranked_candidates.append((score, idx))

    ranked_candidates.sort(key=lambda item: item[0], reverse=True)

    def rank_scorecard(sc: VerificationScorecard) -> tuple[int, float]:
        passed_gates = sum(1 for g in sc.gates if g.passed)
        return (
            1 if sc.all_passed else 0,
            passed_gates * 100.0
            + sc.habitable_coverage_pct * 1.5
            - sc.dead_zone_pct * 0.8
            + sc.min_target_rssi_dbm * 0.6,
        )

    best_router = baseline_router
    best_sc = base_sc
    best_rank = rank_scorecard(base_sc)

    for _, idx in ranked_candidates[:10]:
        rx, ry = _refine_node_along_wall(
            floorplan, [], float(cx_all[idx]), float(cy_all[idx]), band_ghz, packed, corners
        )
        cand_router = RouterNode(
            id="router-primary",
            label="Wi-Fi Router",
            x=rx,
            y=ry,
            is_primary=True,
            tx_power_dbm=20.0,
            band_ghz=band_ghz,
        )
        sc, _, _ = verify_layout(floorplan, [cand_router], band_ghz)
        rk = rank_scorecard(sc)
        if rk > best_rank:
            best_rank = rk
            best_router = cand_router
            best_sc = sc

    best_nodes = [best_router]
    if best_sc.all_passed:
        opt_msg = (
            f"Optimized Wi-Fi Router placement at ({best_router.x:.1f}m, {best_router.y:.1f}m): "
            f"PASSED all 4 gates! Habitable coverage {best_sc.habitable_coverage_pct:.1f}%, "
            f"avg target {best_sc.avg_target_mbps:.0f} Mbps."
        )
    else:
        failed_names = ", ".join(g.name for g in best_sc.gates if not g.passed)
        opt_msg = (
            f"Best single-router placement at ({best_router.x:.1f}m, {best_router.y:.1f}m): "
            f"Coverage {base_sc.habitable_coverage_pct:.1f}% -> {best_sc.habitable_coverage_pct:.1f}%, "
            f"avg target {best_sc.avg_target_mbps:.0f} Mbps (remaining: {failed_names})."
        )

    events.append(
        OptimizeStepEvent(
            step=2,
            phase="optimized_router",
            message=opt_msg,
            status="pass" if best_sc.all_passed else "info",
            candidate_nodes=best_nodes,
            scorecard=best_sc,
            engine_used="local-verifier",
        )
    )

    # --- Step 3: Completion summary ---
    events.append(
        OptimizeStepEvent(
            step=3,
            phase="complete",
            message=(
                f"Optimization complete: Coverage {base_sc.habitable_coverage_pct:.1f}% -> "
                f"{best_sc.habitable_coverage_pct:.1f}% | Avg Target Speed "
                f"{base_sc.avg_target_mbps:.0f} Mbps -> {best_sc.avg_target_mbps:.0f} Mbps "
                f"({'4/4 GATES PASSED' if best_sc.all_passed else 'BEST SINGLE-ROUTER SPOT'})."
            ),
            status="done",
            candidate_nodes=best_nodes,
            scorecard=best_sc,
            engine_used="local-verifier",
        )
    )
    return events


# ---------------------------------------------------------------------------
# Compact Self-Contained Verifier Script for Managed Agent Remote Sandbox
# ---------------------------------------------------------------------------

_COMPACT_VERIFIER_SOURCE = '''"""Compact 5-Gate DeadZone RF Verifier (exact parity with backend/rf_engine.py)."""
import math, numpy as np

WALL_LOSS = {
    "reinforced_concrete_shelter": {2.4: 18.0, 5.0: 28.0, 6.0: 35.0},
    "structural_concrete": {2.4: 11.0, 5.0: 16.0, 6.0: 21.0},
    "brick": {2.4: 6.0, 5.0: 10.0, 6.0: 14.0},
    "drywall": {2.4: 2.5, 5.0: 3.5, 6.0: 5.0},
    "glass": {2.4: 3.5, 5.0: 6.0, 6.0: 8.5},
}
DOOR_LOSS = {"open": {2.4: 0.3, 5.0: 0.5, 6.0: 0.7}, "closed": {2.4: 3.0, 5.0: 4.5, 6.0: 6.0}}

def _bl(tbl, f): return tbl[min(tbl, key=lambda k: abs(k - f))]

def _seg_loss(tx, ty, rx, ry, segs, eps=1e-3):
    if not len(segs) or not len(rx): return np.zeros(len(rx))
    ax, ay, bx, by, ls = segs.T
    dx, dy = (rx - tx)[:, None], (ry - ty)[:, None]
    sx, sy = (bx - ax)[None, :], (by - ay)[None, :]
    px, py = (ax - tx)[None, :], (ay - ty)[None, :]
    den = dx * sy - dy * sx; ok = np.abs(den) > 1e-9; sd = np.where(ok, den, 1.0)
    u = (px * sy - py * sx) / sd; v = (px * dy - py * dx) / sd
    return (ok & (u > eps) & (u < 1 - eps) & (v >= -1e-4) & (v <= 1 + 1e-4)).astype(float) @ ls

def _fspl(d, f): return 20 * math.log10(f * 1000) - 27.55 + 21.0 * np.log10(np.maximum(d, 0.5))

def rssi_points(tx, ty, pwr, rx, ry, segs, corners, f=5.0):
    dd = np.hypot(rx - tx, ry - ty); wl = _seg_loss(tx, ty, rx, ry, segs)
    best = pwr - (_fspl(dd, f) + wl); sh = np.flatnonzero(wl > 8.0)
    if len(corners) and len(sh):
        cx, cy = corners[:, 0], corners[:, 1]; dtc = np.hypot(cx - tx, cy - ty)
        ltc = _seg_loss(tx, ty, cx, cy, segs, 0.02); lam = 0.3 / max(f, 0.5)
        for k in np.flatnonzero(ltc < 24.0):
            dcr = np.hypot(rx[sh] - cx[k], ry[sh] - cy[k]); dt = dtc[k] + dcr
            nu = np.sqrt(2.0 * np.maximum(dt - dd[sh], 0.0) / lam)
            ke = 6.9 + 10.0 * np.log10(np.sqrt(np.maximum(nu - 0.1, 0.0) ** 2 + 1.0) + np.maximum(nu - 0.1, 0.0))
            lcr = _seg_loss(cx[k], cy[k], rx[sh], ry[sh], segs, 0.02)
            best[sh] = np.maximum(best[sh], pwr - (_fspl(dt, f) + ltc[k] + lcr + ke))
    return best

def pip(px, py, poly):
    ins = np.zeros(len(px), dtype=bool); j = len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        ins ^= ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi); j = i
    return ins

def verify_5gates(fp, nodes, f=5.0):
    segs = np.array([[w["x1"], w["y1"], w["x2"], w["y2"], _bl(WALL_LOSS[w["material"]], f)] for w in fp["walls"]]
                  + [[d["x1"], d["y1"], d["x2"], d["y2"], _bl(DOOR_LOSS["open" if d["is_open"] else "closed"], f)] for d in fp["doors"]], dtype=float)
    raw_c = [(x, y, _bl(WALL_LOSS[w["material"]], f)) for w in fp["walls"] if _bl(WALL_LOSS[w["material"]], f) >= 6.0
             for x, y in ((w["x1"], w["y1"]), (w["x2"], w["y2"]))
             if not ((x <= 0.15 or x >= fp["width_m"] - 0.15) and (y <= 0.15 or y >= fp["height_m"] - 0.15))]
    corners = []
    for x, y, _ in sorted(raw_c, key=lambda c: -c[2]):
        if all((x - cx) ** 2 + (y - cy) ** 2 > 0.0625 for cx, cy in corners): corners.append((x, y))
    corners = np.array(corners[:16], dtype=float) if corners else np.zeros((0, 2))
    xs = np.linspace(0.5 * fp["width_m"] / 96, fp["width_m"] * (1 - 0.5 / 96), 96)
    ys = np.linspace(0.5 * fp["height_m"] / 72, fp["height_m"] * (1 - 0.5 / 72), 72)
    gx, gy = np.meshgrid(xs, ys); fx, fy = gx.ravel(), gy.ravel()
    grid = np.max([rssi_points(n["x"], n["y"], n.get("tx_power_dbm", 20.0), fx, fy, segs, corners, f) for n in nodes], axis=0)
    fnames = {z.lower() for z in fp["constraints"]["forbidden_zones"]}
    frooms = [r for r in fp["rooms"] if r["name"].lower() in fnames or r.get("is_forbidden_default")]
    fmask = np.zeros(len(fx), dtype=bool)
    for r in frooms: fmask |= pip(fx, fy, r["polygon"])
    hab = grid[~fmask]; cov = float(np.mean(hab >= -67.0) * 100.0)
    ts = fp["constraints"]["priority_targets"]
    tx, ty = np.array([t["x"] for t in ts]), np.array([t["y"] for t in ts])
    tr = np.max([rssi_points(n["x"], n["y"], n.get("tx_power_dbm", 20.0), tx, ty, segs, corners, f) for n in nodes], axis=0) if ts else np.array([])
    g1 = all(float(r) >= t.get("min_rssi_dbm", -62.0) for r, t in zip(tr, ts))
    g2 = cov >= 92.0
    def wdist(x, y): return min(math.hypot(x - (w["x1"] + max(0.0, min(1.0, ((x - w["x1"]) * (w["x2"] - w["x1"]) + (y - w["y1"]) * (w["y2"] - w["y1"])) / max((w["x2"] - w["x1"])**2 + (w["y2"] - w["y1"])**2, 1e-9))) * (w["x2"] - w["x1"])), y - (w["y1"] + max(0.0, min(1.0, ((x - w["x1"]) * (w["x2"] - w["x1"]) + (y - w["y1"]) * (w["y2"] - w["y1"])) / max((w["x2"] - w["x1"])**2 + (w["y2"] - w["y1"])**2, 1e-9))) * (w["y2"] - w["y1"]))) for w in fp["walls"])
    g3 = all(0 <= n["x"] <= fp["width_m"] and 0 <= n["y"] <= fp["height_m"] and wdist(n["x"], n["y"]) <= 0.65 and not any(pip(np.array([n["x"]]), np.array([n["y"]]), r["polygon"])[0] for r in frooms) for n in nodes)
    g4 = bool(np.all(np.isfinite(grid))) and all(0.0 <= n.get("tx_power_dbm", 20.0) <= 23.0 for n in nodes)
    return {"all_passed": all([g1, g2, g3, g4]), "gates": [g1, g2, g3, g4], "coverage_pct": round(cov, 1), "min_target_rssi": round(float(np.min(tr)), 1) if len(tr) else 0.0}
'''


def get_compact_verifier_source() -> str:
    """Return a self-contained ~60-line Python verifier script for the Managed Agent sandbox."""
    return _COMPACT_VERIFIER_SOURCE
