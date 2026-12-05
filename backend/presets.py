"""Built-in Singapore architectural floorplan presets for DeadZone.

Presets:
  1. hdb-4room-bto     — 4-Room HDB BTO (12.0m x 9.0m, ~93 sqm) with central
                         reinforced concrete Household Shelter (bomb shelter)
  2. hdb-5room-study   — 5-Room HDB Resale + Study Corridor (14.0m x 9.5m, ~113 sqm)
"""

from __future__ import annotations

from backend.schemas import (
    DoorSegment,
    FloorplanConstraints,
    FloorplanGeometry,
    PresetSummary,
    PriorityTarget,
    RoomPolygon,
    WallSegment,
)


def _hdb_4room_bto() -> FloorplanGeometry:
    """Authentic 4-Room HDB BTO — Bangkit Breeze (12.0m x 8.8m, ~93 sqm).

    Aligned pixel-for-pixel to `/sample_floorplans/hdb_4room_bangkit_breeze.jpg`
    (1024x752, aspect ratio 1.3617 -> 12.0m x 8.8m).

    Layout:
      - Living & Dining:   x=0.43..6.38, y=1.75..5.92 (ONT on Living left wall x=0.85, y=3.3)
      - Household Shelter: x=0.43..1.74, y=5.25..7.45 (300mm reinforced concrete bomb shelter!)
      - Kitchen:           x=3.55..6.26, y=5.92..8.27
      - Service Yard:      x=6.26..7.55, y=6.13..8.27
      - Hallway:           x=6.38..7.78, y=3.48..4.53
      - Bath 1 & Bath 2:   x=6.38..10.29, y=4.53..6.13 (forbidden zones)
      - Air-Con Ledge:     x=8.09..10.37, y=6.13..7.26 (forbidden exterior)
      - Bedroom 2:         x=3.60..6.26, y=0.59..3.48
      - Study / Bed 3:     x=6.26..8.87, y=0.59..3.48
      - Master Bedroom:    x=8.87..11.57, y=0.59..4.53 (plus corridor foyer x=7.78..8.87, y=3.48..4.53)

    RF story:
      - Single ONT router at (0.85, 3.3) delivers strong Living/Dining Wi-Fi, while
        the Household Shelter casts a deep concrete shadow below and Study / Master
        Bedroom sit behind 2-3 precast concrete/brick walls -> deep red dead zones.
      - Naive repeater placed inside Master Bedroom fails Gate 3 wireless backhaul
        (< -58 dBm) through the bedroom walls.
      - A single hallway relay in the open corridor (~7.5-9.1, 4.0-4.3) has clear
        LOS back to the ONT and clean doorway paths into Study and Master Bedroom
        -> passes all 5 gates!
    """
    walls = [
        # --- Outer structural concrete perimeter + glazed windows ---
        WallSegment(id="w-living-l", x1=0.43, y1=1.75, x2=0.43, y2=5.25, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-living-t1", x1=0.43, y1=1.75, x2=1.18, y2=1.75, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-living-win", x1=1.18, y1=1.75, x2=2.78, y2=1.75, material="glass", thickness_m=0.08),
        WallSegment(id="w-living-t2", x1=2.78, y1=1.75, x2=3.55, y2=1.75, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-bed2-l-ext", x1=3.55, y1=0.59, x2=3.55, y2=1.75, material="structural_concrete", thickness_m=0.22),
        # Top bedroom exterior wall + 3 bedroom windows
        WallSegment(id="w-top-1", x1=3.55, y1=0.59, x2=3.93, y2=0.59, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-win-bed2", x1=3.93, y1=0.59, x2=5.52, y2=0.59, material="glass", thickness_m=0.08),
        WallSegment(id="w-top-2", x1=5.52, y1=0.59, x2=6.98, y2=0.59, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-win-bed3", x1=6.98, y1=0.59, x2=8.58, y2=0.59, material="glass", thickness_m=0.08),
        WallSegment(id="w-top-3", x1=8.58, y1=0.59, x2=9.38, y2=0.59, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-win-master", x1=9.38, y1=0.59, x2=10.97, y2=0.59, material="glass", thickness_m=0.08),
        WallSegment(id="w-top-4", x1=10.97, y1=0.59, x2=11.57, y2=0.59, material="structural_concrete", thickness_m=0.20),
        # Right exterior wall (Master Bedroom + step-in + Master Bath)
        WallSegment(id="w-master-r", x1=11.57, y1=0.59, x2=11.57, y2=4.53, material="structural_concrete", thickness_m=0.22),
        WallSegment(id="w-master-b-ext", x1=10.29, y1=4.53, x2=11.57, y2=4.53, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-bath2-r", x1=10.29, y1=4.53, x2=10.29, y2=6.13, material="structural_concrete", thickness_m=0.20),
        # Bottom exterior of Bath 1 & Bath 2 (facing Air-Con Ledge)
        WallSegment(id="w-bath-b", x1=6.38, y1=6.13, x2=10.29, y2=6.13, material="structural_concrete", thickness_m=0.18),
        # Service Yard right louvered window & Kitchen/Yard bottom wall
        WallSegment(id="w-yard-r", x1=7.55, y1=6.13, x2=7.55, y2=8.27, material="glass", thickness_m=0.08),
        WallSegment(id="w-kit-b", x1=3.55, y1=8.27, x2=7.55, y2=8.27, material="structural_concrete", thickness_m=0.20),
        # Kitchen left exterior wall & Main Entrance wall
        WallSegment(id="w-kit-l", x1=3.55, y1=5.92, x2=3.55, y2=8.27, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-entry-b1", x1=1.74, y1=7.45, x2=2.09, y2=7.45, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w-entry-b2", x1=3.19, y1=7.45, x2=3.55, y2=7.45, material="structural_concrete", thickness_m=0.20),

        # --- HDB Household Shelter (300mm reinforced concrete bomb shelter — 28 dB @ 5GHz!) ---
        WallSegment(id="w-shelter-l", x1=0.43, y1=5.25, x2=0.43, y2=7.45, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w-shelter-t", x1=0.43, y1=5.25, x2=1.74, y2=5.25, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w-shelter-b", x1=0.43, y1=7.45, x2=1.74, y2=7.45, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w-shelter-r1", x1=1.74, y1=5.25, x2=1.74, y2=5.85, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w-shelter-r2", x1=1.74, y1=6.49, x2=1.74, y2=7.45, material="reinforced_concrete_shelter", thickness_m=0.30),

        # --- Interior partitions (Bedrooms, Hallway, Baths, Service Yard) ---
        WallSegment(id="w-tv-wall", x1=3.60, y1=1.75, x2=3.60, y2=3.48, material="structural_concrete", thickness_m=0.16),
        WallSegment(id="w-bed2-b", x1=3.60, y1=3.48, x2=5.37, y2=3.48, material="brick", thickness_m=0.14),
        WallSegment(id="w-bed2-bed3", x1=6.26, y1=0.59, x2=6.26, y2=3.48, material="brick", thickness_m=0.14),
        WallSegment(id="w-bed3-b", x1=7.14, y1=3.48, x2=8.87, y2=3.48, material="brick", thickness_m=0.14),
        WallSegment(id="w-bed3-master", x1=8.87, y1=0.59, x2=8.87, y2=3.48, material="brick", thickness_m=0.14),
        # Bath 1 thick concrete shaft wall & Service Yard partition
        WallSegment(id="w-bath1-l", x1=6.38, y1=4.53, x2=6.38, y2=6.13, material="structural_concrete", thickness_m=0.22),
        WallSegment(id="w-yard-l1", x1=6.26, y1=6.13, x2=6.26, y2=6.41, material="brick", thickness_m=0.12),
        WallSegment(id="w-yard-l2", x1=6.26, y1=7.92, x2=6.26, y2=8.27, material="brick", thickness_m=0.12),
        # Bath 1 & Bath 2 top corridor wall (Bath 1 door x=6.56..7.46, Bath 2 door x=8.66..9.47)
        WallSegment(id="w-bath-t1", x1=6.38, y1=4.53, x2=6.56, y2=4.53, material="brick", thickness_m=0.14),
        WallSegment(id="w-bath-t2", x1=7.46, y1=4.53, x2=8.66, y2=4.53, material="brick", thickness_m=0.14),
        WallSegment(id="w-bath-t3", x1=9.47, y1=4.53, x2=10.29, y2=4.53, material="brick", thickness_m=0.14),
        WallSegment(id="w-bath-mid", x1=8.19, y1=4.53, x2=8.19, y2=6.13, material="brick", thickness_m=0.14),
    ]

    doors = [
        DoorSegment(id="door-bed2", x1=5.37, y1=3.48, x2=6.18, y2=3.48, is_open=True, label="Bedroom 2 Door"),
        DoorSegment(id="door-study", x1=6.36, y1=3.48, x2=7.14, y2=3.48, is_open=True, label="Study Door"),
        DoorSegment(id="door-master", x1=7.78, y1=3.48, x2=7.78, y2=4.53, is_open=True, label="Master Bedroom Door"),
        DoorSegment(id="door-bath", x1=6.56, y1=4.53, x2=7.46, y2=4.53, is_open=False, label="Common Bath Door"),
        DoorSegment(id="door-bath2", x1=8.66, y1=4.53, x2=9.47, y2=4.53, is_open=False, label="Master Bath Door"),
        DoorSegment(id="door-shelter", x1=1.74, y1=5.85, x2=1.74, y2=6.49, is_open=False, label="Shelter Blast Door"),
        DoorSegment(id="door-main", x1=2.09, y1=7.45, x2=3.19, y2=7.45, is_open=False, label="Main Entrance Door"),
    ]

    rooms = [
        RoomPolygon(
            id="room-living",
            name="Living & Dining",
            polygon=[
                (0.43, 1.75),
                (3.60, 1.75),
                (3.60, 3.48),
                (6.38, 3.48),
                (6.38, 5.92),
                (3.55, 5.92),
                (3.55, 7.45),
                (1.74, 7.45),
                (1.74, 5.25),
                (0.43, 5.25),
            ],
            is_forbidden_default=False,
            center=(3.3, 4.3),
        ),
        RoomPolygon(
            id="room-kitchen",
            name="Kitchen",
            polygon=[(3.55, 5.92), (6.26, 5.92), (6.26, 8.27), (3.55, 8.27)],
            is_forbidden_default=False,
            center=(4.9, 7.1),
        ),
        RoomPolygon(
            id="room-yard",
            name="Service Yard",
            polygon=[(6.26, 6.13), (7.55, 6.13), (7.55, 8.27), (6.26, 8.27)],
            is_forbidden_default=False,
            center=(6.9, 7.2),
        ),
        RoomPolygon(
            id="room-shelter",
            name="Household Shelter",
            polygon=[(0.43, 5.25), (1.74, 5.25), (1.74, 7.45), (0.43, 7.45)],
            is_forbidden_default=True,
            center=(1.08, 6.35),
        ),
        RoomPolygon(
            id="room-hallway",
            name="Hallway",
            polygon=[(6.38, 3.48), (7.78, 3.48), (7.78, 4.53), (6.38, 4.53)],
            is_forbidden_default=False,
            center=(7.08, 4.0),
        ),
        RoomPolygon(
            id="room-bath1",
            name="Bath 1",
            polygon=[(6.38, 4.53), (8.19, 4.53), (8.19, 6.13), (6.38, 6.13)],
            is_forbidden_default=True,
            center=(7.28, 5.33),
        ),
        RoomPolygon(
            id="room-bath2",
            name="Bath 2",
            polygon=[(8.19, 4.53), (10.29, 4.53), (10.29, 6.13), (8.19, 6.13)],
            is_forbidden_default=True,
            center=(9.24, 5.33),
        ),
        RoomPolygon(
            id="room-aircon",
            name="Air-Con Ledge",
            polygon=[(8.09, 6.13), (10.37, 6.13), (10.37, 7.26), (8.09, 7.26)],
            is_forbidden_default=True,
            center=(9.23, 6.7),
        ),
        RoomPolygon(
            id="room-bed2",
            name="Bedroom 2",
            polygon=[(3.60, 0.59), (6.26, 0.59), (6.26, 3.48), (3.60, 3.48)],
            is_forbidden_default=False,
            center=(4.93, 2.0),
        ),
        RoomPolygon(
            id="room-study",
            name="Study / Bed 3",
            polygon=[(6.26, 0.59), (8.87, 0.59), (8.87, 3.48), (6.26, 3.48)],
            is_forbidden_default=False,
            center=(7.56, 2.0),
        ),
        RoomPolygon(
            id="room-master",
            name="Master Bedroom",
            polygon=[
                (8.87, 0.59),
                (11.57, 0.59),
                (11.57, 4.53),
                (7.78, 4.53),
                (7.78, 3.48),
                (8.87, 3.48),
            ],
            is_forbidden_default=False,
            center=(10.2, 2.3),
        ),
    ]

    constraints = FloorplanConstraints(
        fixed_ont=(0.85, 3.3),
        priority_targets=[
            PriorityTarget(
                id="target-living",
                room_name="Living TV & Sofa",
                x=2.3,
                y=3.0,
                min_rssi_dbm=-62.0,
                usage="4K Streaming",
            ),
            PriorityTarget(
                id="target-study",
                room_name="Study Desk",
                x=7.6,
                y=2.1,
                min_rssi_dbm=-62.0,
                usage="Low-Latency Zoom",
            ),
            PriorityTarget(
                id="target-master",
                room_name="Master Bedroom",
                x=10.3,
                y=2.3,
                min_rssi_dbm=-62.0,
                usage="4K Video Call",
            ),
        ],
        forbidden_zones=["Household Shelter", "Bath 1", "Bath 2", "Air-Con Ledge"],
        max_nodes=1,
    )

    return FloorplanGeometry(
        id="hdb-4room-bto",
        name="4-Room HDB BTO (Bangkit Breeze)",
        width_m=12.0,
        height_m=8.8,
        walls=walls,
        doors=doors,
        rooms=rooms,
        constraints=constraints,
        underlay_image_url="/sample_floorplans/hdb_4room_bangkit_breeze.jpg",
    )


def _hdb_5room_study() -> FloorplanGeometry:
    """5-Room HDB Resale + Study Corridor (14.0m x 9.5m, ~113 sqm).

    Layout:
      - Living / Dining:  x=0..5.2, y=0..6.0 (ONT at x=0.35, y=2.6)
      - Kitchen & Yard:   x=0..5.2, y=6.0..9.5
      - Household Shelter: x=5.2..7.4, y=2.0..5.4 (reinforced concrete)
      - Long Corridor:    x=5.2..10.2, y=0..2.0 + x=7.4..10.2, y=2.0..5.4 (corridor stub)
      - Bath 1 & Bath 2:  x=5.2..8.6, y=6.0..9.5 (forbidden zones)
      - Study Room:       x=7.4..10.2, y=2.0..6.0 (wait: keep clean corridor along y=0..2.0)
      - Let's place Study (x=7.4..10.6, y=2.0..6.0), Bed 2 (x=10.6..14.0, y=0..4.5),
        Master Bedroom (x=10.6..14.0, y=4.5..9.5), and Bath 2 (x=8.6..10.6, y=6.0..9.5).
      - Corridor runs cleanly along y=0..2.0 from Living (x=5.2) all the way to Bed 2 (x=10.6),
        and turns down along x=9.8..10.6 to Master Bedroom door at y=4.7..5.7!
    """
    walls = [
        # Outer perimeter
        WallSegment(id="w5-top", x1=0.0, y1=0.0, x2=14.0, y2=0.0, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w5-bottom", x1=0.0, y1=9.5, x2=14.0, y2=9.5, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w5-left", x1=0.0, y1=0.0, x2=0.0, y2=9.5, material="structural_concrete", thickness_m=0.20),
        WallSegment(id="w5-right", x1=14.0, y1=0.0, x2=14.0, y2=9.5, material="structural_concrete", thickness_m=0.20),
        # Reinforced Concrete Household Shelter
        WallSegment(id="w5-sh-l", x1=5.2, y1=2.0, x2=5.2, y2=5.6, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w5-sh-r", x1=7.2, y1=2.0, x2=7.2, y2=5.6, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w5-sh-t", x1=5.2, y1=2.0, x2=7.2, y2=2.0, material="reinforced_concrete_shelter", thickness_m=0.30),
        WallSegment(id="w5-sh-b", x1=5.2, y1=5.6, x2=7.2, y2=5.6, material="reinforced_concrete_shelter", thickness_m=0.30),
        # Kitchen wall (doorway x=3.4..4.6)
        WallSegment(id="w5-kit-1", x1=0.0, y1=6.0, x2=3.4, y2=6.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-kit-2", x1=4.6, y1=6.0, x2=5.2, y2=6.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-kit-r", x1=5.2, y1=6.0, x2=5.2, y2=9.5, material="brick", thickness_m=0.14),
        # Study room (x=7.2..9.6, y=2.0..6.0) with door on top wall x=7.6..8.5
        WallSegment(id="w5-st-t1", x1=7.2, y1=2.0, x2=7.6, y2=2.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-st-t2", x1=8.5, y1=2.0, x2=9.6, y2=2.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-st-r", x1=9.6, y1=2.0, x2=9.6, y2=6.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-st-b", x1=7.2, y1=6.0, x2=9.6, y2=6.0, material="brick", thickness_m=0.14),
        # Bathrooms (x=5.2..10.6, y=6.0..9.5)
        WallSegment(id="w5-bath-t1", x1=5.2, y1=6.0, x2=6.0, y2=6.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-bath-t2", x1=6.8, y1=6.0, x2=7.2, y2=6.0, material="brick", thickness_m=0.14),
        WallSegment(id="w5-bath-mid", x1=7.8, y1=6.0, x2=7.8, y2=9.5, material="brick", thickness_m=0.14),
        WallSegment(id="w5-bath-top2", x1=9.6, y1=6.0, x2=10.6, y2=6.0, material="brick", thickness_m=0.14),
        # Bedroom corridor wall along x=10.6 (Bed 2 door y=0.9..1.9, Master door y=4.7..5.7)
        WallSegment(id="w5-bed-1", x1=10.6, y1=0.0, x2=10.6, y2=0.9, material="brick", thickness_m=0.14),
        WallSegment(id="w5-bed-2", x1=10.6, y1=1.9, x2=10.6, y2=4.7, material="brick", thickness_m=0.14),
        WallSegment(id="w5-bed-3", x1=10.6, y1=5.7, x2=10.6, y2=9.5, material="brick", thickness_m=0.14),
        # Divider between Bedroom 2 and Master Bedroom
        WallSegment(id="w5-bed-div", x1=10.6, y1=4.5, x2=14.0, y2=4.5, material="brick", thickness_m=0.14),
    ]

    doors = [
        DoorSegment(id="door5-study", x1=7.6, y1=2.0, x2=8.5, y2=2.0, is_open=True, label="Study Door"),
        DoorSegment(id="door5-bed2", x1=10.6, y1=0.9, x2=10.6, y2=1.9, is_open=True, label="Bedroom 2 Door"),
        DoorSegment(id="door5-master", x1=10.6, y1=4.7, x2=10.6, y2=5.7, is_open=True, label="Master Bedroom Door"),
        DoorSegment(id="door5-kitchen", x1=3.4, y1=6.0, x2=4.6, y2=6.0, is_open=True, label="Kitchen Entrance"),
        DoorSegment(id="door5-bath", x1=6.0, y1=6.0, x2=6.8, y2=6.0, is_open=False, label="Common Bath Door"),
    ]

    rooms = [
        RoomPolygon(
            id="r5-living",
            name="Living & Dining",
            polygon=[(0.0, 0.0), (5.2, 0.0), (5.2, 6.0), (0.0, 6.0)],
            is_forbidden_default=False,
            center=(2.6, 3.0),
        ),
        RoomPolygon(
            id="r5-kitchen",
            name="Kitchen & Yard",
            polygon=[(0.0, 6.0), (5.2, 6.0), (5.2, 9.5), (0.0, 9.5)],
            is_forbidden_default=False,
            center=(2.6, 7.75),
        ),
        RoomPolygon(
            id="r5-shelter",
            name="Household Shelter",
            polygon=[(5.2, 2.0), (7.2, 2.0), (7.2, 5.6), (5.2, 5.6)],
            is_forbidden_default=True,
            center=(6.2, 3.8),
        ),
        RoomPolygon(
            id="r5-corridor",
            name="Long Corridor",
            polygon=[(5.2, 0.0), (10.6, 0.0), (10.6, 6.0), (9.6, 6.0), (9.6, 2.0), (5.2, 2.0)],
            is_forbidden_default=False,
            center=(7.9, 1.0),
        ),
        RoomPolygon(
            id="r5-study",
            name="Study Room",
            polygon=[(7.2, 2.0), (9.6, 2.0), (9.6, 6.0), (7.2, 6.0)],
            is_forbidden_default=False,
            center=(8.4, 4.0),
        ),
        RoomPolygon(
            id="r5-bath1",
            name="Bath 1",
            polygon=[(5.2, 6.0), (7.8, 6.0), (7.8, 9.5), (5.2, 9.5)],
            is_forbidden_default=True,
            center=(6.5, 7.75),
        ),
        RoomPolygon(
            id="r5-bath2",
            name="Bath 2",
            polygon=[(7.8, 6.0), (10.6, 6.0), (10.6, 9.5), (7.8, 9.5)],
            is_forbidden_default=True,
            center=(9.2, 7.75),
        ),
        RoomPolygon(
            id="r5-bed2",
            name="Bedroom 2",
            polygon=[(10.6, 0.0), (14.0, 0.0), (14.0, 4.5), (10.6, 4.5)],
            is_forbidden_default=False,
            center=(12.3, 2.25),
        ),
        RoomPolygon(
            id="r5-master",
            name="Master Bedroom",
            polygon=[(10.6, 4.5), (14.0, 4.5), (14.0, 9.5), (10.6, 9.5)],
            is_forbidden_default=False,
            center=(12.3, 7.0),
        ),
    ]

    constraints = FloorplanConstraints(
        fixed_ont=(0.35, 3.2),
        priority_targets=[
            PriorityTarget(
                id="t5-living",
                room_name="Living Area",
                x=3.0,
                y=2.6,
                min_rssi_dbm=-62.0,
                usage="4K Apple TV",
            ),
            PriorityTarget(
                id="t5-study",
                room_name="Study Desk",
                x=8.4,
                y=4.4,
                min_rssi_dbm=-62.0,
                usage="Cloud Dev & Zoom",
            ),
            PriorityTarget(
                id="t5-bed2",
                room_name="Bedroom 2",
                x=12.4,
                y=2.4,
                min_rssi_dbm=-62.0,
                usage="Gaming & Stream",
            ),
            PriorityTarget(
                id="t5-master",
                room_name="Master Bedroom",
                x=12.4,
                y=7.2,
                min_rssi_dbm=-62.0,
                usage="4K Video Call",
            ),
        ],
        forbidden_zones=["Household Shelter", "Bath 1", "Bath 2"],
        max_nodes=1,
    )

    return FloorplanGeometry(
        id="hdb-5room-study",
        name="5-Room HDB Resale + Study",
        width_m=14.0,
        height_m=9.5,
        walls=walls,
        doors=doors,
        rooms=rooms,
        constraints=constraints,
    )


_PRESET_BUILDERS = {
    "hdb-4room-bto": _hdb_4room_bto,
    "hdb-5room-study": _hdb_5room_study,
}

_PRESET_SUMMARIES = [
    PresetSummary(
        id="hdb-4room-bto",
        name="4-Room HDB BTO",
        subtitle="Bangkit Breeze · reinforced concrete shelter · 12m × 8.8m",
        area_sqm=93.0,
    ),
    PresetSummary(
        id="hdb-5room-study",
        name="5-Room HDB Resale + Study",
        subtitle="Concrete shelter + long brick corridor · 14m × 9.5m",
        area_sqm=113.0,
    ),
]


def get_preset_summaries() -> list[PresetSummary]:
    """Return metadata summaries for all built-in floorplan presets."""
    return [s.model_copy() for s in _PRESET_SUMMARIES]


def get_preset(preset_id: str) -> FloorplanGeometry:
    """Return a fresh FloorplanGeometry for the requested preset_id."""
    builder = _PRESET_BUILDERS.get(preset_id)
    if builder is None:
        valid = ", ".join(_PRESET_BUILDERS.keys())
        raise KeyError(f"Unknown preset_id '{preset_id}'. Valid presets: {valid}")
    return builder()
