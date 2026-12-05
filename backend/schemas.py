"""Shared Pydantic v2 API contract for DeadZone."""

from typing import Literal

from pydantic import BaseModel, Field

WallMaterial = Literal[
    "reinforced_concrete_shelter",
    "structural_concrete",
    "brick",
    "drywall",
    "glass",
]


class WallSegment(BaseModel):
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    material: WallMaterial
    thickness_m: float = 0.15


class DoorSegment(BaseModel):
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    is_open: bool = True
    label: str = ""


class RoomPolygon(BaseModel):
    id: str
    name: str
    polygon: list[tuple[float, float]]
    is_forbidden_default: bool = False
    center: tuple[float, float]


class RouterNode(BaseModel):
    id: str
    label: str
    x: float
    y: float
    is_primary: bool = False
    tx_power_dbm: float = 20.0
    band_ghz: float = 5.0


class PriorityTarget(BaseModel):
    id: str
    room_name: str
    x: float
    y: float
    min_rssi_dbm: float = -62.0
    usage: str = "Video Call"


class FloorplanConstraints(BaseModel):
    fixed_ont: tuple[float, float]
    priority_targets: list[PriorityTarget] = Field(default_factory=list)
    forbidden_zones: list[str] = Field(default_factory=list)
    max_nodes: int = 1


class FloorplanGeometry(BaseModel):
    id: str
    name: str
    width_m: float
    height_m: float
    walls: list[WallSegment]
    doors: list[DoorSegment]
    rooms: list[RoomPolygon]
    constraints: FloorplanConstraints
    underlay_image_url: str | None = None


class GateResult(BaseModel):
    gate_id: int
    name: str
    passed: bool
    detail: str
    measured_value: str
    threshold: str


class VerificationScorecard(BaseModel):
    all_passed: bool
    gates: list[GateResult]
    habitable_coverage_pct: float
    dead_zone_pct: float
    avg_target_mbps: float
    min_target_rssi_dbm: float


class BackhaulLink(BaseModel):
    from_id: str
    to_id: str
    rssi_dbm: float
    status: Literal["EXCELLENT", "GOOD", "WEAK", "FAILED"]


class TargetMetrics(BaseModel):
    target_id: str
    room_name: str
    rssi_dbm: float
    est_mbps: float
    passed: bool


class SimulateRequest(BaseModel):
    floorplan: FloorplanGeometry
    nodes: list[RouterNode]
    band_ghz: float = 5.0
    grid_width: int = 120
    grid_height: int = 90


class SimulationResponse(BaseModel):
    grid_width: int
    grid_height: int
    rssi_grid: list[list[float]]
    best_node_grid: list[list[int]]
    scorecard: VerificationScorecard
    backhaul_links: list[BackhaulLink]
    target_metrics: list[TargetMetrics]
    compute_ms: float


class OptimizeRequest(BaseModel):
    floorplan: FloorplanGeometry
    band_ghz: float = 5.0
    previous_interaction_id: str | None = None
    user_instruction: str | None = None
    use_managed_agent: bool = True


class OptimizeStepEvent(BaseModel):
    step: int
    phase: str
    message: str
    status: Literal["info", "fail", "pass", "done"]
    candidate_nodes: list[RouterNode] | None = None
    scorecard: VerificationScorecard | None = None
    interaction_id: str | None = None
    engine_used: str | None = None


class VoiceCommandRequest(BaseModel):
    floorplan: FloorplanGeometry
    current_nodes: list[RouterNode]
    band_ghz: float = 5.0
    text: str | None = None
    previous_interaction_id: str | None = None


class VoiceCommandResponse(BaseModel):
    transcript: str
    route: Literal["instant_tweak", "reoptimize", "query"]
    summary_text: str
    updated_band_ghz: float | None = None
    toggled_doors: dict[str, bool] | None = None
    updated_constraints: FloorplanConstraints | None = None
    updated_nodes: list[RouterNode] | None = None
    tts_audio_base64: str | None = None
    tts_mime_type: str = "audio/wav"


class PresetSummary(BaseModel):
    id: str
    name: str
    subtitle: str
    area_sqm: float


class SampleFloorplanInfo(BaseModel):
    filename: str
    label: str
    url: str
