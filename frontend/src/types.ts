// Shared TypeScript API contract for DeadZone (1:1 mirror of backend/schemas.py)

export type WallMaterial =
  | "reinforced_concrete_shelter"
  | "structural_concrete"
  | "brick"
  | "drywall"
  | "glass";

export interface WallSegment {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  material: WallMaterial;
  thickness_m: number;
}

export interface DoorSegment {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  is_open: boolean;
  label: string;
}

export interface RoomPolygon {
  id: string;
  name: string;
  polygon: [number, number][];
  is_forbidden_default: boolean;
  center: [number, number];
}

export interface RouterNode {
  id: string;
  label: string;
  x: number;
  y: number;
  is_primary: boolean;
  tx_power_dbm: number;
  band_ghz: number;
}

export interface PriorityTarget {
  id: string;
  room_name: string;
  x: number;
  y: number;
  min_rssi_dbm: number;
  usage: string;
}

export interface FloorplanConstraints {
  fixed_ont: [number, number];
  priority_targets: PriorityTarget[];
  forbidden_zones: string[];
  max_nodes: number;
}

export interface FloorplanGeometry {
  id: string;
  name: string;
  width_m: number;
  height_m: number;
  walls: WallSegment[];
  doors: DoorSegment[];
  rooms: RoomPolygon[];
  constraints: FloorplanConstraints;
  underlay_image_url?: string | null;
}

export interface GateResult {
  gate_id: number;
  name: string;
  passed: boolean;
  detail: string;
  measured_value: string;
  threshold: string;
}

export interface VerificationScorecard {
  all_passed: boolean;
  gates: GateResult[];
  habitable_coverage_pct: number;
  dead_zone_pct: number;
  avg_target_mbps: number;
  min_target_rssi_dbm: number;
}

export type BackhaulStatus = "EXCELLENT" | "GOOD" | "WEAK" | "FAILED";

export interface BackhaulLink {
  from_id: string;
  to_id: string;
  rssi_dbm: number;
  status: BackhaulStatus;
}

export interface TargetMetrics {
  target_id: string;
  room_name: string;
  rssi_dbm: number;
  est_mbps: number;
  passed: boolean;
}

export interface SimulateRequest {
  floorplan: FloorplanGeometry;
  nodes: RouterNode[];
  band_ghz?: number;
  grid_width?: number;
  grid_height?: number;
}

export interface SimulationResponse {
  grid_width: number;
  grid_height: number;
  rssi_grid: number[][];
  best_node_grid: number[][];
  scorecard: VerificationScorecard;
  backhaul_links: BackhaulLink[];
  target_metrics: TargetMetrics[];
  compute_ms: number;
}

export interface OptimizeRequest {
  floorplan: FloorplanGeometry;
  band_ghz?: number;
  previous_interaction_id?: string | null;
  user_instruction?: string | null;
  use_managed_agent?: boolean;
}

export type OptimizeStepStatus = "info" | "fail" | "pass" | "done";

export interface OptimizeStepEvent {
  step: number;
  phase: string;
  message: string;
  status: OptimizeStepStatus;
  candidate_nodes?: RouterNode[] | null;
  scorecard?: VerificationScorecard | null;
  interaction_id?: string | null;
  engine_used?: string | null;
}

export interface VoiceCommandRequest {
  floorplan: FloorplanGeometry;
  current_nodes: RouterNode[];
  band_ghz?: number;
  text?: string | null;
  previous_interaction_id?: string | null;
}

export type VoiceCommandRoute = "instant_tweak" | "reoptimize" | "query";

export interface VoiceCommandResponse {
  transcript: string;
  route: VoiceCommandRoute;
  summary_text: string;
  updated_band_ghz?: number | null;
  toggled_doors?: Record<string, boolean> | null;
  updated_constraints?: FloorplanConstraints | null;
  updated_nodes?: RouterNode[] | null;
  tts_audio_base64?: string | null;
  tts_mime_type: string;
}

export interface PresetSummary {
  id: string;
  name: string;
  subtitle: string;
  area_sqm: number;
}

export interface SampleFloorplanInfo {
  filename: string;
  label: string;
  url: string;
}
