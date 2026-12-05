import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { FDTDSimulator } from "../engine/fdtd";
import type {
  BackhaulLink,
  DoorSegment,
  FloorplanGeometry,
  RouterNode,
  SimulationResponse,
  WallMaterial,
  WallSegment,
} from "../types";

export interface RFCanvasProps {
  floorplan: FloorplanGeometry;
  nodes: RouterNode[];
  baselineSim: SimulationResponse | null;
  currentSim: SimulationResponse | null;
  bandGHz: number;
  viewMode: "waves" | "heatmap" | "split";
  pulseTrigger: number;
  showUnderlay?: boolean;
  onToggleDoor: (doorId: string) => void;
  onCycleWallMaterial: (wallId: string) => void;
  onMoveNode: (nodeId: string, x: number, y: number) => void;
}

const WALL_STYLES: Record<
  WallMaterial,
  { color: string; width: number; label: string; lossHint: string }
> = {
  reinforced_concrete_shelter: {
    color: "#D97706",
    width: 6.5,
    label: "Reinforced Concrete",
    lossHint: "28 dB",
  },
  structural_concrete: {
    color: "#27272A",
    width: 4.5,
    label: "Concrete",
    lossHint: "16 dB",
  },
  brick: {
    color: "#E11D48",
    width: 3.5,
    label: "Brick",
    lossHint: "10 dB",
  },
  drywall: {
    color: "#71717A",
    width: 2.5,
    label: "Drywall",
    lossHint: "3.5 dB",
  },
  glass: {
    color: "#0284C7",
    width: 2.8,
    label: "Glass",
    lossHint: "6 dB",
  },
};

interface ViewportTransform {
  originX: number;
  originY: number;
  scale: number; // px per meter
  fpWidthPx: number;
  fpHeightPx: number;
}

type DragTarget =
  | { kind: "node"; id: string }
  | { kind: "split" };

type HoverEntity =
  | { kind: "node"; node: RouterNode }
  | { kind: "door"; door: DoorSegment }
  | { kind: "wall"; wall: WallSegment }
  | null;

interface HoverState {
  sx: number;
  sy: number;
  wx: number;
  wy: number;
  inBounds: boolean;
  rssiDbm: number | null;
  mbps: number | null;
  entity: HoverEntity;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function easeOutCubic(t: number): number {
  const c = clamp(t, 0, 1);
  return 1 - (1 - c) * (1 - c) * (1 - c);
}

/**
 * Smooth dBm -> RGB mapping:
 * -85 dBm (deep crimson) -> -68 dBm (amber) -> -58 dBm (emerald) -> -45 dBm (bright mint-emerald)
 */
function rssiToRgb(dbm: number): [number, number, number] {
  const stops: Array<{ dbm: number; r: number; g: number; b: number }> = [
    { dbm: -90, r: 92, g: 16, b: 28 },
    { dbm: -82, r: 185, g: 28, b: 28 },
    { dbm: -74, r: 239, g: 68, b: 68 },
    { dbm: -68, r: 245, g: 158, b: 11 },
    { dbm: -61, r: 52, g: 211, b: 153 },
    { dbm: -53, r: 16, g: 185, b: 129 },
    { dbm: -44, r: 6, g: 214, b: 160 },
  ];

  if (dbm <= stops[0].dbm) {
    return [stops[0].r, stops[0].g, stops[0].b];
  }
  const last = stops[stops.length - 1];
  if (dbm >= last.dbm) {
    return [last.r, last.g, last.b];
  }

  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (dbm >= a.dbm && dbm <= b.dbm) {
      const t = (dbm - a.dbm) / (b.dbm - a.dbm);
      return [
        Math.round(lerp(a.r, b.r, t)),
        Math.round(lerp(a.g, b.g, t)),
        Math.round(lerp(a.b, b.b, t)),
      ];
    }
  }
  return [16, 185, 129];
}

function rssiToColorHex(dbm: number): string {
  if (dbm >= -60) return "#34D399";
  if (dbm >= -68) return "#FBBF24";
  return "#F87171";
}

function estimateMbps(rssiDbm: number, bandGHz: number): number {
  if (rssiDbm <= -86) return 0;
  const maxRate = bandGHz >= 5.8 ? 1150 : bandGHz >= 4.5 ? 860 : 280;
  // Smooth S-curve from -85 dBm to -45 dBm
  const norm = clamp((rssiDbm + 85) / 40, 0, 1);
  const shaped = Math.pow(norm, 1.55);
  return Math.round(maxRate * shaped);
}

function sampleRssi(
  sim: SimulationResponse | null,
  floorplan: FloorplanGeometry,
  wx: number,
  wy: number
): number | null {
  if (!sim || !sim.rssi_grid || sim.rssi_grid.length === 0) return null;
  const rows = sim.rssi_grid.length;
  const cols = sim.rssi_grid[0]?.length ?? 0;
  if (cols === 0) return null;

  const fx = clamp((wx / floorplan.width_m) * (cols - 1), 0, cols - 1);
  const fy = clamp((wy / floorplan.height_m) * (rows - 1), 0, rows - 1);

  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(cols - 1, x0 + 1);
  const y1 = Math.min(rows - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const v00 = sim.rssi_grid[y0][x0];
  const v10 = sim.rssi_grid[y0][x1];
  const v01 = sim.rssi_grid[y1][x0];
  const v11 = sim.rssi_grid[y1][x1];

  const top = lerp(v00, v10, tx);
  const bot = lerp(v01, v11, tx);
  return lerp(top, bot, ty);
}

function buildHeatmapCanvas(
  sim: SimulationResponse | null,
  mode: "full" | "deadzone_tint"
): HTMLCanvasElement | null {
  if (!sim || !sim.rssi_grid || sim.rssi_grid.length === 0) return null;
  const rows = sim.rssi_grid.length;
  const cols = sim.rssi_grid[0]?.length ?? 0;
  if (cols === 0) return null;

  const canvas = document.createElement("canvas");
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const img = ctx.createImageData(cols, rows);
  const data = img.data;

  for (let y = 0; y < rows; y++) {
    const row = sim.rssi_grid[y];
    for (let x = 0; x < cols; x++) {
      const dbm = row[x];
      const idx = (y * cols + x) << 2;

      if (mode === "full") {
        const [r, g, b] = rssiToRgb(dbm);
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 225;
      } else {
        // Subtle dead-zone tint for live wave mode: crimson in dead zones, soft emerald in strong zones
        if (dbm < -67) {
          const severity = clamp((-67 - dbm) / 18, 0, 1);
          data[idx] = 220;
          data[idx + 1] = 38;
          data[idx + 2] = 38;
          data[idx + 3] = Math.round(severity * 115);
        } else if (dbm > -60) {
          const strength = clamp((dbm + 60) / 18, 0, 1);
          data[idx] = 16;
          data[idx + 1] = 185;
          data[idx + 2] = 129;
          data[idx + 3] = Math.round(strength * 42);
        } else {
          data[idx] = 245;
          data[idx + 1] = 158;
          data[idx + 2] = 11;
          data[idx + 3] = 18;
        }
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function pointToSegmentDistance(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) {
    return Math.hypot(px - x1, py - y1);
  }
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / lenSq, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

interface Rect2D {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function rectOverlapArea(a: Rect2D, b: Rect2D): number {
  const ox = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const oy = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  return ox > 0 && oy > 0 ? ox * oy : 0;
}

function pointInPolygon(px: number, py: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function RFCanvas({
  floorplan,
  nodes,
  baselineSim,
  currentSim,
  bandGHz,
  viewMode,
  pulseTrigger,
  showUnderlay = true,
  onToggleDoor,
  onCycleWallMaterial,
  onMoveNode,
}: RFCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 960,
    height: 640,
  });
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const [hover, setHover] = useState<HoverState | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  // Refs for 60fps render loop without re-subscribing RAF on every state tick
  const fdtdRef = useRef<FDTDSimulator | null>(null);
  const fdtdOffscreenRef = useRef<HTMLCanvasElement | null>(null);
  const fdtdImgDataRef = useRef<ImageData | null>(null);
  const hatchPatternRef = useRef<CanvasPattern | null>(null);
  const underlayImgRef = useRef<{ url: string; img: HTMLImageElement; loaded: boolean } | null>(null);
  const revealStartRef = useRef<number | null>(null);

  const dragRef = useRef<{
    target: DragTarget;
    startX: number;
    startY: number;
    moved: boolean;
  } | null>(null);

  const latestPropsRef = useRef({
    floorplan,
    nodes,
    baselineSim,
    currentSim,
    bandGHz,
    viewMode,
    showUnderlay,
    splitRatio,
    hoverEntity: hover?.entity ?? null,
    size,
  });
  latestPropsRef.current = {
    floorplan,
    nodes,
    baselineSim,
    currentSim,
    bandGHz,
    viewMode,
    showUnderlay,
    splitRatio,
    hoverEntity: hover?.entity ?? null,
    size,
  };

  // Pre-rendered offscreen heatmap canvases (recomputed only when simulation grids update)
  const currentHeatmapFull = useMemo(
    () => buildHeatmapCanvas(currentSim, "full"),
    [currentSim]
  );
  const currentDeadzoneTint = useMemo(
    () => buildHeatmapCanvas(currentSim, "deadzone_tint"),
    [currentSim]
  );
  const baselineHeatmapFull = useMemo(
    () => buildHeatmapCanvas(baselineSim, "full"),
    [baselineSim]
  );

  const heatmapsRef = useRef({
    currentHeatmapFull,
    currentDeadzoneTint,
    baselineHeatmapFull,
  });
  heatmapsRef.current = {
    currentHeatmapFull,
    currentDeadzoneTint,
    baselineHeatmapFull,
  };

  // Compute metric -> screen transform
  const transform: ViewportTransform = useMemo(() => {
    const padX = 52;
    const padTop = 64;
    const padBottom = 80;
    const availW = Math.max(120, size.width - padX * 2);
    const availH = Math.max(120, size.height - padTop - padBottom);
    const scale = Math.min(availW / floorplan.width_m, availH / floorplan.height_m);
    const fpWidthPx = floorplan.width_m * scale;
    const fpHeightPx = floorplan.height_m * scale;
    const originX = (size.width - fpWidthPx) * 0.5;
    const originY = padTop + (availH - fpHeightPx) * 0.5;
    return { originX, originY, scale, fpWidthPx, fpHeightPx };
  }, [size.width, size.height, floorplan.width_m, floorplan.height_m]);

  const transformRef = useRef(transform);
  transformRef.current = transform;

  // Observe container resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          setSize({ width: Math.round(width), height: Math.round(height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Reset 1.2s "Gemini read this" trace-in reveal whenever the floorplan identity changes
  useEffect(() => {
    revealStartRef.current = null;
  }, [floorplan.id, floorplan.underlay_image_url, floorplan.width_m, floorplan.height_m]);

  // Load blueprint underlay image if URL changes
  useEffect(() => {
    const url = floorplan.underlay_image_url;
    if (!url) {
      underlayImgRef.current = null;
      return;
    }
    if (underlayImgRef.current?.url === url) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    const record = { url, img, loaded: false };
    underlayImgRef.current = record;
    img.onload = () => {
      if (underlayImgRef.current === record) {
        record.loaded = true;
      }
    };
    img.src = url;
  }, [floorplan.underlay_image_url]);

  // Initialize FDTD simulator & sync geometry
  useEffect(() => {
    if (!fdtdRef.current) {
      fdtdRef.current = new FDTDSimulator(160, 120);
    }
    const sim = fdtdRef.current;
    sim.updateGeometry(floorplan, bandGHz);
    sim.setSources(nodes);

    if (
      !fdtdOffscreenRef.current ||
      fdtdOffscreenRef.current.width !== sim.width ||
      fdtdOffscreenRef.current.height !== sim.height
    ) {
      const off = document.createElement("canvas");
      off.width = sim.width;
      off.height = sim.height;
      fdtdOffscreenRef.current = off;
      const offCtx = off.getContext("2d");
      fdtdImgDataRef.current = offCtx
        ? offCtx.createImageData(sim.width, sim.height)
        : null;
    }
  }, [floorplan, bandGHz]);

  // Sync router sources when nodes move/add/remove without resetting wave geometry
  useEffect(() => {
    if (fdtdRef.current) {
      fdtdRef.current.setSources(nodes);
    }
  }, [nodes]);

  // Trigger radar burst pulse when pulseTrigger increments
  useEffect(() => {
    if (pulseTrigger > 0 && fdtdRef.current) {
      fdtdRef.current.pulse();
    }
  }, [pulseTrigger]);

  // Create diagonal hatching pattern once
  const getHatchPattern = (ctx: CanvasRenderingContext2D): CanvasPattern | null => {
    if (hatchPatternRef.current) return hatchPatternRef.current;
    const pCanvas = document.createElement("canvas");
    pCanvas.width = 12;
    pCanvas.height = 12;
    const pCtx = pCanvas.getContext("2d");
    if (!pCtx) return null;
    pCtx.strokeStyle = "rgba(248, 113, 113, 0.22)";
    pCtx.lineWidth = 1.25;
    pCtx.beginPath();
    pCtx.moveTo(-2, 14);
    pCtx.lineTo(14, -2);
    pCtx.moveTo(-2, 2);
    pCtx.lineTo(2, -2);
    pCtx.moveTo(10, 14);
    pCtx.lineTo(14, 10);
    pCtx.stroke();
    hatchPatternRef.current = ctx.createPattern(pCanvas, "repeat");
    return hatchPatternRef.current;
  };

  // Main 60fps animation & rendering loop
  useEffect(() => {
    let rafId = 0;

    const renderFrame = (nowMs: number) => {
      rafId = requestAnimationFrame(renderFrame);

      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const {
        floorplan: fp,
        nodes: activeNodes,
        baselineSim: bSim,
        currentSim: cSim,
        viewMode: mode,
        showUnderlay: isUnderlayVisible,
        splitRatio: split,
        hoverEntity,
        size: canvasSize,
      } = latestPropsRef.current;

      if (revealStartRef.current === null) {
        revealStartRef.current = nowMs;
      }
      const revealElapsed = Math.max(0, nowMs - revealStartRef.current);
      const underlayReveal = easeOutCubic(revealElapsed / 300);
      const signalReveal = easeOutCubic((revealElapsed - 160) / 440);
      const labelReveal = easeOutCubic((revealElapsed - 820) / 280);
      const doorReveal = easeOutCubic((revealElapsed - 880) / 180);
      const entityReveal = easeOutCubic((revealElapsed - 900) / 300);

      const tr = transformRef.current;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetPixelW = Math.round(canvasSize.width * dpr);
      const targetPixelH = Math.round(canvasSize.height * dpr);
      if (canvas.width !== targetPixelW || canvas.height !== targetPixelH) {
        canvas.width = targetPixelW;
        canvas.height = targetPixelH;
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // 1. Clean light canvas background (#FAFAFA)
      ctx.fillStyle = "#FAFAFA";
      ctx.fillRect(0, 0, canvasSize.width, canvasSize.height);

      // Subtle architectural dot grid
      ctx.fillStyle = "rgba(24, 24, 27, 0.08)";
      const gridStep = 28;
      for (let gx = (tr.originX % gridStep); gx < canvasSize.width; gx += gridStep) {
        for (let gy = (tr.originY % gridStep); gy < canvasSize.height; gy += gridStep) {
          ctx.fillRect(gx, gy, 1.2, 1.2);
        }
      }

      const toSX = (wx: number) => tr.originX + wx * tr.scale;
      const toSY = (wy: number) => tr.originY + wy * tr.scale;

      // 2. Floorplan crisp white card
      ctx.save();
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);

      const underlay = underlayImgRef.current;
      const hasActiveUnderlay = Boolean(isUnderlayVisible && underlay && underlay.loaded);

      // 3. Signal visualization layer by viewMode (fades in smoothly after Stage 1 underlay)
      const { currentHeatmapFull: cHeat, currentDeadzoneTint: cTint, baselineHeatmapFull: bHeat } =
        heatmapsRef.current;

      const splitX = tr.originX + tr.fpWidthPx * split;

      if (mode === "waves") {
        const sim = fdtdRef.current;
        const off = fdtdOffscreenRef.current;
        const imgData = fdtdImgDataRef.current;
        if (sim && off && imgData) {
          sim.step(2);
          sim.renderToImageData(imgData);
          const offCtx = off.getContext("2d");
          if (offCtx && signalReveal > 0.01) {
            offCtx.putImageData(imgData, 0, 0);
            const inner = sim.getInnerBounds();
            ctx.save();
            ctx.imageSmoothingEnabled = true;
            ctx.imageSmoothingQuality = "high";
            ctx.globalAlpha = (hasActiveUnderlay ? 0.9 : 0.96) * signalReveal;
            ctx.drawImage(
              off,
              inner.x,
              inner.y,
              inner.w,
              inner.h,
              tr.originX,
              tr.originY,
              tr.fpWidthPx,
              tr.fpHeightPx
            );
            ctx.restore();
          }
        }
        // Subtle steady-state dead-zone tint overlay
        if (cTint && signalReveal > 0.01) {
          ctx.save();
          ctx.imageSmoothingEnabled = true;
          ctx.globalAlpha = signalReveal;
          ctx.drawImage(cTint, tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);
          ctx.restore();
        }
      } else if (mode === "heatmap") {
        if (cHeat && signalReveal > 0.01) {
          ctx.save();
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = "high";
          ctx.globalAlpha = (hasActiveUnderlay ? 0.8 : 0.92) * signalReveal;
          ctx.drawImage(cHeat, tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);
          ctx.restore();
        }
      } else if (mode === "split") {
        // Left: Baseline (1 ISP Router)
        ctx.save();
        ctx.beginPath();
        ctx.rect(tr.originX, tr.originY, Math.max(0, splitX - tr.originX), tr.fpHeightPx);
        ctx.clip();
        if (bHeat && signalReveal > 0.01) {
          ctx.imageSmoothingEnabled = true;
          ctx.globalAlpha = (hasActiveUnderlay ? 0.82 : 0.94) * signalReveal;
          ctx.drawImage(bHeat, tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);
        }
        ctx.restore();

        // Right: Current (Verified Mesh)
        ctx.save();
        ctx.beginPath();
        ctx.rect(splitX, tr.originY, Math.max(0, tr.originX + tr.fpWidthPx - splitX), tr.fpHeightPx);
        ctx.clip();
        const rightHeat = cHeat ?? bHeat;
        if (rightHeat && signalReveal > 0.01) {
          ctx.imageSmoothingEnabled = true;
          ctx.globalAlpha = (hasActiveUnderlay ? 0.82 : 0.94) * signalReveal;
          ctx.drawImage(rightHeat, tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);
        }
        ctx.restore();
      }

      // 4. Real floorplan blueprint underlay (multiply blend preserves vivid RF waves/heatmap while keeping walls & furniture crisp)
      if (hasActiveUnderlay && underlay && underlayReveal > 0.01) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.globalCompositeOperation = "multiply";
        ctx.globalAlpha = (mode === "waves" ? 0.43 : 0.39) * underlayReveal;
        ctx.drawImage(
          underlay.img,
          tr.originX,
          tr.originY,
          tr.fpWidthPx,
          tr.fpHeightPx
        );
        ctx.restore();
      }

      // Subtle 1-meter interior grid lines
      ctx.save();
      ctx.strokeStyle = "rgba(24, 24, 27, 0.06)";
      ctx.lineWidth = 1;
      for (let m = 1; m < fp.width_m; m++) {
        const gx = toSX(m);
        ctx.beginPath();
        ctx.moveTo(gx, tr.originY);
        ctx.lineTo(gx, tr.originY + tr.fpHeightPx);
        ctx.stroke();
      }
      for (let m = 1; m < fp.height_m; m++) {
        const gy = toSY(m);
        ctx.beginPath();
        ctx.moveTo(tr.originX, gy);
        ctx.lineTo(tr.originX + tr.fpWidthPx, gy);
        ctx.stroke();
      }
      ctx.restore();

      // Collect screen-space obstacle rects (routers, doors, split badges)
      // so room labels automatically nudge away and never overlap pins or badges.
      const labelObstacles: Rect2D[] = [];

      for (const node of activeNodes) {
        if (mode === "split" && !node.is_primary && toSX(node.x) < splitX) {
          continue;
        }
        const sx = toSX(node.x);
        const sy = toSY(node.y);
        const label = node.label || "Wi-Fi Router";
        ctx.font = "600 10px Inter, system-ui, sans-serif";
        const pw = ctx.measureText(label).width + 12;
        const ph = 18;
        const lx = clamp(sx - pw * 0.5, tr.originX + 6, tr.originX + tr.fpWidthPx - pw - 6);
        const ly = clamp(sy - 32, tr.originY + 6, tr.originY + tr.fpHeightPx - ph - 6);
        labelObstacles.push({ x1: sx - 18, y1: sy - 18, x2: sx + 18, y2: sy + 18 });
        labelObstacles.push({
          x1: lx - 4,
          y1: ly - 4,
          x2: lx + pw + 4,
          y2: ly + ph + 4,
        });
      }

      for (const door of fp.doors) {
        const dmx = (toSX(door.x1) + toSX(door.x2)) * 0.5;
        const dmy = (toSY(door.y1) + toSY(door.y2)) * 0.5;
        labelObstacles.push({ x1: dmx - 14, y1: dmy - 14, x2: dmx + 14, y2: dmy + 14 });
      }

      if (mode === "split") {
        // Reserve top banner strip where BEFORE / AFTER split pills appear
        labelObstacles.push({
          x1: tr.originX,
          y1: tr.originY + 6,
          x2: tr.originX + tr.fpWidthPx,
          y2: tr.originY + 40,
        });
      }

      // 5. Room polygons, forbidden-zone hatching & smart collision-free room labels
      const forbiddenSet = new Set(
        fp.constraints.forbidden_zones.map((z) => z.toLowerCase())
      );
      const hatch = getHatchPattern(ctx);

      for (const room of fp.rooms) {
        const isForbidden =
          room.is_forbidden_default || forbiddenSet.has(room.name.toLowerCase());

        let minX = toSX(room.center[0]) - 40;
        let maxX = toSX(room.center[0]) + 40;
        let minY = toSY(room.center[1]) - 30;
        let maxY = toSY(room.center[1]) + 30;

        if (room.polygon.length >= 3) {
          minX = Infinity;
          maxX = -Infinity;
          minY = Infinity;
          maxY = -Infinity;
          ctx.beginPath();
          const p0x = toSX(room.polygon[0][0]);
          const p0y = toSY(room.polygon[0][1]);
          ctx.moveTo(p0x, p0y);
          minX = Math.min(minX, p0x);
          maxX = Math.max(maxX, p0x);
          minY = Math.min(minY, p0y);
          maxY = Math.max(maxY, p0y);
          for (let i = 1; i < room.polygon.length; i++) {
            const px = toSX(room.polygon[i][0]);
            const py = toSY(room.polygon[i][1]);
            ctx.lineTo(px, py);
            minX = Math.min(minX, px);
            maxX = Math.max(maxX, px);
            minY = Math.min(minY, py);
            maxY = Math.max(maxY, py);
          }
          ctx.closePath();

          if (isForbidden) {
            if (hatch) {
              ctx.fillStyle = hatch;
              ctx.fill();
            }
            ctx.fillStyle =
              Boolean(fp.underlay_image_url) && isUnderlayVisible
                ? "rgba(244, 244, 245, 0.32)"
                : "rgba(244, 244, 245, 0.72)";
            ctx.fill();
            ctx.strokeStyle = "rgba(220, 38, 38, 0.28)";
            ctx.setLineDash([4, 4]);
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }

        // Hide drawn room labels & NO-PLACE ZONE text when the real floorplan underlay is active
        // so we don't duplicate room names already printed on the blueprint.
        if (Boolean(fp.underlay_image_url) && isUnderlayVisible) {
          continue;
        }

        // Smart room label positioning: stay centered if clear, otherwise nudge inside room away from targets/routers
        ctx.save();
        ctx.font = "600 10.5px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const labelText = room.name.toUpperCase();
        const labelW = ctx.measureText(labelText).width + 8;
        const defX = toSX(room.center[0]);
        const defY = toSY(room.center[1]);

        const padX = Math.min(labelW * 0.5 + 8, (maxX - minX) * 0.45);
        const padY = Math.min(isForbidden ? 22 : 18, (maxY - minY) * 0.35);
        const clampRoomX = (x: number) =>
          minX + padX <= maxX - padX ? clamp(x, minX + padX, maxX - padX) : (minX + maxX) * 0.5;

        const candidates: Array<[number, number, number]> = [
          [defX, defY, 0],
          [clampRoomX(defX), minY + padY, 1],
          [clampRoomX(defX), maxY - padY, 2],
          [clampRoomX(defX), lerp(minY + padY, defY, 0.5), 3],
          [clampRoomX(defX), lerp(defY, maxY - padY, 0.5), 4],
          [minX + padX, minY + padY, 5],
          [maxX - padX, minY + padY, 6],
          [minX + padX, maxY - padY, 7],
          [maxX - padX, maxY - padY, 8],
          [minX + padX, defY, 9],
          [maxX - padX, defY, 10],
        ];

        const makeLabelRect = (x: number, y: number): Rect2D => ({
          x1: x - labelW * 0.5,
          y1: y - 8,
          x2: x + labelW * 0.5,
          y2: isForbidden ? y + 18 : y + 8,
        });

        let cx = defX;
        let cy = defY;
        let bestScore = Infinity;

        for (let idx = 0; idx < candidates.length; idx++) {
          const [candX, candY, prio] = candidates[idx];
          if (idx > 0 && room.polygon.length >= 3) {
            const wx = (candX - tr.originX) / tr.scale;
            const wy = (candY - tr.originY) / tr.scale;
            if (!pointInPolygon(wx, wy, room.polygon)) continue;
          }
          const rect = makeLabelRect(candX, candY);
          let overlap = 0;
          for (let o = 0; o < labelObstacles.length; o++) {
            overlap += rectOverlapArea(rect, labelObstacles[o]);
          }
          const overflow =
            Math.max(0, minX + 4 - rect.x1) +
            Math.max(0, rect.x2 - (maxX - 4)) +
            Math.max(0, minY + 4 - rect.y1) +
            Math.max(0, rect.y2 - (maxY - 4));
          const score = overlap * 100 + overflow * 6 + prio;
          if (score < bestScore) {
            bestScore = score;
            cx = candX;
            cy = candY;
          }
        }

        labelObstacles.push(makeLabelRect(cx, cy));

        if (labelReveal > 0.01) {
          // Subtle light halo ensures crisp legibility over both white wave field and vivid dBm heatmaps
          ctx.globalAlpha = labelReveal;
          ctx.lineJoin = "round";
          ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
          ctx.lineWidth = 3.2;
          ctx.strokeText(labelText, cx, cy);
          ctx.fillStyle = isForbidden
            ? "rgba(185, 28, 28, 0.9)"
            : "rgba(24, 24, 27, 0.82)";
          ctx.fillText(labelText, cx, cy);
          if (isForbidden) {
            ctx.font = "600 8.5px Inter, system-ui, sans-serif";
            ctx.lineWidth = 2.6;
            ctx.strokeText("NO-PLACE ZONE", cx, cy + 12);
            ctx.fillStyle = "rgba(185, 28, 28, 0.78)";
            ctx.fillText("NO-PLACE ZONE", cx, cy + 12);
          }
        }
        ctx.restore();
      }

      // 6. Color-coded Material Walls (with Stage 2 staggered trace-in reveal: perimeter -> bomb shelter -> interior)
      const layerCounts = [0, 0, 0];
      const wallLayerOf = (mat: WallMaterial): number =>
        mat === "structural_concrete"
          ? 0
          : mat === "reinforced_concrete_shelter"
          ? 1
          : 2;
      for (const wall of fp.walls) {
        layerCounts[wallLayerOf(wall.material)]++;
      }
      const layerSeen = [0, 0, 0];
      const layerWindows: Array<[number, number]> = [
        [250, 580], // structural_concrete outer perimeter
        [480, 780], // reinforced_concrete_shelter (bomb shelter)
        [660, 960], // brick / drywall / glass interior partitions
      ];

      for (const wall of fp.walls) {
        const layerIdx = wallLayerOf(wall.material);
        const idxInLayer = layerSeen[layerIdx]++;
        const countInLayer = layerCounts[layerIdx];
        const [winStart, winEnd] = layerWindows[layerIdx];
        const staggerSpan = Math.min(110, (winEnd - winStart) * 0.45);
        const wallStart =
          winStart +
          (countInLayer > 1 ? (idxInLayer / (countInLayer - 1)) * staggerSpan : 0);
        const wallDur = Math.max(90, winEnd - wallStart);
        const traceT =
          revealElapsed >= 1060
            ? 1
            : easeOutCubic((revealElapsed - wallStart) / wallDur);
        if (traceT <= 0.005) continue;

        const style = WALL_STYLES[wall.material] ?? WALL_STYLES.drywall;
        const isHovered =
          hoverEntity?.kind === "wall" && hoverEntity.wall.id === wall.id;
        const x1 = toSX(wall.x1);
        const y1 = toSY(wall.y1);
        const x2 = lerp(x1, toSX(wall.x2), traceT);
        const y2 = lerp(y1, toSY(wall.y2), traceT);

        ctx.save();
        ctx.lineCap = "round";

        ctx.strokeStyle = isHovered ? "#18181B" : style.color;
        ctx.lineWidth = isHovered ? style.width + 2 : style.width;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        // Inner accent line for bomb shelter (amber double-border) and glass
        if (wall.material === "reinforced_concrete_shelter") {
          ctx.strokeStyle = "#FEF3C7";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        } else if (wall.material === "glass") {
          ctx.strokeStyle = "#E0F2FE";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }

        // Subtle glowing trace-head while Gemini wall trace-in is actively drawing
        if (traceT < 0.995) {
          const tipColor =
            wall.material === "reinforced_concrete_shelter"
              ? "#F59E0B"
              : "#0284C7";
          ctx.fillStyle = tipColor;
          ctx.globalAlpha = 0.3;
          ctx.beginPath();
          ctx.arc(x2, y2, 6.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.globalAlpha = 0.95;
          ctx.beginPath();
          ctx.arc(x2, y2, 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 7. Interactive Doors (reveal cleanly at end of Stage 2)
      if (doorReveal > 0.01) {
      for (const door of fp.doors) {
        const isHovered =
          hoverEntity?.kind === "door" && hoverEntity.door.id === door.id;
        const x1 = toSX(door.x1);
        const y1 = toSY(door.y1);
        const x2 = toSX(door.x2);
        const y2 = toSY(door.y2);
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        const angle = Math.atan2(dy, dx);

        ctx.save();
        ctx.globalAlpha = doorReveal;
        // Cut doorway gap cleanly over wall line
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 8.5;
        ctx.lineCap = "butt";
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        if (isHovered) {
          ctx.strokeStyle = "rgba(24, 24, 27, 0.14)";
          ctx.lineWidth = 12;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }

        if (door.is_open) {
          const swingAngle = angle - Math.PI * 0.44 * doorReveal;
          const leafX = x1 + Math.cos(swingAngle) * len;
          const leafY = y1 + Math.sin(swingAngle) * len;

          ctx.strokeStyle = isHovered ? "#047857" : "rgba(5, 150, 105, 0.72)";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(x1, y1, len, swingAngle, angle);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.strokeStyle = "#059669";
          ctx.lineWidth = 2.8;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(leafX, leafY);
          ctx.stroke();

          ctx.fillStyle = "#059669";
          ctx.beginPath();
          ctx.arc(x1, y1, 2.2, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.strokeStyle = isHovered ? "#C2410C" : "#EA580C";
          ctx.lineWidth = 4;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();

          ctx.fillStyle = "#FFFFFF";
          ctx.beginPath();
          ctx.arc((x1 + x2) * 0.5, (y1 + y2) * 0.5, 2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
      }

      // 8. Wireless Backhaul Laser Links
      const nodeMap = new Map<string, RouterNode>();
      for (const n of activeNodes) nodeMap.set(n.id, n);

      const drawBackhaulLinks = (links: BackhaulLink[] | undefined) => {
        if (!links || links.length === 0) return;
        for (const link of links) {
          const from = nodeMap.get(link.from_id);
          const to = nodeMap.get(link.to_id);
          if (!from || !to) continue;

          const x1 = toSX(from.x);
          const y1 = toSY(from.y);
          const x2 = toSX(to.x);
          const y2 = toSY(to.y);

          const isFailed = link.status === "FAILED";
          const isWeak = link.status === "WEAK";
          const strokeColor = isFailed
            ? "#EF4444"
            : isWeak
            ? "#F59E0B"
            : "#10B981";

          ctx.save();
          // Outer laser glow
          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = 5;
          ctx.globalAlpha = isFailed
            ? 0.25 + 0.18 * Math.sin(nowMs * 0.01)
            : 0.24;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();

          // Animated dashed core beam
          ctx.globalAlpha = 0.95;
          ctx.lineWidth = 2.2;
          ctx.setLineDash([8, 6]);
          ctx.lineDashOffset = -(nowMs * 0.032);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.setLineDash([]);

          // Midpoint dBm status pill
          const mx = (x1 + x2) * 0.5;
          const my = (y1 + y2) * 0.5;
          const text = `${Math.round(link.rssi_dbm)} dBm ${link.status}`;
          ctx.font = "700 10px Inter, system-ui, sans-serif";
          const tw = ctx.measureText(text).width;
          const pw = tw + 14;
          const ph = 20;

          drawRoundedRect(ctx, mx - pw * 0.5, my - ph * 0.5, pw, ph, 10);
          ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
          ctx.fill();
          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = 1.25;
          ctx.stroke();

          ctx.fillStyle = isFailed ? "#DC2626" : isWeak ? "#D97706" : "#059669";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(text, mx, my + 0.5);
          ctx.restore();
        }
      };

      if (entityReveal > 0.01) {
      if (mode === "split") {
        // Clip backhaul laser links to right ("AFTER") pane in split mode
        ctx.save();
        ctx.globalAlpha = entityReveal;
        ctx.beginPath();
        ctx.rect(splitX, 0, canvasSize.width - splitX, canvasSize.height);
        ctx.clip();
        drawBackhaulLinks(cSim?.backhaul_links);
        ctx.restore();
      } else {
        ctx.save();
        ctx.globalAlpha = entityReveal;
        drawBackhaulLinks(cSim?.backhaul_links);
        ctx.restore();
      }

      const popScale = 0.74 + 0.26 * entityReveal;

      // 9. Draggable Router Nodes
      for (const node of activeNodes) {
        if (mode === "split" && !node.is_primary && toSX(node.x) < splitX) {
          continue;
        }
        const sx = toSX(node.x);
        const sy = toSY(node.y);
        const isHovered =
          hoverEntity?.kind === "node" && hoverEntity.node.id === node.id;

        const accent = node.is_primary ? "#18181B" : "#059669";
        const accentSoft = node.is_primary
          ? "rgba(24, 24, 27, 0.12)"
          : "rgba(5, 150, 105, 0.14)";

        // Subtle pulse ring
        const pulsePhase = ((nowMs * 0.0014) + (node.is_primary ? 0 : 0.5)) % 1;
        ctx.save();
        ctx.globalAlpha = entityReveal;
        if (popScale < 0.999) {
          ctx.translate(sx, sy);
          ctx.scale(popScale, popScale);
          ctx.translate(-sx, -sy);
        }
        ctx.beginPath();
        ctx.arc(sx, sy, 12 + pulsePhase * 14, 0, Math.PI * 2);
        ctx.strokeStyle = accent;
        ctx.globalAlpha = (1 - pulsePhase) * 0.3 * entityReveal;
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.globalAlpha = entityReveal;

        // Outer halo
        ctx.beginPath();
        ctx.arc(sx, sy, isHovered ? 15 : 13, 0, Math.PI * 2);
        ctx.fillStyle = accentSoft;
        ctx.fill();

        // Main router disc
        ctx.beginPath();
        ctx.arc(sx, sy, 11, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Wi-Fi arc glyph inside router disc
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.6;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.arc(sx, sy + 2.5, 5.5, -Math.PI * 0.78, -Math.PI * 0.22);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(sx, sy + 2.5, 3, -Math.PI * 0.75, -Math.PI * 0.25);
        ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(sx, sy + 3.2, 1.4, 0, Math.PI * 2);
        ctx.fill();

        // Label badge above router (clamped inside outer walls)
        const label = node.label || "Wi-Fi Router";
        ctx.font = "600 10px Inter, system-ui, sans-serif";
        const tw = ctx.measureText(label).width;
        const pw = tw + 12;
        const ph = 18;
        const lx = clamp(sx - pw * 0.5, tr.originX + 6, tr.originX + tr.fpWidthPx - pw - 6);
        const ly = clamp(sy - 32, tr.originY + 6, tr.originY + tr.fpHeightPx - ph - 6);
        drawRoundedRect(ctx, lx, ly, pw, ph, 6);
        ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
        ctx.fill();
        ctx.strokeStyle = "#E4E4E7";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = "#18181B";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, lx + pw * 0.5, ly + ph * 0.5);
        ctx.restore();
      }
      }

      // 11. Floorplan Outer Border
      ctx.strokeStyle = "#D4D4D8";
      ctx.lineWidth = 1.25;
      ctx.strokeRect(tr.originX, tr.originY, tr.fpWidthPx, tr.fpHeightPx);

      // 12. Split-mode draggable divider handle & Before/After headers
      if (mode === "split") {
        ctx.save();
        ctx.strokeStyle = "#18181B";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(splitX, tr.originY - 12);
        ctx.lineTo(splitX, tr.originY + tr.fpHeightPx + 12);
        ctx.stroke();

        // Circular handle at vertical midpoint
        const handleY = tr.originY + tr.fpHeightPx * 0.5;
        ctx.beginPath();
        ctx.arc(splitX, handleY, 16, 0, Math.PI * 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();
        ctx.strokeStyle = "#18181B";
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // Left & right chevrons inside handle
        ctx.strokeStyle = "#18181B";
        ctx.lineWidth = 1.8;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(splitX - 4, handleY - 5);
        ctx.lineTo(splitX - 8, handleY);
        ctx.lineTo(splitX - 4, handleY + 5);
        ctx.moveTo(splitX + 4, handleY - 5);
        ctx.lineTo(splitX + 8, handleY);
        ctx.lineTo(splitX + 4, handleY + 5);
        ctx.stroke();

        // Top BEFORE / AFTER badges
        const beforeCov = bSim
          ? ` · ${Math.round(bSim.scorecard.habitable_coverage_pct)}%`
          : "";
        const afterCov = cSim
          ? ` · ${Math.round(cSim.scorecard.habitable_coverage_pct)}%`
          : "";

        const drawSplitBadge = (
          text: string,
          cx: number,
          borderColor: string,
          textColor: string
        ) => {
          ctx.font = "600 11px Inter, system-ui, sans-serif";
          const tw = ctx.measureText(text).width;
          const bw = tw + 18;
          const bh = 24;
          const bx = clamp(cx - bw * 0.5, tr.originX + 6, tr.originX + tr.fpWidthPx - bw - 6);
          const by = tr.originY + 10;
          drawRoundedRect(ctx, bx, by, bw, bh, 6);
          ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
          ctx.fill();
          ctx.strokeStyle = borderColor;
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.fillStyle = textColor;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(text, bx + bw * 0.5, by + bh * 0.5 + 0.5);
        };

        if (splitX - tr.originX > 130) {
          drawSplitBadge(
            `BEFORE: 1 ISP Router${beforeCov}`,
            tr.originX + (splitX - tr.originX) * 0.5,
            "rgba(220, 38, 38, 0.45)",
            "#B91C1C"
          );
        }
        if (tr.originX + tr.fpWidthPx - splitX > 130) {
          drawSplitBadge(
            `AFTER: Verified Mesh${afterCov}`,
            splitX + (tr.originX + tr.fpWidthPx - splitX) * 0.5,
            "rgba(16, 185, 129, 0.45)",
            "#047857"
          );
        }

        ctx.restore();
      }

      ctx.restore();
      ctx.restore();
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // Hit-testing helper in screen coordinates
  const hitTest = (sx: number, sy: number): HoverEntity => {
    const tr = transformRef.current;
    const toSX = (wx: number) => tr.originX + wx * tr.scale;
    const toSY = (wy: number) => tr.originY + wy * tr.scale;

    // 1. Router nodes
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      if (Math.hypot(sx - toSX(n.x), sy - toSY(n.y)) <= 18) {
        return { kind: "node", node: n };
      }
    }

    // 2. Doors (checked before walls since doors sit on top of wall segments)
    for (const door of floorplan.doors) {
      const d = pointToSegmentDistance(
        sx,
        sy,
        toSX(door.x1),
        toSY(door.y1),
        toSX(door.x2),
        toSY(door.y2)
      );
      if (d <= 12) {
        return { kind: "door", door };
      }
    }

    // 4. Walls
    for (const wall of floorplan.walls) {
      const d = pointToSegmentDistance(
        sx,
        sy,
        toSX(wall.x1),
        toSY(wall.y1),
        toSX(wall.x2),
        toSY(wall.y2)
      );
      if (d <= 9) {
        return { kind: "wall", wall };
      }
    }

    return null;
  };

  const getPointerCoords = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const tr = transformRef.current;
    const wx = (sx - tr.originX) / tr.scale;
    const wy = (sy - tr.originY) / tr.scale;
    const inBounds =
      wx >= 0 && wx <= floorplan.width_m && wy >= 0 && wy <= floorplan.height_m;
    return { sx, sy, wx, wy, inBounds };
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const { sx, sy } = getPointerCoords(e);
    const tr = transformRef.current;

    // Check split divider handle first
    if (viewMode === "split") {
      const splitX = tr.originX + tr.fpWidthPx * splitRatio;
      if (Math.abs(sx - splitX) <= 18 && sy >= tr.originY - 16 && sy <= tr.originY + tr.fpHeightPx + 16) {
        dragRef.current = { target: { kind: "split" }, startX: sx, startY: sy, moved: false };
        setIsDragging(true);
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }

    const hit = hitTest(sx, sy);
    if (hit?.kind === "node") {
      dragRef.current = {
        target: { kind: "node", id: hit.node.id },
        startX: sx,
        startY: sy,
        moved: false,
      };
      setIsDragging(true);
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const { sx, sy, wx, wy, inBounds } = getPointerCoords(e);
    const tr = transformRef.current;

    if (dragRef.current) {
      if (Math.hypot(sx - dragRef.current.startX, sy - dragRef.current.startY) > 3) {
        dragRef.current.moved = true;
      }
      const target = dragRef.current.target;
      if (target.kind === "split") {
        const nextRatio = clamp((sx - tr.originX) / tr.fpWidthPx, 0.08, 0.92);
        setSplitRatio(nextRatio);
      } else if (target.kind === "node") {
        const cx = clamp(wx, 0.25, floorplan.width_m - 0.25);
        const cy = clamp(wy, 0.25, floorplan.height_m - 0.25);
        onMoveNode(target.id, Number(cx.toFixed(2)), Number(cy.toFixed(2)));
      }
    }

    const entity = dragRef.current ? null : hitTest(sx, sy);
    const splitX = tr.originX + tr.fpWidthPx * splitRatio;
    const simForSample =
      viewMode === "split" && sx < splitX ? baselineSim : currentSim ?? baselineSim;
    const rssiDbm = inBounds ? sampleRssi(simForSample, floorplan, wx, wy) : null;
    const mbps = rssiDbm !== null ? estimateMbps(rssiDbm, bandGHz) : null;

    setHover({ sx, sy, wx, wy, inBounds, rssiDbm, mbps, entity });
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const { sx, sy } = getPointerCoords(e);
    if (dragRef.current) {
      const wasMoved = dragRef.current.moved;
      dragRef.current = null;
      setIsDragging(false);
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      if (wasMoved) return;
    }

    // Handle click on door or wall
    const hit = hitTest(sx, sy);
    if (hit?.kind === "door") {
      onToggleDoor(hit.door.id);
    } else if (hit?.kind === "wall") {
      onCycleWallMaterial(hit.wall.id);
    }
  };

  const handlePointerLeave = () => {
    if (!dragRef.current) {
      setHover(null);
    }
  };

  // Cursor style based on hovered entity
  const cursorClass = useMemo(() => {
    if (isDragging) return "cursor-grabbing";
    if (viewMode === "split" && hover) {
      const splitX = transform.originX + transform.fpWidthPx * splitRatio;
      if (Math.abs(hover.sx - splitX) <= 18) return "cursor-ew-resize";
    }
    if (hover?.entity?.kind === "node") {
      return "cursor-grab";
    }
    if (hover?.entity?.kind === "door" || hover?.entity?.kind === "wall") {
      return "cursor-pointer";
    }
    return "cursor-crosshair";
  }, [isDragging, viewMode, hover, transform.originX, transform.fpWidthPx, splitRatio]);

  // Tooltip position clamped inside canvas bounds
  const tooltipLeft = hover
    ? clamp(hover.sx + 16, 12, Math.max(12, size.width - 235))
    : 0;
  const tooltipTop = hover
    ? clamp(hover.sy - 14, 12, Math.max(12, size.height - 98))
    : 0;

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full overflow-hidden select-none bg-zinc-50"
    >
      <canvas
        ref={canvasRef}
        className={`block h-full w-full touch-none ${cursorClass}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerLeave}
      />

      {/* Minimal Bottom-Left Legend */}
      <div className="pointer-events-none absolute bottom-3 left-3 z-10 flex items-center gap-3 rounded-lg border bg-background/95 px-3 py-1.5 text-[11px] text-muted-foreground shadow-xs backdrop-blur-xs">
        <div className="flex items-center gap-2.5">
          {(
            Object.entries(WALL_STYLES) as Array<
              [WallMaterial, (typeof WALL_STYLES)[WallMaterial]]
            >
          ).map(([key, item]) => (
            <div key={key} className="flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: item.color }}
              />
              <span>{item.label}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Signal Strength Scale (Bottom-Right) */}
      <div className="pointer-events-none absolute bottom-3 right-3 z-10 hidden items-center gap-2 rounded-lg border bg-background/95 px-2.5 py-1.5 text-[10px] text-muted-foreground shadow-xs backdrop-blur-xs lg:flex">
        <span className="font-mono tabular-nums text-destructive">-85 dBm</span>
        <div
          className="h-2 w-24 rounded-full"
          style={{
            background:
              "linear-gradient(90deg, #b91c1c 0%, #ef4444 28%, #f59e0b 52%, #34d399 76%, #06d6a0 100%)",
          }}
        />
        <span className="font-mono tabular-nums text-emerald-600">-45 dBm</span>
      </div>

      {/* Compare mode hint when only 1 router is present */}
      {viewMode === "split" && nodes.length <= 1 && (
        <div className="pointer-events-none absolute bottom-12 left-1/2 z-10 -translate-x-1/2 rounded-full border bg-background/95 px-3 py-1 text-[11px] text-muted-foreground shadow-xs backdrop-blur-xs">
          Click &ldquo;Fix my Wi-Fi&rdquo; or drag a router to compare Before vs. After
        </div>
      )}

      {/* Clean Light Hover Tooltip */}
      {hover && (hover.inBounds || hover.entity) && (
        <div
          className="pointer-events-none absolute z-20 min-w-[175px] max-w-[230px] rounded-lg border bg-popover px-3 py-2 text-xs text-popover-foreground shadow-md"
          style={{ left: tooltipLeft, top: tooltipTop }}
        >
          {hover.entity?.kind === "wall" && (
            <div className="mb-1.5 border-b pb-1">
              <div className="font-medium">
                {WALL_STYLES[hover.entity.wall.material].label} (
                {WALL_STYLES[hover.entity.wall.material].lossHint})
              </div>
              <div className="text-[10px] text-muted-foreground">
                Click to cycle wall material
              </div>
            </div>
          )}
          {hover.entity?.kind === "door" && (
            <div className="mb-1.5 border-b pb-1">
              <div className="font-medium">
                {hover.entity.door.label || "Door"}:{" "}
                <span
                  className={
                    hover.entity.door.is_open
                      ? "text-emerald-600"
                      : "text-amber-600"
                  }
                >
                  {hover.entity.door.is_open ? "Open" : "Closed"}
                </span>
              </div>
              <div className="text-[10px] text-muted-foreground">
                Click to toggle door
              </div>
            </div>
          )}
          {hover.entity?.kind === "node" && (
            <div className="mb-1.5 border-b pb-1">
              <div className="font-medium">{hover.entity.node.label}</div>
              <div className="text-[10px] text-muted-foreground">
                Drag to move · {hover.entity.node.tx_power_dbm} dBm
              </div>
            </div>
          )}

          {hover.inBounds && (
            <div className="flex items-center justify-between gap-3 font-mono text-[11px]">
              <span className="text-muted-foreground">
                ({hover.wx.toFixed(1)}m, {hover.wy.toFixed(1)}m)
              </span>
              {hover.rssiDbm !== null && (
                <span className="font-semibold">
                  {hover.rssiDbm.toFixed(1)} dBm
                </span>
              )}
            </div>
          )}
          {hover.inBounds && hover.mbps !== null && (
            <div className="mt-0.5 flex items-center justify-between text-[11px]">
              <span className="text-muted-foreground">Est. Speed</span>
              <span className="font-mono font-semibold">{hover.mbps} Mbps</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default RFCanvas;
