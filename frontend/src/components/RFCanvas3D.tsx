import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { FDTDSimulator } from "../engine/fdtd";
import type { RFCanvasProps } from "./RFCanvas";
import type {
  BackhaulLink,
  DoorSegment,
  FloorplanGeometry,
  RoomPolygon,
  RouterNode,
  SimulationResponse,
  WallMaterial,
  WallSegment,
} from "../types";

const BASE_WALL_HEIGHT = 0.72;
const FULL_WALL_HEIGHT = 1.65;
const CAP_THICKNESS = 0.042;
const RAY_HEIGHT_Y = 0.34;

const WALL_STYLES: Record<
  WallMaterial,
  {
    bodyColor: string;
    capColor: string;
    label: string;
    lossDb: number;
    lossHint: string;
    minThickness: number;
    opacity?: number;
    roughness: number;
    metalness: number;
  }
> = {
  reinforced_concrete_shelter: {
    bodyColor: "#E7E5E4",
    capColor: "#D97706",
    label: "Bomb Shelter",
    lossDb: 28,
    lossHint: "28 dB",
    minThickness: 0.3,
    roughness: 0.88,
    metalness: 0.04,
  },
  structural_concrete: {
    bodyColor: "#E2E8F0",
    capColor: "#27272A",
    label: "Concrete",
    lossDb: 16,
    lossHint: "16 dB",
    minThickness: 0.2,
    roughness: 0.86,
    metalness: 0.03,
  },
  brick: {
    bodyColor: "#F1F5F9",
    capColor: "#E11D48",
    label: "Brick",
    lossDb: 10,
    lossHint: "10 dB",
    minThickness: 0.15,
    roughness: 0.84,
    metalness: 0.02,
  },
  drywall: {
    bodyColor: "#F8FAFC",
    capColor: "#94A3B8",
    label: "Drywall",
    lossDb: 3.5,
    lossHint: "3.5 dB",
    minThickness: 0.11,
    roughness: 0.78,
    metalness: 0.0,
  },
  glass: {
    bodyColor: "#BAE6FD",
    capColor: "#0284C7",
    label: "Glass",
    lossDb: 6,
    lossHint: "6 dB",
    minThickness: 0.08,
    opacity: 0.34,
    roughness: 0.14,
    metalness: 0.12,
  },
};

const LEGEND_COLORS: Record<WallMaterial, string> = {
  reinforced_concrete_shelter: "#D97706",
  structural_concrete: "#27272A",
  brick: "#E11D48",
  drywall: "#94A3B8",
  glass: "#0284C7",
};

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

type SplitDisplayMode = "split" | "before" | "after";

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

function isExteriorLedgeRoom(room: RoomPolygon): boolean {
  const n = room.name.toLowerCase();
  return n.includes("air-con") || n.includes("aircon") || n.includes("ac ledge");
}

function pointInPolygon(px: number, py: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function isPointInsideUnit(fp: FloorplanGeometry, wx: number, wy: number): boolean {
  if (wx < 0 || wx > fp.width_m || wy < 0 || wy > fp.height_m) return false;
  if (!fp.rooms || fp.rooms.length === 0) return true;
  for (const room of fp.rooms) {
    if (pointInPolygon(wx, wy, room.polygon)) return true;
  }
  return false;
}

function rssiToRgb(dbm: number): [number, number, number] {
  const stops: Array<{ dbm: number; r: number; g: number; b: number }> = [
    { dbm: -88, r: 159, g: 18, b: 57 },
    { dbm: -80, r: 225, g: 29, b: 72 },
    { dbm: -72, r: 251, g: 113, b: 133 },
    { dbm: -67, r: 251, g: 191, b: 36 },
    { dbm: -61, r: 52, g: 211, b: 153 },
    { dbm: -53, r: 16, g: 185, b: 129 },
    { dbm: -44, r: 5, g: 150, b: 105 },
  ];

  if (dbm <= stops[0].dbm) return [stops[0].r, stops[0].g, stops[0].b];
  const last = stops[stops.length - 1];
  if (dbm >= last.dbm) return [last.r, last.g, last.b];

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

function estimateMbps(rssiDbm: number, bandGHz: number): number {
  if (rssiDbm <= -86) return 0;
  const maxRate = bandGHz >= 5.8 ? 1150 : bandGHz >= 4.5 ? 860 : 280;
  const norm = clamp((rssiDbm + 85) / 40, 0, 1);
  return Math.round(maxRate * Math.pow(norm, 1.55));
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

  return lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);
}

/**
 * Builds an alpha mask (0..255) matching the exact interior apartment rooms
 * so heatmaps, waves, and blueprints never bleed into void corners outside walls.
 */
function buildFootprintAlphaMask(
  fp: FloorplanGeometry,
  texW: number,
  texH: number,
  includeExteriorLedges = false,
  dilatePx = 3
): Uint8Array {
  const mask = new Uint8Array(texW * texH);
  if (!fp.rooms || fp.rooms.length === 0) {
    mask.fill(255);
    return mask;
  }

  const interiorRooms = includeExteriorLedges
    ? fp.rooms
    : fp.rooms.filter((r) => !isExteriorLedgeRoom(r));
  const roomsToDraw = interiorRooms.length > 0 ? interiorRooms : fp.rooms;

  const canvas = document.createElement("canvas");
  canvas.width = texW;
  canvas.height = texH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    mask.fill(255);
    return mask;
  }

  ctx.clearRect(0, 0, texW, texH);
  ctx.fillStyle = "#FFFFFF";
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineJoin = "round";
  ctx.lineWidth = dilatePx * 2;

  for (const room of roomsToDraw) {
    if (room.polygon.length < 3) continue;
    ctx.beginPath();
    room.polygon.forEach(([px, py], idx) => {
      const cx = (px / fp.width_m) * texW;
      const cy = (py / fp.height_m) * texH;
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fill();
    if (dilatePx > 0) ctx.stroke();
  }

  const img = ctx.getImageData(0, 0, texW, texH).data;
  for (let i = 0; i < texW * texH; i++) {
    mask[i] = img[(i << 2) + 3];
  }
  return mask;
}

/**
 * Creates a smooth upsampled heatmap texture with crisp iso-dBm contour lines
 * (-54 dBm gigabit, -62 dBm target SLA, -67 dBm dead-zone boundary) clipped to the unit footprint.
 */
function createHeatmapTexture(
  fp: FloorplanGeometry,
  primarySim: SimulationResponse | null,
  mode: "full" | "deadzone_tint" | "split",
  secondarySim?: SimulationResponse | null
): THREE.CanvasTexture | null {
  const simA = primarySim;
  if (!simA || !simA.rssi_grid || simA.rssi_grid.length === 0) return null;

  const texW = 384;
  const texH = Math.max(192, Math.round(texW * (fp.height_m / Math.max(1, fp.width_m))));
  const mask = buildFootprintAlphaMask(fp, texW, texH, false, 3);

  const canvas = document.createElement("canvas");
  canvas.width = texW;
  canvas.height = texH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const img = ctx.createImageData(texW, texH);
  const data = img.data;
  const splitCol = Math.floor(texW * 0.5);

  // Pre-sample RSSI scalar field, then apply 2 separable Gaussian-like passes
  // (without crossing splitCol in split mode) so iso-contours are silky-smooth curves, never grid staircases!
  const rawField = new Float32Array(texW * texH);
  for (let y = 0; y < texH; y++) {
    const wy = (y / (texH - 1)) * fp.height_m;
    for (let x = 0; x < texW; x++) {
      const wx = (x / (texW - 1)) * fp.width_m;
      const useB = mode === "split" && x >= splitCol && secondarySim;
      const val = sampleRssi(useB ? secondarySim! : simA, fp, wx, wy) ?? -90;
      rawField[y * texW + x] = val;
    }
  }

  const tmpField = new Float32Array(texW * texH);
  const dbmField = new Float32Array(texW * texH);
  const radius = 5;
  let src = rawField;
  let dst = dbmField;
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < texH; y++) {
      const row = y * texW;
      for (let x = 0; x < texW; x++) {
        const minX =
          mode === "split" && x >= splitCol
            ? Math.max(splitCol, x - radius)
            : Math.max(0, x - radius);
        const maxX =
          mode === "split" && x < splitCol
            ? Math.min(splitCol - 1, x + radius)
            : Math.min(texW - 1, x + radius);
        let sum = 0;
        let cnt = 0;
        for (let kx = minX; kx <= maxX; kx++) {
          sum += src[row + kx];
          cnt++;
        }
        tmpField[row + x] = sum / cnt;
      }
    }
    for (let y = 0; y < texH; y++) {
      const minY = Math.max(0, y - radius);
      const maxY = Math.min(texH - 1, y + radius);
      const cnt = maxY - minY + 1;
      for (let x = 0; x < texW; x++) {
        let sum = 0;
        for (let ky = minY; ky <= maxY; ky++) {
          sum += tmpField[ky * texW + x];
        }
        dst[y * texW + x] = sum / cnt;
      }
    }
    src = dst;
  }

  const contourLevels = mode === "deadzone_tint" ? [-67] : [-54, -62, -67];

  for (let y = 0; y < texH; y++) {
    for (let x = 0; x < texW; x++) {
      const i = y * texW + x;
      const idx = i << 2;
      const footAlpha = mask[i];
      if (footAlpha === 0) {
        data[idx + 3] = 0;
        continue;
      }

      const dbm = dbmField[i];
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;

      if (mode === "full" || mode === "split") {
        const [cr, cg, cb] = rssiToRgb(dbm);
        r = Math.round(lerp(255, cr, 0.74));
        g = Math.round(lerp(255, cg, 0.74));
        b = Math.round(lerp(255, cb, 0.74));
        a = 232;
      } else {
        if (dbm < -67) {
          const sev = clamp((-67 - dbm) / 17, 0, 1);
          r = 225;
          g = 29;
          b = 72;
          a = Math.round(28 + sev * 95);
        } else if (dbm > -58) {
          const str = clamp((dbm + 58) / 16, 0, 1);
          r = 16;
          g = 185;
          b = 129;
          a = Math.round(str * 28);
        } else {
          a = 0;
        }
      }

      // Smooth anti-aliased iso-contour lines via screen-space gradient distance
      if (
        x > 0 &&
        x < texW - 1 &&
        y > 0 &&
        y < texH - 1 &&
        mask[i - 1] > 0 &&
        mask[i + 1] > 0 &&
        mask[i - texW] > 0 &&
        mask[i + texW] > 0 &&
        !(mode === "split" && Math.abs(x - splitCol) <= 2)
      ) {
        const gx = 0.5 * (dbmField[i + 1] - dbmField[i - 1]);
        const gy = 0.5 * (dbmField[i + texW] - dbmField[i - texW]);
        const grad = Math.hypot(gx, gy);
        if (grad > 1e-4) {
          for (const lv of contourLevels) {
            const pxDist = Math.abs(dbm - lv) / grad;
            if (pxDist < 1.35) {
              const lineBlend = clamp(1.35 - pxDist, 0, 1) * 0.85;
              let lr = 255;
              let lg = 255;
              let lb = 255;
              let la = 220;
              if (lv === -67) {
                lr = 190;
                lg = 18;
                lb = 60;
                la = 225;
              } else if (lv === -62) {
                lr = 15;
                lg = 118;
                lb = 110;
                la = 195;
              } else {
                lr = 240;
                lg = 253;
                lb = 250;
                la = 225;
              }
              r = Math.round(lerp(r || 255, lr, lineBlend));
              g = Math.round(lerp(g || 255, lg, lineBlend));
              b = Math.round(lerp(b || 255, lb, lineBlend));
              a = Math.round(Math.max(a, la * lineBlend));
              break;
            }
          }
        }
      }

      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = Math.round((a * footAlpha) / 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

function createHazardTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.fillStyle = "#F8FAFC";
    ctx.fillRect(0, 0, 128, 128);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 8;
    for (let i = -128; i < 256; i += 28) {
      ctx.beginPath();
      ctx.moveTo(i, 128);
      ctx.lineTo(i + 128, 0);
      ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2.2, 2.2);
  return tex;
}

/**
 * Renders a crisp architectural room name decal flat onto the 3D floor (zero floating pill clutter).
 */
function createFloorRoomDecal(
  text: string,
  isShelter: boolean,
  isForbidden: boolean,
  maxRoomWidthM = 2.2
): { mesh: THREE.Mesh; widthM: number; heightM: number } {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 176;
  const ctx = canvas.getContext("2d");
  const upper = text.toUpperCase();
  const isNarrow = maxRoomWidthM < 1.75 && upper.includes(" ");

  if (ctx) {
    ctx.clearRect(0, 0, 512, 176);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";

    const mainFill = isShelter
      ? "#B45309"
      : isForbidden
      ? "#475569"
      : "#1E293B";

    if (isNarrow) {
      const words = upper.split(/\s+/);
      const mid = Math.ceil(words.length / 2);
      const line1 = words.slice(0, mid).join(" ");
      const line2 = words.slice(mid).join(" ");
      ctx.font = "700 34px Inter, system-ui, -apple-system, sans-serif";
      ctx.lineWidth = 10;
      ctx.strokeText(line1, 256, isForbidden ? 48 : 66);
      ctx.strokeText(line2, 256, isForbidden ? 88 : 108);
      ctx.fillStyle = mainFill;
      ctx.fillText(line1, 256, isForbidden ? 48 : 66);
      ctx.fillText(line2, 256, isForbidden ? 88 : 108);

      if (isShelter || isForbidden) {
        const sub = isShelter ? "28 dB SHIELD" : "NO-PLACE";
        ctx.font = "600 22px Inter, system-ui, -apple-system, sans-serif";
        ctx.lineWidth = 7;
        ctx.strokeText(sub, 256, 132);
        ctx.fillStyle = isShelter ? "#D97706" : "#64748B";
        ctx.fillText(sub, 256, 132);
      }
    } else {
      ctx.font = "700 32px Inter, system-ui, -apple-system, sans-serif";
      ctx.lineWidth = 10;
      ctx.strokeText(upper, 256, isForbidden ? 68 : 88);
      ctx.fillStyle = mainFill;
      ctx.fillText(upper, 256, isForbidden ? 68 : 88);

      if (isShelter || isForbidden) {
        const sub = isShelter ? "28 dB SHIELD" : "NO-PLACE";
        ctx.font = "600 21px Inter, system-ui, -apple-system, sans-serif";
        ctx.lineWidth = 7;
        ctx.strokeText(sub, 256, 114);
        ctx.fillStyle = isShelter ? "#D97706" : "#64748B";
        ctx.fillText(sub, 256, 114);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;

  const widthM = clamp(maxRoomWidthM * 0.82, 0.95, 2.05);
  const heightM = widthM * (176 / 512);
  const geo = new THREE.PlaneGeometry(widthM, heightM);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    opacity: 0.96,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 5;
  return { mesh, widthM, heightM };
}

/**
 * Splits a wall segment around any collinear doors so 3D doorways are cleanly carved out.
 */
function subtractDoorsFromWall(
  wall: WallSegment,
  doors: DoorSegment[]
): Array<{ x1: number; y1: number; x2: number; y2: number }> {
  const dx = wall.x2 - wall.x1;
  const dy = wall.y2 - wall.y1;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return [];

  const ux = dx / len;
  const uy = dy / len;
  const cuts: Array<[number, number]> = [];

  for (const door of doors) {
    const ddx = door.x2 - door.x1;
    const ddy = door.y2 - door.y1;
    const dlen = Math.hypot(ddx, ddy);
    if (dlen < 1e-4) continue;

    const dot = Math.abs((ddx / dlen) * ux + (ddy / dlen) * uy);
    if (dot < 0.92) continue;

    const mx = (door.x1 + door.x2) * 0.5 - wall.x1;
    const my = (door.y1 + door.y2) * 0.5 - wall.y1;
    const perp = Math.abs(mx * -uy + my * ux);
    if (perp > Math.max(0.28, wall.thickness_m + 0.16)) continue;

    const t1 = (door.x1 - wall.x1) * ux + (door.y1 - wall.y1) * uy;
    const t2 = (door.x2 - wall.x1) * ux + (door.y2 - wall.y1) * uy;
    const lo = clamp(Math.min(t1, t2) - 0.02, 0, len);
    const hi = clamp(Math.max(t1, t2) + 0.02, 0, len);
    if (hi - lo > 0.05) {
      cuts.push([lo, hi]);
    }
  }

  if (cuts.length === 0) {
    return [{ x1: wall.x1, y1: wall.y1, x2: wall.x2, y2: wall.y2 }];
  }

  cuts.sort((a, b) => a[0] - b[0]);
  const merged: Array<[number, number]> = [];
  for (const c of cuts) {
    if (merged.length === 0 || c[0] > merged[merged.length - 1][1]) {
      merged.push([c[0], c[1]]);
    } else {
      merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], c[1]);
    }
  }

  const segments: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  let cursor = 0;
  for (const [lo, hi] of merged) {
    if (lo - cursor > 0.04) {
      segments.push({
        x1: wall.x1 + ux * cursor,
        y1: wall.y1 + uy * cursor,
        x2: wall.x1 + ux * lo,
        y2: wall.y1 + uy * lo,
      });
    }
    cursor = hi;
  }
  if (len - cursor > 0.04) {
    segments.push({
      x1: wall.x1 + ux * cursor,
      y1: wall.y1 + uy * cursor,
      x2: wall.x2,
      y2: wall.y2,
    });
  }

  return segments;
}

/**
 * Determines whether a wall segment lies on the exterior boundary of the apartment
 * and returns its outward 2D normal (nx, nz) for Sims-style dynamic camera cutaway.
 */
function computeWallExteriorNormal(
  fp: FloorplanGeometry,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): { isExterior: boolean; outNx: number; outNz: number } {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return { isExterior: false, outNx: 0, outNz: 0 };

  const nx = -dy / len;
  const ny = dx / len;
  const mx = (x1 + x2) * 0.5;
  const my = (y1 + y2) * 0.5;
  const probe = 0.42;

  const sideAInside =
    fp.rooms && fp.rooms.length > 0
      ? fp.rooms.some(
          (r) => !isExteriorLedgeRoom(r) && pointInPolygon(mx + nx * probe, my + ny * probe, r.polygon)
        )
      : mx + nx * probe > 0.15 &&
        mx + nx * probe < fp.width_m - 0.15 &&
        my + ny * probe > 0.15 &&
        my + ny * probe < fp.height_m - 0.15;

  const sideBInside =
    fp.rooms && fp.rooms.length > 0
      ? fp.rooms.some(
          (r) => !isExteriorLedgeRoom(r) && pointInPolygon(mx - nx * probe, my - ny * probe, r.polygon)
        )
      : mx - nx * probe > 0.15 &&
        mx - nx * probe < fp.width_m - 0.15 &&
        my - ny * probe > 0.15 &&
        my - ny * probe < fp.height_m - 0.15;

  if (sideAInside && !sideBInside) {
    return { isExterior: true, outNx: -nx, outNz: -ny };
  }
  if (sideBInside && !sideAInside) {
    return { isExterior: true, outNx: nx, outNz: ny };
  }
  return { isExterior: false, outNx: 0, outNz: 0 };
}

/**
 * 2D line segment intersection param t along ray P->Q against obstacle A->B.
 */
function intersectRaySegment(
  px: number,
  py: number,
  qx: number,
  qy: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): { t: number; x: number; y: number } | null {
  const rx = qx - px;
  const ry = qy - py;
  const sx = bx - ax;
  const sy = by - ay;
  const denom = rx * sy - ry * sx;
  if (Math.abs(denom) < 1e-6) return null;

  const qpx = ax - px;
  const qpy = ay - py;
  const t = (qpx * sy - qpy * sx) / denom;
  const u = (qpx * ry - qpy * rx) / denom;

  if (t > 0.025 && t < 0.975 && u >= -0.01 && u <= 1.01) {
    return { t, x: px + t * rx, y: py + t * ry };
  }
  return null;
}

function lossBudgetToColor(cumLossDb: number): string {
  if (cumLossDb <= 7.5) return "#10B981"; // Clear / light drywall: Emerald
  if (cumLossDb <= 19) return "#F59E0B"; // 1 concrete/brick wall: Amber
  return "#EF4444"; // 2+ walls or bomb shelter: Crimson
}

function disposeObjectTree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    const mat = mesh.material;
    if (Array.isArray(mat)) {
      for (const m of mat) {
        disposeMaterial(m);
      }
    } else if (mat) {
      disposeMaterial(mat);
    }
  });
}

function disposeMaterial(mat: THREE.Material): void {
  const std = mat as THREE.MeshStandardMaterial;
  if (std.map) std.map.dispose();
  if (std.alphaMap) std.alphaMap.dispose();
  if (std.emissiveMap) std.emissiveMap.dispose();
  mat.dispose();
}

interface WallRevealRig {
  group: THREE.Group;
  wx: number;
  wz: number;
  isExterior: boolean;
  outNx: number;
  outNz: number;
  currentScaleY: number;
  startMs: number;
  endMs: number;
  capMat?: THREE.MeshStandardMaterial;
}

interface DoorRig {
  id: string;
  holder: THREE.Group;
  pivot: THREE.Group;
  leafMat: THREE.MeshStandardMaterial;
  capMat: THREE.MeshStandardMaterial;
  wx: number;
  wz: number;
  isExterior: boolean;
  outNx: number;
  outNz: number;
  currentAngle: number;
  targetAngle: number;
}

interface NodeRig {
  id: string;
  group: THREE.Group;
  pulseRing: THREE.Mesh;
  pulseMat: THREE.MeshBasicMaterial;
  pulseRing2: THREE.Mesh;
  pulseMat2: THREE.MeshBasicMaterial;
  isPrimary: boolean;
}

interface BackhaulRig {
  curve: THREE.QuadraticBezierCurve3;
  pulseDot: THREE.Mesh;
  tubeMat: THREE.MeshStandardMaterial;
  speed: number;
  phase: number;
}

interface PenetrationRayRig {
  start: THREE.Vector3;
  end: THREE.Vector3;
  pulseDot: THREE.Mesh;
  dotMat: THREE.MeshBasicMaterial;
  impactRings: THREE.Mesh[];
  phase: number;
  speed: number;
}

export type RFCanvas3DProps = RFCanvasProps & {
  showUnderlay?: boolean;
};

export function RFCanvas3D({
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
}: RFCanvas3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);

  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 960,
    height: 640,
  });
  const [hover, setHover] = useState<HoverState | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [splitDisplay, setSplitDisplay] = useState<SplitDisplayMode>("split");
  const [cutawayWalls, setCutawayWalls] = useState<boolean>(true);
  const [showRays, setShowRays] = useState<boolean>(true);
  const [planVisible, setPlanVisible] = useState<boolean>(Boolean(showUnderlay && false));

  // Direct DOM refs for 60fps projected floating callouts (Routers & Backhaul only)
  const nodeLabelRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const backhaulLabelRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  // Three.js scene refs
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  const staticGroupRef = useRef<THREE.Group | null>(null);
  const roomDecalGroupRef = useRef<THREE.Group | null>(null);
  const underlayGroupRef = useRef<THREE.Group | null>(null);
  const doorGroupRef = useRef<THREE.Group | null>(null);
  const nodeGroupRef = useRef<THREE.Group | null>(null);
  const backhaulGroupRef = useRef<THREE.Group | null>(null);
  const rayGroupRef = useRef<THREE.Group | null>(null);

  const underlayMeshRef = useRef<THREE.Mesh | null>(null);
  const underlayLoadedRef = useRef<boolean>(false);
  const heatmapMeshRef = useRef<THREE.Mesh | null>(null);
  const heatmapTargetOpacityRef = useRef<number>(0.9);
  const splitDividerRef = useRef<THREE.Mesh | null>(null);

  // High-contrast floor wave texture refs
  const waveMeshRef = useRef<THREE.Mesh | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const waveTextureRef = useRef<THREE.CanvasTexture | null>(null);
  const waveImgDataRef = useRef<ImageData | null>(null);
  const waveFootprintMaskRef = useRef<Uint8Array | null>(null);

  const prevFloorplanIdRef = useRef<string>(floorplan.id);
  const revealStartMsRef = useRef<number>(performance.now());

  const wallRevealRigsRef = useRef<WallRevealRig[]>([]);
  const doorRigsRef = useRef<Map<string, DoorRig>>(new Map());
  const nodeRigsRef = useRef<NodeRig[]>([]);
  const backhaulRigsRef = useRef<BackhaulRig[]>([]);
  const rayRigsRef = useRef<PenetrationRayRig[]>([]);
  const interactiveMeshesRef = useRef<THREE.Object3D[]>([]);

  // FDTD simulator ref
  const fdtdRef = useRef<FDTDSimulator | null>(null);

  // Camera smooth preset transition ref
  const cameraAnimRef = useRef<{
    active: boolean;
    startPos: THREE.Vector3;
    endPos: THREE.Vector3;
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    startTime: number;
    durationMs: number;
  } | null>(null);

  // Drag state ref
  const dragRef = useRef<{
    kind: "node";
    id: string;
    moved: boolean;
    startClientX: number;
    startClientY: number;
  } | null>(null);

  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);

  // Latest props ref for RAF loop & event handlers
  const latestRef = useRef({
    floorplan,
    nodes,
    baselineSim,
    currentSim,
    bandGHz,
    viewMode,
    splitDisplay,
    showUnderlay: planVisible,
    cutawayWalls,
    showRays,
    onToggleDoor,
    onCycleWallMaterial,
    onMoveNode,
  });
  latestRef.current = {
    floorplan,
    nodes,
    baselineSim,
    currentSim,
    bandGHz,
    viewMode,
    splitDisplay,
    showUnderlay: planVisible,
    cutawayWalls,
    showRays,
    onToggleDoor,
    onCycleWallMaterial,
    onMoveNode,
  };

  const activeBackhaulLinks: BackhaulLink[] = useMemo(() => {
    if (viewMode === "split" && splitDisplay === "before") return [];
    return currentSim?.backhaul_links ?? [];
  }, [currentSim, viewMode, splitDisplay]);

  const toWorld = (fp: FloorplanGeometry, x: number, y: number): [number, number] => [
    x - fp.width_m * 0.5,
    y - fp.height_m * 0.5,
  ];

  const getPresetCamera = (
    preset: "iso" | "top",
    fp: FloorplanGeometry
  ): { pos: THREE.Vector3; target: THREE.Vector3 } => {
    const diag = Math.hypot(fp.width_m, fp.height_m);
    const target = new THREE.Vector3(0, 0, 0.15);
    if (preset === "top") {
      return {
        pos: new THREE.Vector3(0, diag * 1.08, 0.18),
        target: new THREE.Vector3(0, 0, 0),
      };
    }
    // Slightly higher, cleaner architectural isometric angle for maximum floor legibility
    return {
      pos: new THREE.Vector3(diag * 0.22, diag * 0.82, diag * 0.68),
      target,
    };
  };

  const animateCameraTo = (preset: "iso" | "top") => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const { pos, target } = getPresetCamera(preset, latestRef.current.floorplan);
    cameraAnimRef.current = {
      active: true,
      startPos: camera.position.clone(),
      endPos: pos,
      startTarget: controls.target.clone(),
      endTarget: target,
      startTime: performance.now(),
      durationMs: 420,
    };
  };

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

  // Initialize Three.js scene, lights, renderer, controls & RAF loop once
  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#F4F6F9");
    scene.fog = new THREE.Fog("#F4F6F9", 40, 86);
    sceneRef.current = scene;

    const initW = mount.clientWidth || 960;
    const initH = mount.clientHeight || 640;

    const camera = new THREE.PerspectiveCamera(38, initW / initH, 0.1, 150);
    const initialCam = getPresetCamera("iso", latestRef.current.floorplan);
    camera.position.copy(initialCam.pos);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(initW, initH);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.04;
    mount.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.075;
    controls.minPolarAngle = 0.06;
    controls.maxPolarAngle = Math.PI / 2 - 0.1;
    controls.minDistance = 4.5;
    controls.maxDistance = 42;
    controls.target.copy(initialCam.target);
    controls.update();
    controlsRef.current = controls;

    const cancelCamAnim = () => {
      if (cameraAnimRef.current) cameraAnimRef.current.active = false;
    };
    controls.addEventListener("start", cancelCamAnim);

    // Bright architectural daylight studio rig
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xe2e8f0, 1.25);
    hemiLight.position.set(0, 22, 0);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
    keyLight.position.set(9, 19, 11);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 2048;
    keyLight.shadow.mapSize.height = 2048;
    keyLight.shadow.camera.near = 2;
    keyLight.shadow.camera.far = 48;
    keyLight.shadow.camera.left = -14;
    keyLight.shadow.camera.right = 14;
    keyLight.shadow.camera.top = 14;
    keyLight.shadow.camera.bottom = -14;
    keyLight.shadow.bias = -0.0004;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xe0f2fe, 0.4);
    fillLight.position.set(-12, 12, -10);
    scene.add(fillLight);

    // Subtle studio ground grid beneath the apartment slab
    const studioGrid = new THREE.GridHelper(48, 48, 0xd4d4d8, 0xe4e4e7);
    studioGrid.position.y = -0.145;
    const gridMats = Array.isArray(studioGrid.material)
      ? studioGrid.material
      : [studioGrid.material];
    for (const gm of gridMats) {
      gm.transparent = true;
      gm.opacity = 0.38;
    }
    scene.add(studioGrid);

    // Scene layer groups
    const staticGroup = new THREE.Group();
    const roomDecalGroup = new THREE.Group();
    const underlayGroup = new THREE.Group();
    const doorGroup = new THREE.Group();
    const nodeGroup = new THREE.Group();
    const backhaulGroup = new THREE.Group();
    const rayGroup = new THREE.Group();
    scene.add(
      staticGroup,
      underlayGroup,
      roomDecalGroup,
      doorGroup,
      rayGroup,
      nodeGroup,
      backhaulGroup
    );

    staticGroupRef.current = staticGroup;
    roomDecalGroupRef.current = roomDecalGroup;
    underlayGroupRef.current = underlayGroup;
    doorGroupRef.current = doorGroup;
    nodeGroupRef.current = nodeGroup;
    backhaulGroupRef.current = backhaulGroup;
    rayGroupRef.current = rayGroup;

    const projVec = new THREE.Vector3();
    let rafId = 0;
    let prevMs = performance.now();

    interface ProjectedBadge {
      el: HTMLDivElement;
      sx: number;
      sy: number;
      alpha: number;
      priority: number;
    }

    const computeProjection = (
      el: HTMLDivElement | undefined,
      wx: number,
      wy: number,
      wz: number,
      w: number,
      h: number,
      alpha: number,
      priority: number,
      out: ProjectedBadge[]
    ) => {
      if (!el) return;
      if (alpha <= 0.01) {
        el.style.opacity = "0";
        return;
      }
      projVec.set(wx, wy, wz).project(camera);
      if (projVec.z > 1 || projVec.z < -1) {
        el.style.opacity = "0";
        return;
      }
      const sx = (projVec.x * 0.5 + 0.5) * w;
      const sy = (-projVec.y * 0.5 + 0.5) * h;
      if (sx < -80 || sx > w + 80 || sy < -50 || sy > h + 50) {
        el.style.opacity = "0";
        return;
      }
      out.push({ el, sx, sy, alpha, priority });
    };

    const tick = (nowMs: number) => {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (nowMs - prevMs) / 1000);
      prevMs = nowMs;

      const {
        viewMode: activeMode,
        floorplan: fp,
        nodes: activeNodes,
        showUnderlay: isUnderlayOn,
        cutawayWalls: isCutaway,
        showRays: areRaysVisible,
      } = latestRef.current;

      const revealElapsed = Math.max(0, nowMs - revealStartMsRef.current);
      const stage1 = easeOutCubic(clamp(revealElapsed / 280, 0, 1));
      const stage3 = easeOutCubic(clamp((revealElapsed - 750) / 340, 0, 1));

      // Smooth camera preset animation
      const camAnim = cameraAnimRef.current;
      if (camAnim && camAnim.active) {
        const rawT = clamp((nowMs - camAnim.startTime) / camAnim.durationMs, 0, 1);
        const ease = 1 - Math.pow(1 - rawT, 3);
        camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
        controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
        if (rawT >= 1) camAnim.active = false;
      }
      controls.update();

      // Stage 1: Real floorplan underlay blueprint fade-in + flat room decal toggle
      const underlayMesh = underlayMeshRef.current;
      const hasBlueprint = Boolean(isUnderlayOn && underlayLoadedRef.current);
      if (underlayMesh) {
        underlayMesh.visible = hasBlueprint;
        if (hasBlueprint) {
          const uMat = underlayMesh.material as THREE.MeshBasicMaterial;
          uMat.opacity = (activeMode === "waves" ? 0.52 : 0.42) * stage1;
        }
      }
      if (roomDecalGroupRef.current) {
        roomDecalGroupRef.current.visible = !hasBlueprint && stage1 > 0.05;
      }

      // Stage 2: Architectural cutaway walls + Sims-style front-wall auto-lowering
      const fullRatio = FULL_WALL_HEIGHT / BASE_WALL_HEIGHT;
      for (const wRig of wallRevealRigsRef.current) {
        const raw = clamp(
          (revealElapsed - wRig.startMs) / Math.max(1, wRig.endMs - wRig.startMs),
          0,
          1
        );
        const revealScale = easeOutCubic(raw);

        let targetHeightFactor = isCutaway ? 1.0 : fullRatio;
        if (isCutaway && wRig.isExterior) {
          // Vector from wall center to camera in XZ plane
          const vx = camera.position.x - wRig.wx;
          const vz = camera.position.z - wRig.wz;
          const vLen = Math.hypot(vx, vz) || 1;
          const facing = (vx / vLen) * wRig.outNx + (vz / vLen) * wRig.outNz;
          // Also check camera elevation: when nearly top-down, keep crisp uniform height
          const horizFactor = clamp(vLen / Math.max(2, camera.position.y * 1.15), 0, 1);
          if (facing > 0.15) {
            const dip = clamp((facing - 0.15) / 0.45, 0, 1) * horizFactor;
            targetHeightFactor = lerp(1.0, 0.34, dip);
          }
        }

        const desiredScaleY = Math.max(0.001, revealScale * targetHeightFactor);
        wRig.currentScaleY += (desiredScaleY - wRig.currentScaleY) * Math.min(1, dt * 12);
        wRig.group.scale.y = wRig.currentScaleY;
        wRig.group.visible = raw > 0.001;

        if (wRig.capMat) {
          const glowBoost = raw > 0 && raw < 1 ? Math.sin(raw * Math.PI) * 0.55 : 0;
          wRig.capMat.emissiveIntensity = glowBoost;
        }
      }

      // Hinged cutaway doors (match cutaway or full wall scale)
      const doorReveal = easeOutCubic(clamp((revealElapsed - 680) / 300, 0, 1));
      for (const rig of doorRigsRef.current.values()) {
        let doorHeightFactor = isCutaway ? 1.0 : fullRatio;
        if (isCutaway && rig.isExterior) {
          const vx = camera.position.x - rig.wx;
          const vz = camera.position.z - rig.wz;
          const vLen = Math.hypot(vx, vz) || 1;
          const facing = (vx / vLen) * rig.outNx + (vz / vLen) * rig.outNz;
          if (facing > 0.15) {
            doorHeightFactor = lerp(1.0, 0.36, clamp((facing - 0.15) / 0.45, 0, 1));
          }
        }
        rig.pivot.scale.y = Math.max(0.001, doorReveal * doorHeightFactor);
        rig.pivot.visible = doorReveal > 0.001;
        const diff = rig.targetAngle - rig.currentAngle;
        if (Math.abs(diff) > 0.001) {
          rig.currentAngle += diff * Math.min(1, dt * 11);
          rig.pivot.rotation.y = rig.currentAngle;
        }
      }

      // Stage 3: Router pucks + dual concentric RF shockwave rings
      const markerScale = Math.max(0.001, stage3);
      for (const nRig of nodeRigsRef.current) {
        nRig.group.scale.setScalar(markerScale);
        nRig.group.visible = stage3 > 0.01;

        const p1 = ((nowMs * 0.00095) + (nRig.isPrimary ? 0 : 0.5)) % 1;
        nRig.pulseRing.scale.setScalar(1 + p1 * 2.6);
        nRig.pulseMat.opacity = (1 - p1) * 0.46 * stage3;

        const p2 = (p1 + 0.5) % 1;
        nRig.pulseRing2.scale.setScalar(1 + p2 * 2.6);
        nRig.pulseMat2.opacity = (1 - p2) * 0.34 * stage3;
      }

      // Animated backhaul data pulses along 3D arcs
      for (const bRig of backhaulRigsRef.current) {
        bRig.tubeMat.opacity = 0.9 * stage3;
        bRig.pulseDot.visible = stage3 > 0.25;
        const t = ((nowMs * 0.00055 * bRig.speed) + bRig.phase) % 1;
        bRig.curve.getPoint(t, bRig.pulseDot.position);
      }

      // Animated 3D Penetration Rays (Router -> Priority Targets with wall-loss impacts)
      if (rayGroupRef.current) {
        rayGroupRef.current.visible = areRaysVisible && stage3 > 0.05;
        if (areRaysVisible) {
          for (const rRig of rayRigsRef.current) {
            const t = ((nowMs * 0.00062 * rRig.speed) + rRig.phase) % 1;
            rRig.pulseDot.position.lerpVectors(rRig.start, rRig.end, t);
            rRig.dotMat.opacity = Math.sin(t * Math.PI) * 0.95 * stage3;
            const ringPulse = 1 + Math.sin(nowMs * 0.005 + rRig.phase * 6) * 0.14;
            for (const ring of rRig.impactRings) {
              ring.scale.setScalar(ringPulse);
            }
          }
        }
      }

      // Heatmap / contour floor overlay opacity
      const heatMesh = heatmapMeshRef.current;
      if (heatMesh) {
        const hMat = heatMesh.material as THREE.MeshBasicMaterial;
        if (hMat.map) {
          const targetOp =
            hasBlueprint && activeMode !== "waves"
              ? 0.78
              : heatmapTargetOpacityRef.current;
          hMat.opacity = targetOp * stage3;
        }
      }

      // Live high-contrast floor FDTD electromagnetic waves (clipped to apartment footprint!)
      const waveMesh = waveMeshRef.current;
      if (waveMesh) {
        const showWaves = activeMode === "waves" && stage3 > 0.01;
        waveMesh.visible = showWaves;
        if (
          showWaves &&
          fdtdRef.current &&
          waveCanvasRef.current &&
          waveImgDataRef.current &&
          waveTextureRef.current &&
          waveFootprintMaskRef.current
        ) {
          const sim = fdtdRef.current;
          sim.step(2);

          const { ez, envelope } = sim.getFields();
          const inner = sim.getInnerBounds();
          const simW = sim.width;

          const wCanvas = waveCanvasRef.current;
          const imgData = waveImgDataRef.current;
          const mask = waveFootprintMaskRef.current;
          const out = imgData.data;
          const cw = wCanvas.width;
          const ch = wCanvas.height;

          for (let y = 0; y < ch; y++) {
            const gy = clamp(
              inner.y + (y / Math.max(1, ch - 1)) * (inner.h - 1),
              inner.y,
              inner.y + inner.h - 1.001
            );
            const y0 = Math.floor(gy);
            const ty = gy - y0;
            const row0 = y0 * simW;
            const row1 = (y0 + 1) * simW;

            for (let x = 0; x < cw; x++) {
              const idx = y * cw + x;
              const p = idx << 2;
              const mAlpha = mask[idx];
              if (mAlpha === 0) {
                out[p + 3] = 0;
                continue;
              }

              const gx = clamp(
                inner.x + (x / Math.max(1, cw - 1)) * (inner.w - 1),
                inner.x,
                inner.x + inner.w - 1.001
              );
              const x0 = Math.floor(gx);
              const tx = gx - x0;

              // Bilinear sample Ez & envelope for silky-smooth wavefront rings
              const v00 = ez[row0 + x0];
              const v10 = ez[row0 + x0 + 1];
              const v01 = ez[row1 + x0];
              const v11 = ez[row1 + x0 + 1];
              const v = lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);

              const e00 = envelope[row0 + x0];
              const e10 = envelope[row0 + x0 + 1];
              const e01 = envelope[row1 + x0];
              const e11 = envelope[row1 + x0 + 1];
              const env = lerp(lerp(e00, e10, tx), lerp(e01, e11, tx), ty);

              const absV = Math.abs(v);
              const waveGlow = absV / (absV + 0.19);
              const envGlow = env / (env + 0.28);

              if (waveGlow < 0.035 && envGlow < 0.04) {
                out[p + 3] = 0;
                continue;
              }

              if (v >= 0) {
                // Crisp electric cyan-teal crest (#0891B2 -> #06B6D4)
                out[p] = Math.round(lerp(14, 6, waveGlow));
                out[p + 1] = Math.round(lerp(165, 182, waveGlow));
                out[p + 2] = Math.round(lerp(233, 212, waveGlow));
                const alpha = clamp(waveGlow * 0.85 + envGlow * 0.18, 0, 0.88);
                out[p + 3] = Math.round(alpha * mAlpha);
              } else {
                // Deep sky-blue trough (#0284C7 -> #38BDF8)
                out[p] = Math.round(lerp(56, 2, waveGlow));
                out[p + 1] = Math.round(lerp(189, 132, waveGlow));
                out[p + 2] = Math.round(lerp(248, 199, waveGlow));
                const alpha = clamp(waveGlow * 0.65 + envGlow * 0.14, 0, 0.72);
                out[p + 3] = Math.round(alpha * mAlpha);
              }
            }
          }

          const wCtx = wCanvas.getContext("2d");
          if (wCtx) {
            wCtx.putImageData(imgData, 0, 0);
            waveTextureRef.current.needsUpdate = true;
          }
          const wMat = waveMesh.material as THREE.MeshBasicMaterial;
          wMat.opacity = (hasBlueprint ? 0.86 : 0.94) * stage3;
        }
      }

      renderer.render(scene, camera);

      // Project crisp floating callouts ONLY for Routers & Backhaul (with collision repulsion)
      const w = renderer.domElement.clientWidth;
      const h = renderer.domElement.clientHeight;
      const badges: ProjectedBadge[] = [];

      for (const node of activeNodes) {
        if (activeMode === "split" && latestRef.current.splitDisplay === "before" && !node.is_primary) {
          continue;
        }
        const [wx, wz] = toWorld(fp, node.x, node.y);
        computeProjection(
          nodeLabelRefs.current.get(node.id),
          wx,
          0.92,
          wz,
          w,
          h,
          stage3,
          2,
          badges
        );
      }

      const cSim = latestRef.current.currentSim;
      if (cSim?.backhaul_links && !(activeMode === "split" && latestRef.current.splitDisplay === "before")) {
        const nodeMap = new Map(activeNodes.map((n) => [n.id, n]));
        for (const link of cSim.backhaul_links) {
          const from = nodeMap.get(link.from_id);
          const to = nodeMap.get(link.to_id);
          if (!from || !to) continue;
          const [x1, z1] = toWorld(fp, from.x, from.y);
          const [x2, z2] = toWorld(fp, to.x, to.y);
          const dist = Math.hypot(x2 - x1, z2 - z1);
          const arcY = Math.max(1.35, Math.min(2.45, 1.05 + dist * 0.16));
          const key = `${link.from_id}->${link.to_id}`;
          computeProjection(
            backhaulLabelRefs.current.get(key),
            (x1 + x2) * 0.5,
            arcY * 0.56 + 0.22,
            (z1 + z2) * 0.5,
            w,
            h,
            stage3,
            1,
            badges
          );
        }
      }

      // Gentle 2-pass screen-space repulsion so callout cards never stack on top of each other
      badges.sort((a, b) => b.priority - a.priority);
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < badges.length; i++) {
          for (let j = i + 1; j < badges.length; j++) {
            const a = badges[i];
            const b = badges[j];
            const dx = b.sx - a.sx;
            const dy = b.sy - a.sy;
            const minX = 112;
            const minY = 38;
            if (Math.abs(dx) < minX && Math.abs(dy) < minY) {
              const pushY = (minY - Math.abs(dy)) * 0.6;
              if (b.sy >= a.sy) {
                b.sy += pushY;
                a.sy -= pushY * 0.35;
              } else {
                b.sy -= pushY;
                a.sy += pushY * 0.35;
              }
            }
          }
        }
      }

      for (const b of badges) {
        b.el.style.opacity = b.alpha.toFixed(2);
        b.el.style.transform = `translate3d(${b.sx.toFixed(1)}px, ${b.sy.toFixed(1)}px, 0) translate(-50%, -50%)`;
      }
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(rafId);
      controls.removeEventListener("start", cancelCamAnim);
      controls.dispose();
      disposeObjectTree(scene);
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
      cameraRef.current = null;
      rendererRef.current = null;
      controlsRef.current = null;
    };
  }, []);

  // Resize WebGL renderer & camera aspect when container resizes
  useEffect(() => {
    const renderer = rendererRef.current;
    const camera = cameraRef.current;
    if (!renderer || !camera) return;
    camera.aspect = size.width / Math.max(1, size.height);
    camera.updateProjectionMatrix();
    renderer.setSize(size.width, size.height);
  }, [size.width, size.height]);

  // Initialize & sync FDTD simulator geometry
  useEffect(() => {
    if (!fdtdRef.current) {
      fdtdRef.current = new FDTDSimulator(160, 120);
    }
    const sim = fdtdRef.current;
    sim.updateGeometry(floorplan, bandGHz);
    sim.setSources(nodes);
  }, [floorplan, bandGHz]);

  useEffect(() => {
    if (fdtdRef.current) {
      fdtdRef.current.setSources(nodes);
    }
  }, [nodes]);

  useEffect(() => {
    if (pulseTrigger > 0 && fdtdRef.current) {
      fdtdRef.current.pulse();
    }
  }, [pulseTrigger]);

  // Rebuild sculpted architectural floor slab, flat room decals, cutaway walls, heatmap & floor wave surfaces
  useEffect(() => {
    const staticGroup = staticGroupRef.current;
    const decalGroup = roomDecalGroupRef.current;
    if (!staticGroup || !decalGroup) return;

    disposeObjectTree(staticGroup);
    staticGroup.clear();
    disposeObjectTree(decalGroup);
    decalGroup.clear();

    const w = floorplan.width_m;
    const h = floorplan.height_m;

    const forbiddenSet = new Set(
      floorplan.constraints.forbidden_zones.map((z) => z.toLowerCase())
    );
    const hazardTex = createHazardTexture();
    let usedHazardTex = false;

    // 1. Sculpted room-by-room floor slab (eliminates white bounding-box overhang on notched layouts!)
    if (floorplan.rooms && floorplan.rooms.length > 0) {
      for (const room of floorplan.rooms) {
        if (room.polygon.length < 3) continue;
        const isLedge = isExteriorLedgeRoom(room);
        const isShelter = room.name.toLowerCase().includes("shelter");
        const isForbidden =
          room.is_forbidden_default || forbiddenSet.has(room.name.toLowerCase());

        const shape = new THREE.Shape();
        room.polygon.forEach(([px, py], idx) => {
          const [wx, wz] = toWorld(floorplan, px, py);
          if (idx === 0) shape.moveTo(wx, -wz);
          else shape.lineTo(wx, -wz);
        });
        shape.closePath();

        const slabDepth = isLedge ? 0.09 : 0.14;
        const slabGeo = new THREE.ExtrudeGeometry(shape, {
          depth: slabDepth,
          bevelEnabled: false,
        });
        slabGeo.rotateX(-Math.PI / 2);

        const slabMat = new THREE.MeshStandardMaterial({
          color: isLedge ? "#E2E8F0" : "#FFFFFF",
          roughness: 0.92,
          metalness: 0.01,
        });
        const slabMesh = new THREE.Mesh(slabGeo, slabMat);
        slabMesh.position.y = isLedge ? -0.115 : -0.14;
        slabMesh.receiveShadow = true;
        slabMesh.castShadow = true;
        staticGroup.add(slabMesh);

        // Subtle room outline border on floor
        const pts: THREE.Vector3[] = [];
        room.polygon.forEach(([px, py]) => {
          const [wx, wz] = toWorld(floorplan, px, py);
          pts.push(new THREE.Vector3(wx, isLedge ? -0.022 : 0.003, wz));
        });
        pts.push(pts[0].clone());
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const lineMat = new THREE.LineBasicMaterial({
          color: "#CBD5E1",
          transparent: true,
          opacity: 0.65,
        });
        staticGroup.add(new THREE.Line(lineGeo, lineMat));

        // Subtle architectural diagonal hatching on forbidden interior zones (baths / shelter)
        if (isForbidden && !isLedge) {
          const polyGeo = new THREE.ShapeGeometry(shape);
          polyGeo.rotateX(-Math.PI / 2);
          const polyMat = new THREE.MeshStandardMaterial({
            map: hazardTex,
            roughness: 0.92,
            transparent: true,
            opacity: 0.72,
          });
          const polyMesh = new THREE.Mesh(polyGeo, polyMat);
          polyMesh.position.y = 0.006;
          polyMesh.receiveShadow = true;
          staticGroup.add(polyMesh);
          usedHazardTex = true;
        }

        // Flat floor-baked room typography decal (sized to room width & nudged away from beacons)
        let minRx = Infinity;
        let maxRx = -Infinity;
        for (const [px] of room.polygon) {
          if (px < minRx) minRx = px;
          if (px > maxRx) maxRx = px;
        }
        const roomSpanX = Number.isFinite(maxRx - minRx) ? maxRx - minRx : 2.2;

        let [lx, lz] = toWorld(floorplan, room.center[0], room.center[1]);
        for (const t of floorplan.constraints.priority_targets) {
          const [tx, tz] = toWorld(floorplan, t.x, t.y);
          if (Math.hypot(tx - lx, tz - lz) < 0.75) {
            lz += 0.62;
            break;
          }
        }
        const { mesh: decalMesh } = createFloorRoomDecal(
          room.name,
          isShelter,
          isForbidden && !isLedge,
          roomSpanX
        );
        decalMesh.position.set(lx, isLedge ? -0.018 : 0.026, lz);
        decalGroup.add(decalMesh);
      }
    } else {
      // Fallback rectangular slab for custom uploads with 0 parsed room polygons
      const slabGeo = new THREE.BoxGeometry(w, 0.14, h);
      const slabMat = new THREE.MeshStandardMaterial({
        color: "#FFFFFF",
        roughness: 0.92,
      });
      const slabMesh = new THREE.Mesh(slabGeo, slabMat);
      slabMesh.position.set(0, -0.07, 0);
      slabMesh.receiveShadow = true;
      staticGroup.add(slabMesh);
    }

    if (!usedHazardTex) {
      hazardTex.dispose();
    }

    // 2. Clipped Heatmap & Iso-Contour floor plane (y = 0.015)
    const heatGeo = new THREE.PlaneGeometry(w, h);
    heatGeo.rotateX(-Math.PI / 2);
    const heatMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      visible: false,
    });
    const heatMesh = new THREE.Mesh(heatGeo, heatMat);
    heatMesh.position.y = 0.015;
    heatMesh.renderOrder = 2;
    staticGroup.add(heatMesh);
    heatmapMeshRef.current = heatMesh;

    // Split mode center divider bar clipped to exact interior span along x = width_m * 0.5
    let splitMinY = 0;
    let splitMaxY = h;
    if (floorplan.rooms && floorplan.rooms.length > 0) {
      let lo = Infinity;
      let hi = -Infinity;
      const midX = w * 0.5;
      for (let sy = 0; sy <= h; sy += 0.05) {
        if (
          floorplan.rooms.some(
            (r) => !isExteriorLedgeRoom(r) && pointInPolygon(midX, sy, r.polygon)
          )
        ) {
          if (sy < lo) lo = sy;
          if (sy > hi) hi = sy;
        }
      }
      if (lo < hi) {
        splitMinY = lo;
        splitMaxY = hi;
      }
    }
    const splitSpan = Math.max(0.5, splitMaxY - splitMinY);
    const splitCenterZ = (splitMinY + splitMaxY) * 0.5 - h * 0.5;
    const divGeo = new THREE.BoxGeometry(0.045, 0.04, splitSpan);
    const divMat = new THREE.MeshStandardMaterial({
      color: "#18181B",
      roughness: 0.4,
    });
    const divMesh = new THREE.Mesh(divGeo, divMat);
    divMesh.position.set(0, 0.028, splitCenterZ);
    divMesh.visible = false;
    staticGroup.add(divMesh);
    splitDividerRef.current = divMesh;

    // 3. Crisp Floor FDTD Wave Overlay Plane (y = 0.021 — zero milky floating fog!)
    const waveTexW = 288;
    const waveTexH = Math.max(144, Math.round(waveTexW * (h / Math.max(1, w))));
    const wCanvas = document.createElement("canvas");
    wCanvas.width = waveTexW;
    wCanvas.height = waveTexH;
    const wCtx = wCanvas.getContext("2d");
    const wImg = wCtx ? wCtx.createImageData(waveTexW, waveTexH) : null;
    const wTex = new THREE.CanvasTexture(wCanvas);
    wTex.colorSpace = THREE.SRGBColorSpace;
    wTex.minFilter = THREE.LinearFilter;
    wTex.magFilter = THREE.LinearFilter;
    wTex.wrapS = THREE.ClampToEdgeWrapping;
    wTex.wrapT = THREE.ClampToEdgeWrapping;

    waveCanvasRef.current = wCanvas;
    waveImgDataRef.current = wImg;
    waveTextureRef.current = wTex;
    waveFootprintMaskRef.current = buildFootprintAlphaMask(
      floorplan,
      waveTexW,
      waveTexH,
      false,
      2
    );

    const waveGeo = new THREE.PlaneGeometry(w, h);
    waveGeo.rotateX(-Math.PI / 2);
    const waveMat = new THREE.MeshBasicMaterial({
      map: wTex,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
    });
    const waveMesh = new THREE.Mesh(waveGeo, waveMat);
    waveMesh.position.y = 0.021;
    waveMesh.renderOrder = 3;
    waveMesh.visible = latestRef.current.viewMode === "waves";
    staticGroup.add(waveMesh);
    waveMeshRef.current = waveMesh;

    // 4. Clean Architectural Maquette Walls (light matte bodies + material-colored top section caps!)
    const nextWallRigs: WallRevealRig[] = [];
    for (const wall of floorplan.walls) {
      const style = WALL_STYLES[wall.material] ?? WALL_STYLES.drywall;
      const thickness = Math.max(wall.thickness_m, style.minThickness);
      const subSegments = subtractDoorsFromWall(wall, floorplan.doors);

      let startMs = 460;
      let endMs = 820;
      if (wall.material === "structural_concrete") {
        startMs = 180;
        endMs = 540;
      } else if (wall.material === "reinforced_concrete_shelter") {
        startMs = 320;
        endMs = 680;
      }

      for (const seg of subSegments) {
        const [x1, z1] = toWorld(floorplan, seg.x1, seg.y1);
        const [x2, z2] = toWorld(floorplan, seg.x2, seg.y2);
        const dx = x2 - x1;
        const dz = z2 - z1;
        const len = Math.hypot(dx, dz);
        if (len < 0.03) continue;

        const angle = Math.atan2(dz, dx);
        const cx = (x1 + x2) * 0.5;
        const cz = (z1 + z2) * 0.5;

        const extInfo = computeWallExteriorNormal(
          floorplan,
          seg.x1,
          seg.y1,
          seg.x2,
          seg.y2
        );

        const wallPivot = new THREE.Group();
        wallPivot.position.set(cx, 0, cz);
        wallPivot.rotation.y = -angle;

        const isGlass = wall.material === "glass";
        const bodyH = BASE_WALL_HEIGHT - CAP_THICKNESS;
        const wallGeo = new THREE.BoxGeometry(len, bodyH, thickness);
        const wallMat = new THREE.MeshStandardMaterial({
          color: style.bodyColor,
          roughness: style.roughness,
          metalness: style.metalness,
          transparent: isGlass,
          opacity: style.opacity ?? 1,
        });

        const wallMesh = new THREE.Mesh(wallGeo, wallMat);
        wallMesh.position.set(0, bodyH * 0.5, 0);
        wallMesh.castShadow = !isGlass;
        wallMesh.receiveShadow = true;
        wallMesh.userData = { kind: "wall", wallId: wall.id };
        wallPivot.add(wallMesh);

        // Crisp colored architectural section top-cap (communicates material without darkening rooms!)
        const capGeo = new THREE.BoxGeometry(
          len + 0.006,
          CAP_THICKNESS,
          thickness + 0.012
        );
        const capMat = new THREE.MeshStandardMaterial({
          color: style.capColor,
          emissive: style.capColor,
          emissiveIntensity: 0,
          roughness: 0.42,
          metalness: 0.08,
        });
        const capMesh = new THREE.Mesh(capGeo, capMat);
        capMesh.position.set(0, bodyH + CAP_THICKNESS * 0.5, 0);
        capMesh.castShadow = !isGlass;
        capMesh.userData = { kind: "wall", wallId: wall.id };
        wallPivot.add(capMesh);

        staticGroup.add(wallPivot);
        nextWallRigs.push({
          group: wallPivot,
          wx: cx,
          wz: cz,
          isExterior: extInfo.isExterior,
          outNx: extInfo.outNx,
          outNz: extInfo.outNz,
          currentScaleY: 1,
          startMs,
          endMs,
          capMat: wall.material === "reinforced_concrete_shelter" ? capMat : undefined,
        });
      }
    }
    wallRevealRigsRef.current = nextWallRigs;
  }, [
    floorplan.id,
    floorplan.width_m,
    floorplan.height_m,
    floorplan.walls,
    floorplan.rooms,
    floorplan.doors.length,
    floorplan.constraints.priority_targets,
    floorplan.constraints.forbidden_zones,
  ]);

  // Load & mask real floorplan blueprint underlay texture onto the sculpted 3D floor
  useEffect(() => {
    const underlayGroup = underlayGroupRef.current;
    if (!underlayGroup) return;

    disposeObjectTree(underlayGroup);
    underlayGroup.clear();
    underlayMeshRef.current = null;
    underlayLoadedRef.current = false;

    const url = floorplan.underlay_image_url;
    if (!url) return;

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !underlayGroupRef.current) return;

      const cw = Math.min(1024, img.naturalWidth || 1024);
      const ch = Math.min(1024, img.naturalHeight || 768);
      const canvas = document.createElement("canvas");
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(img, 0, 0, cw, ch);

      // Clip outer void background using unit footprint (including ledges + generous wall margin)
      if (floorplan.rooms && floorplan.rooms.length > 0) {
        const uMask = buildFootprintAlphaMask(floorplan, cw, ch, true, 14);
        const imgData = ctx.getImageData(0, 0, cw, ch);
        const px = imgData.data;
        for (let i = 0; i < cw * ch; i++) {
          px[(i << 2) + 3] = uMask[i];
        }
        ctx.putImageData(imgData, 0, 0);
      }

      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      const renderer = rendererRef.current;
      if (renderer) {
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      }

      const geo = new THREE.PlaneGeometry(floorplan.width_m, floorplan.height_m);
      geo.rotateX(-Math.PI / 2);
      const mat = new THREE.MeshBasicMaterial({
        map: tex,
        transparent: true,
        opacity: 0.46,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.y = 0.008;
      mesh.visible = latestRef.current.showUnderlay;

      underlayGroup.add(mesh);
      underlayMeshRef.current = mesh;
      underlayLoadedRef.current = true;
    };
    img.src = url;

    return () => {
      cancelled = true;
      disposeObjectTree(underlayGroup);
      underlayGroup.clear();
      underlayMeshRef.current = null;
      underlayLoadedRef.current = false;
    };
  }, [floorplan.id, floorplan.width_m, floorplan.height_m, floorplan.underlay_image_url, floorplan.rooms]);

  // Update clipped iso-contour heatmap texture when simulation or viewMode/splitDisplay changes
  useEffect(() => {
    const heatMesh = heatmapMeshRef.current;
    const divMesh = splitDividerRef.current;
    if (!heatMesh) return;

    const mat = heatMesh.material as THREE.MeshBasicMaterial;
    if (mat.map) {
      mat.map.dispose();
      mat.map = null;
    }

    let nextTex: THREE.CanvasTexture | null = null;
    let showDivider = false;

    if (viewMode === "waves") {
      nextTex = createHeatmapTexture(floorplan, currentSim, "deadzone_tint");
      heatmapTargetOpacityRef.current = 0.85;
      mat.opacity = 0.85;
    } else if (viewMode === "heatmap") {
      nextTex = createHeatmapTexture(floorplan, currentSim, "full");
      heatmapTargetOpacityRef.current = 0.92;
      mat.opacity = 0.92;
    } else if (viewMode === "split") {
      if (splitDisplay === "before") {
        nextTex = createHeatmapTexture(floorplan, baselineSim ?? currentSim, "full");
      } else if (splitDisplay === "after") {
        nextTex = createHeatmapTexture(floorplan, currentSim ?? baselineSim, "full");
      } else {
        nextTex = createHeatmapTexture(
          floorplan,
          baselineSim ?? currentSim,
          "split",
          currentSim ?? baselineSim
        );
        showDivider = true;
      }
      heatmapTargetOpacityRef.current = 0.92;
      mat.opacity = 0.92;
    }

    if (nextTex) {
      mat.map = nextTex;
      mat.visible = true;
    } else {
      mat.visible = false;
    }
    mat.needsUpdate = true;

    if (divMesh) {
      divMesh.visible = showDivider;
    }
  }, [
    currentSim,
    baselineSim,
    viewMode,
    splitDisplay,
    floorplan,
  ]);

  // Reframe camera & trigger extrude-up reveal on floorplan change
  useEffect(() => {
    revealStartMsRef.current = performance.now();
    if (prevFloorplanIdRef.current !== floorplan.id) {
      prevFloorplanIdRef.current = floorplan.id;
      animateCameraTo("iso");
    }
  }, [floorplan.id, floorplan.underlay_image_url]);

  // Build / update animated 3D architectural cutaway doors
  useEffect(() => {
    const doorGroup = doorGroupRef.current;
    if (!doorGroup) return;

    const existingIds = new Set(doorRigsRef.current.keys());
    const nextIds = new Set(floorplan.doors.map((d) => d.id));

    const needsRebuild =
      existingIds.size !== nextIds.size ||
      floorplan.doors.some((d) => !existingIds.has(d.id));

    if (needsRebuild) {
      disposeObjectTree(doorGroup);
      doorGroup.clear();
      doorRigsRef.current.clear();

      for (const door of floorplan.doors) {
        const [x1, z1] = toWorld(floorplan, door.x1, door.y1);
        const [x2, z2] = toWorld(floorplan, door.x2, door.y2);
        const dx = x2 - x1;
        const dz = z2 - z1;
        const len = Math.max(0.4, Math.hypot(dx, dz));
        const baseAngle = Math.atan2(dz, dx);

        const extInfo = computeWallExteriorNormal(
          floorplan,
          door.x1,
          door.y1,
          door.x2,
          door.y2
        );

        const holder = new THREE.Group();
        holder.position.set(x1, 0, z1);
        holder.rotation.y = -baseAngle;

        // Subtle floor swing arc guide
        const arcGeo = new THREE.RingGeometry(
          len - 0.032,
          len,
          24,
          1,
          0,
          (78 * Math.PI) / 180
        );
        arcGeo.rotateX(-Math.PI / 2);
        const arcMat = new THREE.MeshBasicMaterial({
          color: "#10B981",
          transparent: true,
          opacity: 0.3,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const arcMesh = new THREE.Mesh(arcGeo, arcMat);
        arcMesh.position.y = 0.022;
        holder.add(arcMesh);

        const pivot = new THREE.Group();
        const targetAngle = door.is_open ? (78 * Math.PI) / 180 : 0;
        pivot.rotation.y = targetAngle;

        const doorH = BASE_WALL_HEIGHT - 0.06;
        const leafGeo = new THREE.BoxGeometry(len, doorH - 0.035, 0.055);
        const leafMat = new THREE.MeshStandardMaterial({
          color: door.is_open ? "#ECFDF5" : "#FFF7ED",
          roughness: 0.55,
          metalness: 0.04,
        });
        const leafMesh = new THREE.Mesh(leafGeo, leafMat);
        leafMesh.position.set(len * 0.5, (doorH - 0.035) * 0.5, 0);
        leafMesh.castShadow = true;
        leafMesh.receiveShadow = true;
        leafMesh.userData = { kind: "door", doorId: door.id };
        pivot.add(leafMesh);

        // Status top cap on door leaf (emerald when open, warm amber when closed)
        const capGeo = new THREE.BoxGeometry(len + 0.004, 0.035, 0.062);
        const capMat = new THREE.MeshStandardMaterial({
          color: door.is_open ? "#10B981" : "#F59E0B",
          roughness: 0.38,
        });
        const capMesh = new THREE.Mesh(capGeo, capMat);
        capMesh.position.set(len * 0.5, doorH - 0.0175, 0);
        capMesh.userData = { kind: "door", doorId: door.id };
        pivot.add(capMesh);

        holder.add(pivot);
        doorGroup.add(holder);

        doorRigsRef.current.set(door.id, {
          id: door.id,
          holder,
          pivot,
          leafMat,
          capMat,
          wx: (x1 + x2) * 0.5,
          wz: (z1 + z2) * 0.5,
          isExterior: extInfo.isExterior,
          outNx: extInfo.outNx,
          outNz: extInfo.outNz,
          currentAngle: targetAngle,
          targetAngle,
        });
      }
    } else {
      for (const door of floorplan.doors) {
        const rig = doorRigsRef.current.get(door.id);
        if (!rig) continue;
        rig.targetAngle = door.is_open ? (78 * Math.PI) / 180 : 0;
        rig.leafMat.color.set(door.is_open ? "#ECFDF5" : "#FFF7ED");
        rig.capMat.color.set(door.is_open ? "#10B981" : "#F59E0B");
      }
    }
  }, [floorplan.id, floorplan.doors]);

  // Build / sync 3D router nodes with vertical callout leader stems & dual shockwave rings
  useEffect(() => {
    const nodeGroup = nodeGroupRef.current;
    if (!nodeGroup) return;

    disposeObjectTree(nodeGroup);
    nodeGroup.clear();
    nodeRigsRef.current = [];

    for (const node of nodes) {
      if (viewMode === "split" && splitDisplay === "before" && !node.is_primary) {
        continue;
      }
      const [wx, wz] = toWorld(floorplan, node.x, node.y);
      const group = new THREE.Group();
      group.position.set(wx, 0, wz);

      const glow = "#0EA5E9";
      const nodeUserData = { kind: "node", nodeId: node.id };

      // Helper to tag every mesh in the router assembly for drag/hover picking
      const addPart = (mesh: THREE.Mesh, parent: THREE.Object3D = group) => {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.userData = nodeUserData;
        parent.add(mesh);
        return mesh;
      };

      const bodyMat = new THREE.MeshStandardMaterial({
        color: "#27272A",
        roughness: 0.38,
        metalness: 0.25,
      });
      const topDeckMat = new THREE.MeshStandardMaterial({
        color: "#3F3F46",
        roughness: 0.32,
        metalness: 0.3,
      });
      const trimMat = new THREE.MeshStandardMaterial({
        color: "#52525B",
        roughness: 0.28,
        metalness: 0.45,
      });
      const antennaMat = new THREE.MeshStandardMaterial({
        color: "#1F2937",
        roughness: 0.35,
        metalness: 0.3,
      });
      const ledCyanMat = new THREE.MeshStandardMaterial({
        color: "#38BDF8",
        emissive: glow,
        emissiveIntensity: 1.8,
        roughness: 0.15,
      });
      const ledGreenMat = new THREE.MeshStandardMaterial({
        color: "#34D399",
        emissive: "#10B981",
        emissiveIntensity: 1.6,
        roughness: 0.15,
      });

      // 1. Router sub-assembly (raised slightly on 4 rubber feet for crisp floor shadow)
      const routerRig = new THREE.Group();
      const footGeo = new THREE.CylinderGeometry(0.024, 0.026, 0.022, 12);
      for (const [fx, fz] of [
        [-0.19, -0.11],
        [0.19, -0.11],
        [-0.19, 0.11],
        [0.19, 0.11],
      ]) {
        const foot = new THREE.Mesh(footGeo, antennaMat);
        foot.position.set(fx, 0.011, fz);
        addPart(foot, routerRig);
      }

      // Main chamfered-feel lower chassis
      const baseGeo = new THREE.BoxGeometry(0.48, 0.055, 0.30);
      const baseMesh = new THREE.Mesh(baseGeo, bodyMat);
      baseMesh.position.set(0, 0.049, 0);
      addPart(baseMesh, routerRig);

      // Slightly inset satin upper deck
      const deckGeo = new THREE.BoxGeometry(0.44, 0.032, 0.26);
      const deckMesh = new THREE.Mesh(deckGeo, topDeckMat);
      deckMesh.position.set(0, 0.09, -0.004);
      addPart(deckMesh, routerRig);

      // Subtle cooling vent louvers on top deck
      const ventGeo = new THREE.BoxGeometry(0.28, 0.006, 0.012);
      for (let v = -2; v <= 1; v++) {
        const vent = new THREE.Mesh(ventGeo, trimMat);
        vent.position.set(0, 0.108, -0.03 + v * 0.026);
        addPart(vent, routerRig);
      }

      // Glowing status accent bar along front top edge
      const barGeo = new THREE.BoxGeometry(0.22, 0.008, 0.012);
      const barMesh = new THREE.Mesh(barGeo, ledCyanMat);
      barMesh.position.set(0, 0.107, 0.105);
      addPart(barMesh, routerRig);

      // Front bezel status LED dots (Power, WAN, 2.4G, 5G, Wi-Fi)
      const dotGeo = new THREE.SphereGeometry(0.01, 10, 10);
      const ledOffsets = [-0.11, -0.055, 0, 0.055, 0.11];
      ledOffsets.forEach((lx, i) => {
        const dot = new THREE.Mesh(dotGeo, i < 2 ? ledGreenMat : ledCyanMat);
        dot.position.set(lx, 0.055, 0.152);
        addPart(dot, routerRig);
      });

      // 2. Four articulated external Wi-Fi blade antennas
      const hingeGeo = new THREE.CylinderGeometry(0.014, 0.014, 0.032, 10);
      const bladeGeo = new THREE.BoxGeometry(0.024, 0.31, 0.011);
      const tipGeo = new THREE.BoxGeometry(0.024, 0.024, 0.012);
      const antennaConfigs: Array<{ x: number; z: number; rotX: number; rotZ: number; rotY: number }> = [
        { x: -0.15, z: -0.155, rotX: -0.16, rotZ: 0.14, rotY: 0 },
        { x: 0.15, z: -0.155, rotX: -0.16, rotZ: -0.14, rotY: 0 },
        { x: -0.245, z: -0.04, rotX: -0.06, rotZ: 0.24, rotY: Math.PI / 2 },
        { x: 0.245, z: -0.04, rotX: -0.06, rotZ: -0.24, rotY: Math.PI / 2 },
      ];
      for (const cfg of antennaConfigs) {
        const antPivot = new THREE.Group();
        antPivot.position.set(cfg.x, 0.068, cfg.z);
        antPivot.rotation.set(cfg.rotX, cfg.rotY, cfg.rotZ);

        const hinge = new THREE.Mesh(hingeGeo, trimMat);
        hinge.rotation.z = Math.PI / 2;
        addPart(hinge, antPivot);

        const blade = new THREE.Mesh(bladeGeo, antennaMat);
        blade.position.y = 0.165;
        addPart(blade, antPivot);

        const tip = new THREE.Mesh(tipGeo, ledCyanMat);
        tip.position.y = 0.315;
        addPart(tip, antPivot);

        routerRig.add(antPivot);
      }

      group.add(routerRig);

      // Thin vertical leader stem up to elevated floating badge (y = 0.84)
      const stemGeo = new THREE.CylinderGeometry(0.01, 0.01, 0.7, 8);
      const stemMat = new THREE.MeshBasicMaterial({
        color: glow,
        transparent: true,
        opacity: 0.5,
      });
      const stem = new THREE.Mesh(stemGeo, stemMat);
      stem.position.y = 0.48;
      stem.userData = nodeUserData;
      group.add(stem);

      // Dual concentric expanding shockwave rings
      const makePulseRing = () => {
        const rGeo = new THREE.RingGeometry(0.26, 0.32, 40);
        rGeo.rotateX(-Math.PI / 2);
        const rMat = new THREE.MeshBasicMaterial({
          color: glow,
          transparent: true,
          opacity: 0.4,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const rMesh = new THREE.Mesh(rGeo, rMat);
        rMesh.position.y = 0.03;
        group.add(rMesh);
        return { rMesh, rMat };
      };
      const p1 = makePulseRing();
      const p2 = makePulseRing();

      nodeGroup.add(group);
      nodeRigsRef.current.push({
        id: node.id,
        group,
        pulseRing: p1.rMesh,
        pulseMat: p1.rMat,
        pulseRing2: p2.rMesh,
        pulseMat2: p2.rMat,
        isPrimary: node.is_primary,
      });
    }
  }, [floorplan.id, floorplan.width_m, floorplan.height_m, nodes, viewMode, splitDisplay]);

  // Build / sync 3D RF Penetration Rays & Wall-Loss Impact Rings (explains WHY rooms are fast or slow!)
  useEffect(() => {
    const rayGroup = rayGroupRef.current;
    if (!rayGroup) return;

    disposeObjectTree(rayGroup);
    rayGroup.clear();
    rayRigsRef.current = [];

    const activeNodes =
      viewMode === "split" && splitDisplay === "before"
        ? nodes.filter((n) => n.is_primary)
        : nodes;
    if (activeNodes.length === 0) return;

    const forbiddenNames = new Set(
      floorplan.constraints.forbidden_zones.map((z) => z.toLowerCase())
    );
    const rayDestinations: Array<{ x: number; y: number }> =
      floorplan.constraints.priority_targets.map((t) => ({ x: t.x, y: t.y }));

    for (const room of floorplan.rooms) {
      if (
        room.is_forbidden_default ||
        forbiddenNames.has(room.name.toLowerCase()) ||
        isExteriorLedgeRoom(room)
      ) {
        continue;
      }
      const [rx, ry] = room.center;
      const alreadyCovered = rayDestinations.some(
        (d) => Math.hypot(d.x - rx, d.y - ry) < 1.2
      );
      if (!alreadyCovered) {
        rayDestinations.push({ x: rx, y: ry });
      }
    }

    rayDestinations.forEach((target, tIdx) => {
      // Trace obstacle hits from any candidate node -> target to pick the strongest serving node
      const traceFromNode = (node: RouterNode) => {
        const hits: Array<{
          t: number;
          x: number;
          y: number;
          lossDb: number;
          angle: number;
          capColor: string;
        }> = [];

        for (const wall of floorplan.walls) {
          const subSegs = subtractDoorsFromWall(wall, floorplan.doors);
          const style = WALL_STYLES[wall.material] ?? WALL_STYLES.drywall;
          for (const seg of subSegs) {
            const hit = intersectRaySegment(
              node.x,
              node.y,
              target.x,
              target.y,
              seg.x1,
              seg.y1,
              seg.x2,
              seg.y2
            );
            if (hit) {
              hits.push({
                t: hit.t,
                x: hit.x,
                y: hit.y,
                lossDb: style.lossDb,
                angle: Math.atan2(seg.y2 - seg.y1, seg.x2 - seg.x1),
                capColor: style.capColor,
              });
            }
          }
        }

        for (const door of floorplan.doors) {
          if (door.is_open) continue;
          const hit = intersectRaySegment(
            node.x,
            node.y,
            target.x,
            target.y,
            door.x1,
            door.y1,
            door.x2,
            door.y2
          );
          if (hit) {
            hits.push({
              t: hit.t,
              x: hit.x,
              y: hit.y,
              lossDb: 4.5,
              angle: Math.atan2(door.y2 - door.y1, door.x2 - door.x1),
              capColor: "#F59E0B",
            });
          }
        }

        hits.sort((a, b) => a.t - b.t);
        // Deduplicate grazing corner double-hits within 12cm
        const deduped: typeof hits = [];
        for (const h of hits) {
          const prev = deduped[deduped.length - 1];
          if (prev && Math.hypot(h.x - prev.x, h.y - prev.y) < 0.14) {
            if (h.lossDb > prev.lossDb) deduped[deduped.length - 1] = h;
          } else {
            deduped.push(h);
          }
        }

        const distM = Math.max(0.5, Math.hypot(target.x - node.x, target.y - node.y));
        const wallLoss = deduped.reduce((acc, h) => acc + h.lossDb, 0);
        const estRssi = node.tx_power_dbm - 42 - 22 * Math.log10(distM) - wallLoss;
        return { node, hits: deduped, wallLoss, estRssi };
      };

      let best = traceFromNode(activeNodes[0]);
      for (let i = 1; i < activeNodes.length; i++) {
        const cand = traceFromNode(activeNodes[i]);
        if (cand.estRssi > best.estRssi) best = cand;
      }

      const [sx, sz] = toWorld(floorplan, best.node.x, best.node.y);
      const [ex, ez] = toWorld(floorplan, target.x, target.y);

      const waypoints: Array<{ wx: number; wz: number; addLoss: number }> = [
        { wx: sx, wz: sz, addLoss: 0 },
      ];
      const impactRings: THREE.Mesh[] = [];

      for (const hit of best.hits) {
        const [hx, hz] = toWorld(floorplan, hit.x, hit.y);
        waypoints.push({ wx: hx, wz: hz, addLoss: hit.lossDb });

        // Glowing 3D impact ring oriented flush with the penetrated wall face!
        const impactGroup = new THREE.Group();
        impactGroup.position.set(hx, RAY_HEIGHT_Y, hz);
        impactGroup.rotation.y = -hit.angle;

        const ringColor =
          hit.lossDb >= 20 ? "#D97706" : hit.lossDb >= 10 ? "#F43F5E" : "#38BDF8";
        const rGeo = new THREE.RingGeometry(0.065, 0.115, 24);
        const rMat = new THREE.MeshBasicMaterial({
          color: ringColor,
          transparent: true,
          opacity: 0.9,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const rMesh = new THREE.Mesh(rGeo, rMat);
        impactGroup.add(rMesh);

        const coreGeo = new THREE.CircleGeometry(0.045, 18);
        const coreMat = new THREE.MeshBasicMaterial({
          color: "#FFFFFF",
          transparent: true,
          opacity: 0.85,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        impactGroup.add(new THREE.Mesh(coreGeo, coreMat));

        rayGroup.add(impactGroup);
        impactRings.push(rMesh);
      }

      waypoints.push({ wx: ex, wz: ez, addLoss: 0 });

      // Build stepped beam segments (thick emerald -> medium amber -> thin crimson after walls)
      let cumLoss = 0;
      for (let i = 0; i < waypoints.length - 1; i++) {
        cumLoss += waypoints[i].addLoss;
        const a = waypoints[i];
        const b = waypoints[i + 1];
        const segDx = b.wx - a.wx;
        const segDz = b.wz - a.wz;
        const segLen = Math.hypot(segDx, segDz);
        if (segLen < 0.04) continue;

        const segColor = lossBudgetToColor(cumLoss);
        const radius = cumLoss <= 7.5 ? 0.024 : cumLoss <= 19 ? 0.019 : 0.014;
        const opacity = cumLoss <= 7.5 ? 0.78 : cumLoss <= 19 ? 0.72 : 0.65;

        const cylGeo = new THREE.CylinderGeometry(radius, radius, segLen, 10, 1, false);
        cylGeo.rotateZ(-Math.PI / 2);
        const cylMat = new THREE.MeshStandardMaterial({
          color: segColor,
          emissive: segColor,
          emissiveIntensity: 0.8,
          transparent: true,
          opacity,
          roughness: 0.25,
          depthWrite: false,
        });
        const cylMesh = new THREE.Mesh(cylGeo, cylMat);
        cylMesh.position.set(
          (a.wx + b.wx) * 0.5,
          RAY_HEIGHT_Y,
          (a.wz + b.wz) * 0.5
        );
        cylMesh.rotation.y = -Math.atan2(segDz, segDx);
        rayGroup.add(cylMesh);
      }

      // Subtle endpoint receiver ring + diamond beacon at ray destination
      const finalColor = lossBudgetToColor(cumLoss);
      const endRingGeo = new THREE.RingGeometry(0.14, 0.2, 28);
      endRingGeo.rotateX(-Math.PI / 2);
      const endRingMat = new THREE.MeshBasicMaterial({
        color: finalColor,
        transparent: true,
        opacity: 0.65,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const endRing = new THREE.Mesh(endRingGeo, endRingMat);
      endRing.position.set(ex, 0.028, ez);
      rayGroup.add(endRing);

      const endBeaconGeo = new THREE.OctahedronGeometry(0.085, 0);
      const endBeaconMat = new THREE.MeshStandardMaterial({
        color: finalColor,
        emissive: finalColor,
        emissiveIntensity: 0.6,
        roughness: 0.25,
      });
      const endBeacon = new THREE.Mesh(endBeaconGeo, endBeaconMat);
      endBeacon.position.set(ex, RAY_HEIGHT_Y, ez);
      rayGroup.add(endBeacon);

      // Traveling photon sphere along the ray
      const dotGeo = new THREE.SphereGeometry(0.052, 12, 12);
      const dotMat = new THREE.MeshBasicMaterial({
        color: finalColor,
        transparent: true,
        opacity: 0.9,
      });
      const pulseDot = new THREE.Mesh(dotGeo, dotMat);
      rayGroup.add(pulseDot);

      rayRigsRef.current.push({
        start: new THREE.Vector3(sx, RAY_HEIGHT_Y, sz),
        end: new THREE.Vector3(ex, RAY_HEIGHT_Y, ez),
        pulseDot,
        dotMat,
        impactRings,
        phase: (tIdx * 0.33) % 1,
        speed: cumLoss > 19 ? 0.68 : 1.05,
      });
    });
  }, [
    floorplan,
    nodes,
    viewMode,
    splitDisplay,
  ]);

  // Build / sync curved glowing 3D wireless backhaul arcs
  useEffect(() => {
    const backhaulGroup = backhaulGroupRef.current;
    if (!backhaulGroup) return;

    disposeObjectTree(backhaulGroup);
    backhaulGroup.clear();
    backhaulRigsRef.current = [];

    if (activeBackhaulLinks.length === 0) return;

    const nodeMap = new Map(nodes.map((n) => [n.id, n]));

    activeBackhaulLinks.forEach((link, idx) => {
      const from = nodeMap.get(link.from_id);
      const to = nodeMap.get(link.to_id);
      if (!from || !to) return;

      const [x1, z1] = toWorld(floorplan, from.x, from.y);
      const [x2, z2] = toWorld(floorplan, to.x, to.y);
      const dist = Math.hypot(x2 - x1, z2 - z1);
      const arcHeight = Math.max(1.35, Math.min(2.45, 1.05 + dist * 0.16));

      const p0 = new THREE.Vector3(x1, 0.22, z1);
      const p1 = new THREE.Vector3((x1 + x2) * 0.5, arcHeight, (z1 + z2) * 0.5);
      const p2 = new THREE.Vector3(x2, 0.22, z2);
      const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);

      const color =
        link.status === "FAILED"
          ? "#EF4444"
          : link.status === "WEAK"
          ? "#F59E0B"
          : "#10B981";

      const tubeGeo = new THREE.TubeGeometry(curve, 36, 0.028, 8, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 0.75,
        transparent: true,
        opacity: 0.88,
        roughness: 0.2,
      });
      const tubeMesh = new THREE.Mesh(tubeGeo, tubeMat);
      backhaulGroup.add(tubeMesh);

      const dotGeo = new THREE.SphereGeometry(0.068, 14, 14);
      const dotMat = new THREE.MeshBasicMaterial({ color: "#FFFFFF" });
      const pulseDot = new THREE.Mesh(dotGeo, dotMat);
      backhaulGroup.add(pulseDot);

      backhaulRigsRef.current.push({
        curve,
        pulseDot,
        tubeMat,
        speed: link.status === "FAILED" ? 0.55 : 1.1,
        phase: (idx * 0.37) % 1,
      });
    });
  }, [floorplan.id, floorplan.width_m, floorplan.height_m, nodes, activeBackhaulLinks]);

  // Refresh cached interactive raycast list whenever scene groups change
  useEffect(() => {
    const list: THREE.Object3D[] = [];
    const collect = (group: THREE.Group | null) => {
      if (!group) return;
      group.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh && obj.userData?.kind) {
          list.push(obj);
        }
      });
    };
    collect(nodeGroupRef.current);
    collect(doorGroupRef.current);
    collect(staticGroupRef.current);
    interactiveMeshesRef.current = list;
  }, [
    floorplan.id,
    floorplan.walls,
    floorplan.doors,
    nodes,
  ]);

  // Pointer raycasting for orbit, drag-to-move routers/targets, click doors/walls, and hover tooltip
  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const dom = renderer.domElement;

    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const groundHit = new THREE.Vector3();

    const getNdcAndScreen = (e: PointerEvent) => {
      const rect = dom.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      ndc.x = (sx / rect.width) * 2 - 1;
      ndc.y = -(sy / rect.height) * 2 + 1;
      return { sx, sy };
    };

    const resolveEntity = (hitObj: THREE.Object3D | undefined): HoverEntity => {
      if (!hitObj?.userData?.kind) return null;
      const fp = latestRef.current.floorplan;
      const { kind } = hitObj.userData;
      if (kind === "node") {
        const node = latestRef.current.nodes.find((n) => n.id === hitObj.userData.nodeId);
        return node ? { kind: "node", node } : null;
      }
      if (kind === "door") {
        const door = fp.doors.find((d) => d.id === hitObj.userData.doorId);
        return door ? { kind: "door", door } : null;
      }
      if (kind === "wall") {
        const wall = fp.walls.find((w) => w.id === hitObj.userData.wallId);
        return wall ? { kind: "wall", wall } : null;
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (!camera || !controls) return;

      pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
      getNdcAndScreen(e);
      raycaster.setFromCamera(ndc, camera);

      const hits = raycaster.intersectObjects(interactiveMeshesRef.current, false);
      const entity = resolveEntity(hits[0]?.object);

      if (entity?.kind === "node") {
        controls.enabled = false;
        dragRef.current = {
          kind: "node",
          id: entity.node.id,
          moved: false,
          startClientX: e.clientX,
          startClientY: e.clientY,
        };
        setIsDragging(true);
        dom.setPointerCapture(e.pointerId);
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const camera = cameraRef.current;
      if (!camera) return;

      const { sx, sy } = getNdcAndScreen(e);
      raycaster.setFromCamera(ndc, camera);

      const fp = latestRef.current.floorplan;
      const hasGround = raycaster.ray.intersectPlane(groundPlane, groundHit) !== null;
      const fpX = groundHit.x + fp.width_m * 0.5;
      const fpY = groundHit.z + fp.height_m * 0.5;
      const inBounds = hasGround && isPointInsideUnit(fp, fpX, fpY);

      if (dragRef.current && hasGround) {
        if (
          Math.hypot(
            e.clientX - dragRef.current.startClientX,
            e.clientY - dragRef.current.startClientY
          ) > 3
        ) {
          dragRef.current.moved = true;
        }
        const cx = Number(clamp(fpX, 0.25, fp.width_m - 0.25).toFixed(2));
        const cy = Number(clamp(fpY, 0.25, fp.height_m - 0.25).toFixed(2));
        latestRef.current.onMoveNode(dragRef.current.id, cx, cy);
      }

      const hits = dragRef.current
        ? []
        : raycaster.intersectObjects(interactiveMeshesRef.current, false);
      const entity = resolveEntity(hits[0]?.object);

      const activeSim =
        latestRef.current.viewMode === "split" &&
        (latestRef.current.splitDisplay === "before" ||
          (latestRef.current.splitDisplay === "split" && fpX < fp.width_m * 0.5))
          ? latestRef.current.baselineSim ?? latestRef.current.currentSim
          : latestRef.current.currentSim ?? latestRef.current.baselineSim;

      const rssiDbm = inBounds ? sampleRssi(activeSim, fp, fpX, fpY) : null;
      const mbps =
        rssiDbm !== null ? estimateMbps(rssiDbm, latestRef.current.bandGHz) : null;

      setHover({
        sx,
        sy,
        wx: fpX,
        wy: fpY,
        inBounds,
        rssiDbm,
        mbps,
        entity,
      });
    };

    const onPointerUp = (e: PointerEvent) => {
      const controls = controlsRef.current;
      const camera = cameraRef.current;

      if (dragRef.current) {
        const wasMoved = dragRef.current.moved;
        dragRef.current = null;
        setIsDragging(false);
        if (controls) controls.enabled = true;
        if (dom.hasPointerCapture(e.pointerId)) {
          dom.releasePointerCapture(e.pointerId);
        }
        if (wasMoved) return;
      }

      const down = pointerDownPosRef.current;
      pointerDownPosRef.current = null;
      if (!down || !camera) return;
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;

      getNdcAndScreen(e);
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObjects(interactiveMeshesRef.current, false);
      const entity = resolveEntity(hits[0]?.object);

      if (entity?.kind === "door") {
        latestRef.current.onToggleDoor(entity.door.id);
      } else if (entity?.kind === "wall") {
        latestRef.current.onCycleWallMaterial(entity.wall.id);
      }
    };

    const onPointerLeave = () => {
      if (!dragRef.current) {
        setHover(null);
      }
    };

    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointermove", onPointerMove);
    dom.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("pointerleave", onPointerLeave);

    return () => {
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointermove", onPointerMove);
      dom.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("pointerleave", onPointerLeave);
    };
  }, []);

  const cursorClass = useMemo(() => {
    if (isDragging) return "cursor-grabbing";
    if (hover?.entity?.kind === "node") {
      return "cursor-grab";
    }
    if (hover?.entity?.kind === "door" || hover?.entity?.kind === "wall") {
      return "cursor-pointer";
    }
    return "cursor-grab";
  }, [isDragging, hover]);

  const tooltipLeft = hover
    ? clamp(hover.sx + 16, 12, Math.max(12, size.width - 235))
    : 0;
  const tooltipTop = hover
    ? clamp(hover.sy - 14, 12, Math.max(12, size.height - 98))
    : 0;

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full overflow-hidden select-none bg-[#F4F6F9]"
    >
      {/* WebGL Canvas Mount */}
      <div ref={mountRef} className={`h-full w-full touch-none ${cursorClass}`} />

      {/* Elevated 2D Callouts (Strictly Routers, Priority Targets & Backhaul — zero room pill clutter) */}
      <div className="pointer-events-none absolute inset-0 z-10 overflow-hidden">
        {/* Router Node Callouts */}
        {nodes.map((node) => {
          if (viewMode === "split" && splitDisplay === "before" && !node.is_primary) {
            return null;
          }
          return (
            <div
              key={node.id}
              ref={(el) => {
                if (el) nodeLabelRefs.current.set(node.id, el);
                else nodeLabelRefs.current.delete(node.id);
              }}
              className="absolute left-0 top-0 flex items-center gap-1.5 rounded-full border border-zinc-300/90 bg-zinc-900/95 px-2.5 py-0.5 text-[10px] font-semibold text-white shadow-sm"
              style={{ opacity: 0, willChange: "transform" }}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  node.is_primary ? "bg-sky-400" : "bg-emerald-400"
                }`}
              />
              <span>{node.label || "Wi-Fi Router"}</span>
            </div>
          );
        })}

        {/* Backhaul Link Midpoint Pills */}
        {activeBackhaulLinks.map((link) => {
          const key = `${link.from_id}->${link.to_id}`;
          const isFailed = link.status === "FAILED";
          const isWeak = link.status === "WEAK";
          return (
            <div
              key={key}
              ref={(el) => {
                if (el) backhaulLabelRefs.current.set(key, el);
                else backhaulLabelRefs.current.delete(key);
              }}
              className={`absolute left-0 top-0 rounded-full border bg-white/95 px-2 py-0.5 text-[9.5px] font-bold shadow-xs ${
                isFailed
                  ? "border-rose-400 text-rose-600"
                  : isWeak
                  ? "border-amber-400 text-amber-600"
                  : "border-emerald-400 text-emerald-700"
              }`}
              style={{ opacity: 0, willChange: "transform" }}
            >
              Backhaul · {Math.round(link.rssi_dbm)} dBm
            </div>
          );
        })}
      </div>

      {/* Split / Before-After Pill Controls (shown in split mode) */}
      {viewMode === "split" && baselineSim && (
        <div className="absolute top-3 left-1/2 z-20 flex -translate-x-1/2 items-center gap-1 rounded-lg border bg-background/95 p-1 text-[11px] shadow-sm backdrop-blur-xs">
          <button
            type="button"
            onClick={() => setSplitDisplay("before")}
            className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
              splitDisplay === "before"
                ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                : "text-muted-foreground hover:bg-muted"
            }`}
          >
            Before · {Math.round(baselineSim.scorecard.habitable_coverage_pct)}%
          </button>
          <button
            type="button"
            onClick={() => setSplitDisplay("split")}
            className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
              splitDisplay === "split"
                ? "bg-zinc-900 text-white"
                : "text-muted-foreground hover:bg-muted"
            }`}
          >
            Split
          </button>
          <button
            type="button"
            onClick={() => setSplitDisplay("after")}
            className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
              splitDisplay === "after"
                ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                : "text-muted-foreground hover:bg-muted"
            }`}
          >
            After ·{" "}
            {Math.round(
              (currentSim ?? baselineSim).scorecard.habitable_coverage_pct
            )}
            %
          </button>
        </div>
      )}

      {/* Top-Right 3D Controls: Plan + Cutaway + Signal Rays + Camera Presets */}
      <div className="absolute top-3 right-3 z-20 flex flex-col items-end gap-1.5">
        <div className="flex items-center gap-1 rounded-lg border bg-background/95 p-1 shadow-xs backdrop-blur-xs">
          {Boolean(floorplan.underlay_image_url) && (
            <button
              type="button"
              onClick={() => setPlanVisible((v) => !v)}
              className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                planVisible
                  ? "bg-zinc-900 text-white"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
              title="Overlay architectural furniture floorplan on 3D slab"
            >
              Plan
            </button>
          )}
          <button
            type="button"
            onClick={() => setCutawayWalls((v) => !v)}
            className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              cutawayWalls
                ? "bg-zinc-900 text-white"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            }`}
            title="Auto-lower walls so interior signal is never blocked"
          >
            Cutaway
          </button>
          <button
            type="button"
            onClick={() => setShowRays((v) => !v)}
            className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              showRays
                ? "bg-emerald-600 text-white"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            }`}
            title="Show 3D signal penetration beams & wall-loss impacts"
          >
            Rays
          </button>
          <span className="mx-0.5 h-3.5 w-px bg-border" />
          <button
            type="button"
            onClick={() => animateCameraTo("iso")}
            className="rounded-md px-2 py-1 text-[11px] font-medium text-foreground transition-colors hover:bg-muted cursor-pointer"
          >
            Iso
          </button>
          <button
            type="button"
            onClick={() => animateCameraTo("top")}
            className="rounded-md px-2 py-1 text-[11px] font-medium text-foreground transition-colors hover:bg-muted cursor-pointer"
          >
            Top
          </button>
        </div>
      </div>

      {/* Bottom-Left Material Legend */}
      <div className="pointer-events-none absolute bottom-3 left-3 z-20 flex items-center gap-3 rounded-lg border bg-background/95 px-3 py-1.5 text-[11px] text-muted-foreground shadow-xs backdrop-blur-xs">
        <div className="flex items-center gap-2.5">
          {(
            Object.entries(WALL_STYLES) as Array<
              [WallMaterial, (typeof WALL_STYLES)[WallMaterial]]
            >
          ).map(([key, item]) => (
            <div key={key} className="flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: LEGEND_COLORS[key] }}
              />
              <span>{item.label}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Hover Tooltip (only when hovering interactive entity or actively inspecting floor away from labels) */}
      {hover && (hover.inBounds || hover.entity) && (
        <div
          className="pointer-events-none absolute z-30 min-w-[170px] max-w-[225px] rounded-lg border bg-popover/95 px-2.5 py-1.5 text-xs text-popover-foreground shadow-md backdrop-blur-xs"
          style={{ left: tooltipLeft, top: tooltipTop }}
        >
          {hover.entity?.kind === "wall" && (
            <div className="mb-1 border-b pb-1">
              <div className="font-medium">
                {WALL_STYLES[hover.entity.wall.material].label} (
                {WALL_STYLES[hover.entity.wall.material].lossHint} loss)
              </div>
              <div className="text-[10px] text-muted-foreground">
                Click to cycle wall material
              </div>
            </div>
          )}
          {hover.entity?.kind === "door" && (
            <div className="mb-1 border-b pb-1">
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
            <div className="mb-1 border-b pb-1">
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

export default RFCanvas3D;
