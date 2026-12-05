import type { FloorplanGeometry, RouterNode, WallMaterial } from "../types";

interface SourceCell {
  ix: number;
  iy: number;
  amplitude: number;
  phaseOffset: number;
}

const MATERIAL_BASE_PARAMS: Record<
  WallMaterial,
  { epsR: number; sigma: number; minRadiusCells: number }
> = {
  // Reinforced concrete bomb shelter: strong impedance mismatch (reflection) + heavy absorption
  reinforced_concrete_shelter: { epsR: 9.0, sigma: 0.58, minRadiusCells: 1.5 },
  // Structural concrete / shear wall: medium-high reflection & attenuation
  structural_concrete: { epsR: 5.5, sigma: 0.25, minRadiusCells: 1.1 },
  // Brick masonry: medium reflection & attenuation
  brick: { epsR: 4.2, sigma: 0.16, minRadiusCells: 1.0 },
  // Drywall / gypsum: light attenuation
  drywall: { epsR: 1.8, sigma: 0.035, minRadiusCells: 0.7 },
  // Low-E glass: slight reflection, light attenuation
  glass: { epsR: 2.4, sigma: 0.028, minRadiusCells: 0.7 },
};

const COURANT = 0.48; // Strictly below 1 / sqrt(2) ~= 0.7071 for 2D Yee-grid stability
const SPONGE_CELLS = 11;
const SPONGE_MAX_SIGMA = 0.36;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * High-performance 60fps 2D TMz Yee-grid FDTD electromagnetic wave simulator.
 * Solves coupled Maxwell curl equations (Ez, Hx, Hy) on Float32Arrays with:
 * - Impedance-matched absorbing boundary sponge (no edge echoes)
 * - Material-accurate wall reflection (eps_r / c2) and attenuation (sigma)
 * - Live open/closed door diffraction
 * - Band-dependent wavelength & attenuation (2.4 / 5 / 6 GHz)
 * - Continuous multi-router sinusoidal excitation + interactive burst pulse
 */
export class FDTDSimulator {
  public width: number;
  public height: number;

  // TMz electromagnetic field grids
  private ez: Float32Array;
  private hx: Float32Array;
  private hy: Float32Array;

  // Smoothed wave energy envelope for luminous trail & shadow contrast
  private envelope: Float32Array;

  // Yee-grid update coefficients
  private caE: Float32Array;
  private cbE: Float32Array;
  private daH: Float32Array;
  private dbH: Float32Array;

  // Material properties (stored for inspection / fast rebuild)
  private sigmaGrid: Float32Array;
  private c2Grid: Float32Array;
  private spongeSigma: Float32Array;

  private floorplanWidthM = 12;
  private floorplanHeightM = 9;
  private bandGHz = 5;
  private omega = 0.42;

  private sources: SourceCell[] = [];
  private stepCount = 0;
  private pulseAge = 9999;

  constructor(width = 160, height = 120) {
    this.width = width;
    this.height = height;
    const size = width * height;

    this.ez = new Float32Array(size);
    this.hx = new Float32Array(size);
    this.hy = new Float32Array(size);
    this.envelope = new Float32Array(size);

    this.caE = new Float32Array(size);
    this.cbE = new Float32Array(size);
    this.daH = new Float32Array(size);
    this.dbH = new Float32Array(size);

    this.sigmaGrid = new Float32Array(size);
    this.c2Grid = new Float32Array(size);
    this.spongeSigma = new Float32Array(size);

    this.initSpongeAndFreeSpace();
  }

  private allocate(nx: number, ny: number): void {
    this.width = nx;
    this.height = ny;
    const size = nx * ny;

    this.ez = new Float32Array(size);
    this.hx = new Float32Array(size);
    this.hy = new Float32Array(size);
    this.envelope = new Float32Array(size);

    this.caE = new Float32Array(size);
    this.cbE = new Float32Array(size);
    this.daH = new Float32Array(size);
    this.dbH = new Float32Array(size);

    this.sigmaGrid = new Float32Array(size);
    this.c2Grid = new Float32Array(size);
    this.spongeSigma = new Float32Array(size);
  }

  private initSpongeAndFreeSpace(): void {
    const nx = this.width;
    const ny = this.height;

    for (let y = 0; y < ny; y++) {
      const dy = Math.min(y, ny - 1 - y);
      for (let x = 0; x < nx; x++) {
        const dx = Math.min(x, nx - 1 - x);
        const d = Math.min(dx, dy);
        let s = 0;
        if (d < SPONGE_CELLS) {
          const u = (SPONGE_CELLS - d) / SPONGE_CELLS;
          s = SPONGE_MAX_SIGMA * u * u * u;
        }
        const idx = y * nx + x;
        this.spongeSigma[idx] = s;
        this.sigmaGrid[idx] = 0;
        this.c2Grid[idx] = 1.0;
      }
    }
    this.rebuildUpdateCoeffs();
  }

  private rebuildUpdateCoeffs(): void {
    const size = this.width * this.height;
    for (let i = 0; i < size; i++) {
      const sEdge = this.spongeSigma[i];
      const sMat = this.sigmaGrid[i];
      const c2 = this.c2Grid[i]; // c2 = 1 / eps_r

      const lossE = 0.5 * (sEdge + sMat);
      this.caE[i] = (1 - lossE) / (1 + lossE);
      this.cbE[i] = (COURANT * c2) / (1 + lossE);

      // Matched magnetic loss in boundary sponge minimizes artificial border reflection
      const lossH = 0.5 * sEdge;
      this.daH[i] = (1 - lossH) / (1 + lossH);
      this.dbH[i] = COURANT / (1 + lossH);
    }
  }

  public reset(): void {
    this.ez.fill(0);
    this.hx.fill(0);
    this.hy.fill(0);
    this.envelope.fill(0);
    this.stepCount = 0;
  }

  /**
   * Rasterizes floorplan walls and doors onto the per-cell permittivity (c2)
   * and damping (sigma) grids, and sets visual wavelength for the active band.
   */
  public updateGeometry(floorplan: FloorplanGeometry, bandGHz: number): void {
    this.floorplanWidthM = Math.max(1, floorplan.width_m);
    this.floorplanHeightM = Math.max(1, floorplan.height_m);
    this.bandGHz = bandGHz;

    // Match grid aspect ratio to floorplan so waves remain circular (dx == dy)
    const aspect = this.floorplanWidthM / this.floorplanHeightM;
    let targetW = 160;
    let targetH = 120;
    if (aspect >= 1) {
      targetW = 160;
      targetH = clamp(Math.round(160 / aspect), 84, 160);
    } else {
      targetH = 160;
      targetW = clamp(Math.round(160 * aspect), 84, 160);
    }

    if (targetW !== this.width || targetH !== this.height) {
      this.allocate(targetW, targetH);
    }

    // Visual wavelength & attenuation scale with frequency band
    let bandAttenScale = 1.0;
    if (bandGHz <= 3.0) {
      // 2.4 GHz: longer wavelength, better wall penetration
      this.omega = 0.25;
      bandAttenScale = 0.7;
    } else if (bandGHz <= 5.5) {
      // 5 GHz: balanced medium wavelength
      this.omega = 0.4;
      bandAttenScale = 1.0;
    } else {
      // 6 GHz Wi-Fi 7: tighter wavelength, stronger concrete/door attenuation
      this.omega = 0.54;
      bandAttenScale = 1.3;
    }

    this.initSpongeAndFreeSpace();

    const innerW = this.width - 2 * SPONGE_CELLS;
    const innerH = this.height - 2 * SPONGE_CELLS;
    const cellsPerMeter = innerW / this.floorplanWidthM;

    const toGridX = (mx: number) =>
      SPONGE_CELLS + (mx / this.floorplanWidthM) * innerW;
    const toGridY = (my: number) =>
      SPONGE_CELLS + (my / this.floorplanHeightM) * innerH;

    // 1. Rasterize walls (heavier materials win on overlap)
    for (const wall of floorplan.walls) {
      const base =
        MATERIAL_BASE_PARAMS[wall.material] ?? MATERIAL_BASE_PARAMS.drywall;
      const sigma = base.sigma * bandAttenScale;
      const c2 = 1.0 / base.epsR;
      const halfThickCells = Math.max(
        base.minRadiusCells,
        0.5 * wall.thickness_m * cellsPerMeter
      );

      this.rasterizeSegment(
        toGridX(wall.x1),
        toGridY(wall.y1),
        toGridX(wall.x2),
        toGridY(wall.y2),
        halfThickCells,
        sigma,
        c2,
        false
      );
    }

    // 2. Rasterize doors ON TOP of walls:
    //    - Open door: carve clean free-space aperture so waves diffract into rooms
    //    - Closed door: apply timber/fire-door damping & slight reflection
    for (const door of floorplan.doors) {
      const gx1 = toGridX(door.x1);
      const gy1 = toGridY(door.y1);
      const gx2 = toGridX(door.x2);
      const gy2 = toGridY(door.y2);

      if (door.is_open) {
        this.rasterizeSegment(gx1, gy1, gx2, gy2, 1.85, 0.0, 1.0, true);
      } else {
        const closedSigma = 0.14 * bandAttenScale;
        const closedC2 = 1.0 / 2.6;
        this.rasterizeSegment(
          gx1,
          gy1,
          gx2,
          gy2,
          1.25,
          closedSigma,
          closedC2,
          true
        );
      }
    }

    this.rebuildUpdateCoeffs();
  }

  private rasterizeSegment(
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    radius: number,
    sigma: number,
    c2: number,
    overwrite: boolean
  ): void {
    const nx = this.width;
    const ny = this.height;
    const minX = Math.max(1, Math.floor(Math.min(x1, x2) - radius - 1));
    const maxX = Math.min(nx - 2, Math.ceil(Math.max(x1, x2) + radius + 1));
    const minY = Math.max(1, Math.floor(Math.min(y1, y2) - radius - 1));
    const maxY = Math.min(ny - 2, Math.ceil(Math.max(y1, y2) + radius + 1));

    const dx = x2 - x1;
    const dy = y2 - y1;
    const lenSq = dx * dx + dy * dy;
    const rSq = radius * radius;

    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        let t = 0;
        if (lenSq > 1e-6) {
          t = clamp(((x - x1) * dx + (y - y1) * dy) / lenSq, 0, 1);
        }
        const px = x1 + t * dx;
        const py = y1 + t * dy;
        const dSq = (x - px) * (x - px) + (y - py) * (y - py);

        if (dSq <= rSq) {
          const idx = y * nx + x;
          if (overwrite) {
            this.sigmaGrid[idx] = sigma;
            this.c2Grid[idx] = c2;
          } else {
            if (sigma > this.sigmaGrid[idx]) {
              this.sigmaGrid[idx] = sigma;
            }
            if (c2 < this.c2Grid[idx]) {
              this.c2Grid[idx] = c2;
            }
          }
        }
      }
    }
  }

  /**
   * Updates active router excitation sources from RouterNode coordinates.
   */
  public setSources(nodes: RouterNode[]): void {
    const innerW = this.width - 2 * SPONGE_CELLS;
    const innerH = this.height - 2 * SPONGE_CELLS;

    this.sources = nodes.map((node, i) => {
      const ix = clamp(
        Math.round(SPONGE_CELLS + (node.x / this.floorplanWidthM) * innerW),
        SPONGE_CELLS + 1,
        this.width - SPONGE_CELLS - 2
      );
      const iy = clamp(
        Math.round(SPONGE_CELLS + (node.y / this.floorplanHeightM) * innerH),
        SPONGE_CELLS + 1,
        this.height - SPONGE_CELLS - 2
      );
      // Scale visual amplitude gently by transmit power (dBm)
      const powerFactor = clamp(
        Math.pow(10, (node.tx_power_dbm - 20) / 30),
        0.55,
        1.45
      );
      return {
        ix,
        iy,
        amplitude: (node.is_primary ? 1.15 : 1.0) * powerFactor,
        phaseOffset: i * 0.65,
      };
    });
  }

  /**
   * Triggers a high-energy radar pulse burst from all active router nodes.
   */
  public pulse(): void {
    this.pulseAge = 0;
  }

  /**
   * Advances the 2D TMz FDTD wave simulation by `substeps` time steps.
   */
  public step(substeps = 2): void {
    const nx = this.width;
    const ny = this.height;
    const ez = this.ez;
    const hx = this.hx;
    const hy = this.hy;
    const caE = this.caE;
    const cbE = this.cbE;
    const daH = this.daH;
    const dbH = this.dbH;
    const env = this.envelope;

    for (let s = 0; s < substeps; s++) {
      // 1. Update Hx and Hy
      for (let y = 0; y < ny - 1; y++) {
        const row = y * nx;
        const nextRow = row + nx;
        for (let x = 0; x < nx - 1; x++) {
          const idx = row + x;
          const ezC = ez[idx];
          hx[idx] = daH[idx] * hx[idx] - dbH[idx] * (ez[nextRow + x] - ezC);
          hy[idx] = daH[idx] * hy[idx] + dbH[idx] * (ez[idx + 1] - ezC);
        }
      }

      // 2. Update Ez
      for (let y = 1; y < ny - 1; y++) {
        const row = y * nx;
        const prevRow = row - nx;
        for (let x = 1; x < nx - 1; x++) {
          const idx = row + x;
          const curlH = hy[idx] - hy[idx - 1] - (hx[idx] - hx[prevRow + x]);
          const nextEz = caE[idx] * ez[idx] + cbE[idx] * curlH;
          ez[idx] = nextEz;
          const mag = nextEz >= 0 ? nextEz : -nextEz;
          // Fast attack, smooth decay envelope
          const prevEnv = env[idx];
          env[idx] = mag > prevEnv ? prevEnv * 0.72 + mag * 0.28 : prevEnv * 0.965 + mag * 0.035;
        }
      }

      // 3. Inject soft multi-source continuous sinusoidal + optional burst pulse
      const t = this.stepCount;
      let burst = 0;
      if (this.pulseAge < 26) {
        // Gaussian-windowed high-energy radar burst
        const u = (this.pulseAge - 8) / 5.2;
        burst = 2.4 * Math.exp(-u * u) * Math.sin(this.omega * 1.15 * this.pulseAge);
        this.pulseAge++;
      }

      for (let i = 0; i < this.sources.length; i++) {
        const src = this.sources[i];
        const cont = Math.sin(this.omega * t + src.phaseOffset) * 0.62;
        const drive = (cont + burst) * src.amplitude;
        const centerIdx = src.iy * nx + src.ix;

        // Soft 3x3 Gaussian kernel avoids grid dispersion artifacts at source point
        ez[centerIdx] += drive * 0.52;
        ez[centerIdx - 1] += drive * 0.12;
        ez[centerIdx + 1] += drive * 0.12;
        ez[centerIdx - nx] += drive * 0.12;
        ez[centerIdx + nx] += drive * 0.12;
      }

      this.stepCount++;
    }
  }

  /**
   * Returns the inner floorplan viewport bounds (excluding the absorbing boundary sponge)
   * so the renderer maps the floorplan 1:1 with zero edge distortion.
   */
  public getInnerBounds(): { x: number; y: number; w: number; h: number } {
    return {
      x: SPONGE_CELLS,
      y: SPONGE_CELLS,
      w: this.width - 2 * SPONGE_CELLS,
      h: this.height - 2 * SPONGE_CELLS,
    };
  }

  /**
   * Direct read-only access to the live Ez and envelope field grids for 3D shaders/overlays.
   */
  public getFields(): { ez: Float32Array; envelope: Float32Array } {
    return { ez: this.ez, envelope: this.envelope };
  }

  /**
   * Renders the active electromagnetic field into an ImageData of size (this.width x this.height)
   * using a clean light-mode architectural palette on #FFFFFF.
   */
  public renderToImageData(imgData: ImageData): void {
    const data = imgData.data;
    const ez = this.ez;
    const env = this.envelope;
    const size = this.width * this.height;

    for (let i = 0; i < size; i++) {
      const v = ez[i];
      const e = env[i];

      const absV = v >= 0 ? v : -v;
      const waveGlow = absV / (absV + 0.26); // [0..1)
      const envGlow = e / (e + 0.32); // [0..1)

      // Start from crisp white (#FFFFFF)
      let r = 255;
      let g = 255;
      let b = 255;

      // Soft ambient field presence tint (light sky)
      if (envGlow > 0.015) {
        r -= envGlow * 28;
        g -= envGlow * 10;
        b -= envGlow * 2;
      }

      if (v > 0) {
        // Positive wavefront crest: crisp teal/sky blue
        const crest = waveGlow;
        r -= crest * 165;
        g -= crest * 55;
        b -= crest * 18;
      } else if (v < 0) {
        // Negative wavefront trough: softer slate-blue
        const trough = waveGlow;
        r -= trough * 110;
        g -= trough * 70;
        b -= trough * 12;
      }

      const p = i << 2;
      data[p] = r < 0 ? 0 : r > 255 ? 255 : r;
      data[p + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
      data[p + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      data[p + 3] = 255;
    }
  }
}
