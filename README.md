# DeadZone

**Physics-verified Wi-Fi placement & electromagnetic wave studio powered by Gemini 4, Gemini Managed Agents, and Gemini Audio.**

Every apartment in Singapore has a reinforced concrete household shelter (bomb shelter) that attenuates 5 GHz / 6 GHz Wi-Fi by **28–35 dB**—turning back bedrooms into dead zones. **DeadZone** converts any floorplan photo and spoken instruction into a real-time 2D/3D electromagnetic simulation, using a **Gemini Managed Agent** (`antigravity-preview-09-2026`) backed by a deterministic multi-wall RF solver to prove the single best wall-snapped spot for your router so every room gets fast, legal coverage.

![DeadZone 3D Cutaway — Live FDTD Waves & Wall-Penetration Signal Rays](docs/screenshots/3d-waves-rays.png)

---

## Visual Walkthrough

### 1. 3D Iso-Contour Heatmap & Wall-Loss Penetration Rays
Architectural cutaway walls automatically dip toward the camera so interior floors are never occluded. Wall materials are encoded on clean section top-caps (**Amber** = 28 dB Bomb Shelter, **Charcoal** = 16 dB Concrete, **Crimson** = 10 dB Brick, **Sky** = 6 dB Glass), while 3D signal beams step down from **emerald → amber → crimson** at each wall impact point.

![3D Iso-Contour Heatmap with Wall Penetration Rays](docs/screenshots/3d-heatmap-contours.png)

### 2. One-Click Optimization (`Fix my Wi-Fi`) & Before/After Split Compare
Gemini never guesses coordinates by eye: candidate single-router placements are verified against a deterministic ITU-R P.1238 + Keenan-Motley multi-wall diffraction solver across habitable coverage, priority room SLAs, wall/wet-zone placement DRC, and Singapore IMDA EIRP limits (`<= 23 dBm`).

| Optimized 3D Coverage (`69% → 85.9%`, `603 Mbps` avg) | 3D Split Compare (`Before` vs. `After`) |
| :---: | :---: |
| ![Optimized 3D Heatmap](docs/screenshots/3d-optimized-heatmap.png) | ![3D Split Compare](docs/screenshots/3d-split-compare.png) |

### 3. Clipped Architectural Blueprint Overlay & 2D Wave Studio
Toggle **Plan** in 3D to map uploaded furniture blueprints cleanly inside the sculpted room slabs, or switch to the **2D Canvas** for top-down FDTD wave propagation and interactive door/wall material editing.

| 3D Waves + Architectural Furniture Plan | 2D Electromagnetic Wave Canvas |
| :---: | :---: |
| ![3D Waves with Plan Overlay](docs/screenshots/3d-waves-plan.png) | ![2D Wave Overview](docs/screenshots/2d-waves-overview.png) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React 18 + Vite + Three.js + Canvas)"]
        C2D["2D FDTD Wave & Heatmap Canvas"]
        C3D["3D Architectural Cutaway + Penetration Rays"]
        VoiceUI["Voice Orb (Push-to-Talk + Text Fallback)"]
    end

    subgraph Server["FastAPI Backend (Single-Container Cloud Run)"]
        Vision["Floorplan Vectorizer\n(gemini-4-neon Structured JSON)"]
        Audio["Dual-Speed Voice Router\n(gemini-4-neon + gemini-3.8-flash-lite-tts)"]
        RF["Deterministic Multi-Wall RF Solver\n(NumPy + SciPy 4-Gate Verifier)"]
    end

    subgraph Cloud["Gemini Enterprise Agent Platform"]
        Agent["Gemini Managed Agent\n(antigravity-preview-09-2026, remote sandbox)"]
    end

    Client <-->|"REST + SSE"| Server
    Vision --> RF
    Audio --> RF
    Server <-->|"Interactions API"| Agent
```

### Key Technical Highlights
- **60fps 2D TMz Yee-Grid FDTD Engine (`frontend/src/engine/fdtd.ts`):** Solves coupled Maxwell curl equations ($E_z, H_x, H_y$) in `Float32Array` buffers with impedance-matched absorbing boundaries, band-scaled wavelengths (`2.4 / 5 / 6 GHz`), and live open/closed doorway diffraction.
- **3D Architectural Maquette & Ray-Impact Visualizer (`frontend/src/components/RFCanvas3D.tsx`):** Extrudes room polygons with zero outer bounding-box bleed, renders gradient-smoothed `-54 / -62 / -67 dBm` iso-contours, bakes room typography flat onto floors, and traces 3D wall-penetration beams with glowing attenuation rings.
- **Multimodal Floorplan Vision (`backend/gemini_vision.py`):** Uses the unified `google-genai` SDK with structured Pydantic schemas to extract metric walls, materials, doors, and room polygons from uploaded floorplan images.
- **Managed Agent + Deterministic Local Mirror (`backend/managed_agent.py`, `backend/rf_engine.py`):** Streams optimization steps over SSE using `client.interactions.create` (`antigravity-preview-09-2026`) with automatic sub-second fallback to the identical local `scipy` solver so interactive edits never block.
- **Push-to-Talk Spatial Voice Control (`backend/gemini_audio.py`):** Native audio understanding routes quick what-if edits (band switches, opening/closing doors, coverage questions) locally in `<2s` with spoken `gemini-3.8-flash-lite-tts` engineering readback, or triggers full re-optimization when placement constraints change.

---

## Project Structure

```text
├── backend/
│   ├── main.py              # FastAPI app, SSE optimizer stream, static SPA server
│   ├── config.py            # Unified google-genai client & env configuration
│   ├── rf_engine.py         # Vectorized multi-wall RF solver, 4-gate DRC & optimizer
│   ├── gemini_vision.py     # Floorplan image -> structured metric geometry
│   ├── managed_agent.py     # Gemini Managed Agent (Interactions API) + fallback
│   ├── gemini_audio.py      # Native audio command parser + TTS synthesis
│   ├── presets.py           # Authentic Singapore HDB 4-Room BTO & 5-Room presets
│   ├── schemas.py           # Shared Pydantic contracts
│   └── tests/               # Pytest unit & API verification suite
├── frontend/
│   └── src/
│       ├── engine/fdtd.ts           # 60fps 2D Yee-grid FDTD Maxwell wave solver
│       ├── components/RFCanvas.tsx  # Interactive 2D RF wave & split-compare canvas
│       ├── components/RFCanvas3D.tsx# Three.js 3D cutaway, iso-contours & signal rays
│       ├── components/ControlDrawer.tsx # Scorecard checks, Voice Orb & Agent Log
│       └── components/TopBar.tsx    # Preset switcher, band/view/2D-3D controls
├── sample_floorplans/       # Sample HDB BTO & resale floorplan images
├── docs/screenshots/        # Visual documentation screenshots
└── Dockerfile               # Multi-stage Node 22 + Python 3.12 Cloud Run image
```

---

## Quick Start (Local Development)

### 1. Configure Environment
Copy `.env.example` to `.env` and configure either **Express Mode API Key** or **Google Cloud ADC**:

```bash
cp .env.example .env
```

```ini
# Option A: Express Mode API Key
GOOGLE_GENAI_USE_ENTERPRISE=true
GOOGLE_API_KEY=your-api-key

# Option B: Google Cloud ADC
GOOGLE_GENAI_USE_ENTERPRISE=true
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GOOGLE_CLOUD_LOCATION=global
```

*(Note: DeadZone also runs out-of-the-box in deterministic **Local Physics Mode** if no Gemini credentials are set.)*

### 2. Install & Build
```bash
# Build frontend static bundle
cd frontend
npm install
npm run build
cd ..

# Install Python backend dependencies
python -m pip install -r backend/requirements.txt
```

### 3. Run Server
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8080
```
Open **http://127.0.0.1:8080** in your browser.

### 4. Run Tests
```bash
python -m pytest backend/tests -q
```

---

## Deploy to Google Cloud Run

DeadZone ships as a single-container service (`Dockerfile` builds the Vite frontend and serves both `/api/*` and static assets via FastAPI on `$PORT`):

```bash
gcloud run deploy deadzone \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --set-env-vars="GOOGLE_GENAI_USE_ENTERPRISE=true,GOOGLE_CLOUD_PROJECT=$(gcloud config get-value project),GOOGLE_CLOUD_LOCATION=global"
```
