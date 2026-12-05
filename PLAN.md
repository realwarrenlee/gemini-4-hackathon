# DeadZone — Execution & Architecture Plan
**Event:** JustBuildLah with Gemini 4 for Everyone (Google Singapore × 65labs)  
**Track:** Technical Developers (Solo)  
**Submission Hard Cutoff:** Saturday, 5 December 2026 · **4:00 PM SGT** (Deploy window opens **3:30 PM SGT**)  
**Target Awards:** Technical Developers 1st Place ($1,500) + **Best use of Managed Agents** ($500) + **Best use of Gemini Audio** ($500) + **Best use of Gemini 4** ($500)

---

## 1. The 10-Second Pitch (First 10s of Demo Video & Stage Finals)
> *"Every apartment in Singapore has a reinforced concrete bomb shelter that silently kills 5GHz Wi-Fi. **DeadZone** turns any floorplan photo and a spoken sentence into a live electromagnetic wave simulation—and uses a **Gemini Managed Agent** to mathematically prove and place the minimum mesh routers needed so every desk and bed gets 300+ Mbps."*

### Why DeadZone Hits the Exact Gemini 4 Winner Formula
1. **3-Second Visual Comprehension (Zero Spreadsheets):** Glowing 2D FDTD electromagnetic waves ripple out from your router at 60fps in WebGL/Canvas, visibly reflecting off reinforced concrete HDB household shelter walls, casting deep red shadow zones in the master bedroom, and snapping into emerald green coverage when the optimized mesh node drops in.
2. **Everyday Practical Problem (Singapore + Global):** Solves a real headache in every HDB BTO/resale flat, condo, and office (including Google Developer Space!).
3. **"The Model Never Guesses the Physics" (Hard Deterministic Check):** Just like *Eagle*, *BEAMTEAM*, and *routr*, Gemini 4 **never** hallucinates signal strength or coordinates by eye. A **Gemini Managed Agent** (`antigravity-preview-09-2026`, `environment="remote"`) executes a deterministic Python **Helmholtz / Multi-Wall Ray-Tracing + FDTD RF Solver** in its isolated Linux sandbox, verifying `RSSI >= -62 dBm` and `5GHz SINR >= 20 dB` across 100% of user target zones before approving a layout.

---

## 2. Prize & Rubric Alignment Matrix

| Prize / Criterion | How DeadZone Nails It |
| :--- | :--- |
| **Best use of Gemini 4** | **`gemini-4-hydrogen` / `gemini-4-neon`** via the unified `google-genai` SDK (`>=3.5.0,<4`) parses messy floorplan images (HDB blueprints, hand sketches, office maps), classifies structural wall materials (`reinforced_concrete_shelter` = 28 dB loss @ 5GHz, `brick_wall` = 10 dB, `drywall` = 3 dB, `glass` = 2 dB, `fire_door` = 6 dB), calibrates real-world scale in meters, and grounds spoken room constraints to `[y_min, x_min, y_max, x_max]` coordinates. |
| **Best use of Gemini Audio** | **Push-to-Talk Voice-First Spatial Control + Text Fallback:** Speak naturally (English/Singlish!) via browser `MediaRecorder` → **`gemini-4-hydrogen`** native audio input (structured constraints & what-if commands) + **`gemini-3.8-flash-lite-tts`** spoken engineering readback. Dual-speed routing: instant local re-sim + TTS for band/door/speed queries (`<2s`), and stateful Managed Agent re-optimization (`previous_interaction_id`) when constraints require moving/adding mesh nodes. Includes a text input fallback next to the Voice Orb for noisy venues or mic-less judges. |
| **Best use of Managed Agents** | Uses the **Gemini Interactions API** (`client.interactions.create` with `agent="antigravity-preview-09-2026"`, `environment="remote"`, plus stateful `previous_interaction_id`). We pass our compact Python 5-gate RF verifier into the remote Linux sandbox; the agent writes and runs its own optimization loop (first proving why a naive dead-zone repeater fails Gate 3 backhaul, then solving for a valid line-of-sight relay) with exact decimal parity to our local UI verifier and automatic local fallback on timeout. |
| **Technical Merit ("Hard part + how we checked it")** | **Dual-Engine Physics Split:** (1) Backend vectorized NumPy **ITU-R P.1238 + Keenan-Motley Multi-Wall & Corner Diffraction Solver** (`<50ms`) with a 5-gate DRC (Target SLA, Whole-Home Coverage, Mesh Backhaul `>= -58 dBm`, Physical Wall/Forbidden-Zone DRC, and IMDA `<= 23 dBm` legal EIRP); (2) Frontend real-time **60fps 2D TMz Yee-grid FDTD Wave Equation** in HTML5 Canvas driven by the exact wall material attenuation/reflection grid. |

> [!IMPORTANT]
> **SDK & Model Guardrails (Strict Compliance):**
> - Use **ONLY** the unified Google Gen AI SDK (`google-genai>=3.5.0,<4` in Python; `@google/genai@^3.3.0` if needed in TS). Legacy packages (`google-cloud-aiplatform`, `google-generativeai`) are strictly unsupported for Interactions and must never be imported.
> - Use **Gemini 4 models** (`gemini-4-hydrogen` for fast multimodal floorplan extraction & low-cost quota safety on $50 credits; `gemini-4-neon` with lowercase `thinking_level="medium"` or `"high"` for complex spatial reasoning) and **never** deprecated `gemini-2.5-*`, `gemini-2.0-*`, or `gemini-1.5-*` models.
> - Supports both **Express Mode API Key** (`GOOGLE_API_KEY` + `GOOGLE_GENAI_USE_ENTERPRISE=true`) for rapid local dev and **GCP ADC** (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION="global"`, `GOOGLE_GENAI_USE_ENTERPRISE=true`) on Cloud Run.

---

## 3. System Architecture (Single-Container Cloud Run Deployment)

```mermaid
flowchart LR
    subgraph Browser["Frontend (React + Vite + HTML5 WebGL/Canvas)"]
        UI["Interactive Blueprint & Wave Sim Canvas\n(60fps Animated FDTD Wave Ripples + dBm Heatmap)"]
        Mic["Live Mic / Audio Capture\n(Voice Constraints & What-If Edits)"]
        Upload["Floorplan Upload + 1-Click Presets\n(4-Room HDB BTO, 5-Room Resale, Google Dev Space)"]
    end

    subgraph CloudRun["Cloud Run Service (FastAPI on 0.0.0.0:$PORT)"]
        API["FastAPI Orchestrator + SSE Event Stream"]
        Vision["Floorplan Vectorizer\n(gemini-4-hydrogen Structured JSON)"]
        Voice["Audio Constraint Parser & Dual-Speed Router\n(gemini-4-hydrogen Native Audio + Text Fallback)"]
        LocalVerify["Deterministic Mirror Verifier\n(NumPy RF + Backhaul + Outlet DRC)"]
    end

    subgraph GeminiPlatform["Gemini Platform (Google Cloud)"]
        MA["Managed Agent Sandbox\n(antigravity-preview-09-2026, environment='remote')\nRuns SciPy RF Optimizer & Invariant Tests"]
        TTS["Spoken RF Diagnosis\n(gemini-3.8-flash-lite-tts)"]
    end

    Upload --> API
    Mic --> Voice
    API --> Vision
    Vision --> MA
    Voice --> MA
    MA --> LocalVerify
    LocalVerify --> API
    API --> TTS
    API -->|"SSE Live Optimization Frames"| UI
```

---

## 4. The Core Technical Engine ("The Hard Part & How We Checked It")

### Layer A: Multimodal Floorplan → Electromagnetic Geometry (`gemini-4-hydrogen`)
Given any floorplan image (PNG/JPG) + optional spoken audio recording:
1. Extracts normalized room polygons, labels (`Living Room`, `Household Shelter`, `Master Bedroom`, `Study`, `Kitchen`), doors, and wall segments `[x1, y1, x2, y2]`.
2. Assigns physics-grounded RF attenuation properties per wall material across **2.4 GHz**, **5 GHz**, and **6 GHz (Wi-Fi 7)**:
   - **HDB Household Shelter (Reinforced Concrete 250–300mm + Steel Rebar):** `28 dB` (5 GHz) / `35 dB` (6 GHz) + high reflection coefficient $\Gamma = 0.82$.
   - **Structural Concrete / Shear Wall:** `16 dB` (5 GHz).
   - **Brick / Masonry Partition:** `10 dB` (5 GHz).
   - **Drywall / Gypsum Partition:** `3.5 dB` (5 GHz).
   - **Timber Door (Closed vs Open toggle!):** `4 dB` closed / `0.5 dB` open.
   - **Low-E Exterior Glass:** `6 dB` (5 GHz).
3. Parses spoken user constraints from audio into formal constraints:
   - `fixed_ont_location`: e.g., Living Room TV console `(x, y)`
   - `priority_targets`: e.g., `[{"room": "Master Bedroom", "min_rssi_dbm": -60, "usage": "4K Zoom"}, {"room": "Study", "min_rssi_dbm": -58, "usage": "Low-latency gaming"}]`
   - `forbidden_zones`: e.g., `["Household Shelter", "Bath 1", "Bath 2", "Kitchen Wet Zone"]`

### Layer B: Managed Agent Sandbox Optimization + Verification Loop
Inside the Managed Agent session (`client.interactions.create(agent="antigravity-preview-09-2026", environment="remote")` with `previous_interaction_id` for iterative voice edits):
1. **Baseline Proof of Failure ("Before"):** Computes the exact RSSI heatmap ($120 \times 120$ spatial grid) with a single ISP router at the fibre point. Quantifies exact dead zones (e.g., *Study Desk = `-79.4 dBm` [DEAD — 8 Mbps, packet loss 14%] due to 28 dB Household Shelter shadow*).
2. **Minimum-Hardware Optimizer:** Searches $k = 1, 2, 3$ mesh nodes using `scipy.optimize.differential_evolution` + wall-snapping so nodes sit cleanly along real interior walls (not floating in the middle of a bed!).
3. **5-Gate Deterministic Verification Suite (Must Pass All 5):**
   - **Gate 1 — Target Zone SLA Check:** 100% of priority target points achieve `RSSI >= -62 dBm` (equivalent to `>= 300 Mbps` PHY rate on 5GHz 80MHz).
   - **Gate 2 — Whole-Home Coverage Check:** `>= 92%` of habitable floor area (excluding bomb shelter interior & bathrooms) exceeds `-67 dBm`.
   - **Gate 3 — Mesh Backhaul Viability Check (Crucial Trap Catcher!):** Beginners put the mesh repeater *inside* the dead zone—where it gets no signal from the main router! Our checker enforces `RSSI(primary -> repeater) >= -58 dBm` so the wireless backhaul itself isn't choked!
   - **Gate 4 — Physical Placement DRC:** Every node is inside the apartment boundary, outside `forbidden_zones`, and within `0.45m` of an interior structural wall / power-outlet candidate.
   - **Gate 5 — Conservation & Monotonicity Sanity Check:** Verifies free-space path loss $L_{\text{FSPL}}(d) = 20\log_{10}(d) + 20\log_{10}(f) - 27.55$ + wall intersections contains zero `NaN`s and strictly obeys transmit power bounds (`EIRP <= 23 dBm` IMDA Singapore legal limit!).

### Layer C: Real-Time Browser 2D FDTD Wave Pulse Visualizer (The Visual Wow)
While the backend computes exact steady-state dBm heatmaps, the frontend HTML5 Canvas / WebGL shader runs a **live interactive 60fps 2D Wave Equation (`FDTD`) ripple simulation** over the exact wall permittivity/attenuation grid:
- Click **"Pulse Signal"** (or drop a router anywhere on the map by hand!) and **watch glowing cyan/emerald electromagnetic wavefronts expand outward**, bounce off the thick white HDB bomb shelter walls, diffract through open doorways, and fade in concrete shadows!
- Toggle between:
  1. **Live Wave Propagation Mode** (mesmerizing radar/ripple physics)
  2. **Steady-State Speed / dBm Heatmap** ( crisp Red `-85 dBm` → Amber `-68 dBm` → Emerald `-45 dBm` contours + estimated Mbps tooltip everywhere you hover!)
  3. **Before vs. After Split Slider** (`1 ISP Router: 46% Coverage` ↔ `Managed Agent Verified 2-Node Mesh: 98.4% Coverage`)

---

## 5. Exact UI Layout (Zero Clutter, 100% Visual Stage Impact)

Single-screen dark-mode spatial engineering studio (`#090D16` obsidian background so glowing waves & heatmaps pop on the stage projector):

1. **Top Header Bar:**
   - **DeadZone** logo + **Preset Switcher** (`4-Room HDB BTO (Bomb Shelter)` | `5-Room Resale + Study` | `Google SG Developer Space` | `Upload Floorplan Photo` with 1-click **"Try Real HDB Floorplan"** chips backed by `sample_floorplans/*.jpg`)
   - **Band Toggle:** `2.4 GHz` | `5 GHz (Default)` | `6 GHz Wi-Fi 7` | `Toggle Doors Open/Closed`
2. **Main Center Stage (72% width) — Interactive RF Physics Canvas:**
   - Semi-transparent uploaded blueprint underlay + color-coded material walls (click any wall to cycle material: Concrete Shelter / Brick / Drywall / Glass; click any door on stage to slam it shut and watch the signal drop in real time!).
   - Draggable **ONT Primary Router**, **Target Pins**, and **Agent-Placed Mesh Nodes** with live wireless backhaul laser link (`-51 dBm Backhaul: EXCELLENT`).
   - Floating **Before / After Coverage Score Pills** (`Dead Zones: 38% → 0%` | `Study Zoom Desk: 12 Mbps → 640 Mbps`).
3. **Right Control & Verification Drawer (28% width):**
   - **Push-to-Talk Voice Orb (Gemini Audio) + Text Fallback:** Hold to speak in English/Singlish (or type in noisy venues) → live transcript + instant constraint pills (`Fixed Fibre: Living TV`, `Priority: Master & Study`, `Avoid: Kitchen`). Dual-speed routing: instant local re-sim + TTS for band/door/speed queries, stateful Managed Agent (`previous_interaction_id`) for constraint re-optimization.
   - **Managed Agent Verification Log (Live Streaming SSE):**
     - Shows real sandbox steps: `1. Parsed 14 walls (1 HDB Shelter @ 28dB)` → `2. Naive midpoint repeater FAILED Gate 3 (Backhaul -69 dBm behind shelter)` → `3. Hallway line-of-sight bounce PASSED all 5 gates (-52 dBm backhaul, -56 dBm Master Bedroom)!`
   - **5-Gate Green Proof Scorecard** (expandable with exact math/dBm values for technical judges).

---

## 6. Hour-by-Hour Solo Sprint Schedule (10:20 AM → 4:00 PM SGT)

| Time Window | Milestone | Deliverable / Definition of Done |
| :--- | :--- | :--- |
| **10:20 – 10:35 AM** | **Repo & Skeleton Setup** *(Right Now)* | Scaffold FastAPI backend + Vite/React/Tailwind frontend + `Dockerfile` + `.gcloudignore` locally. |
| **10:35 – 10:50 AM** | **Claim $50 Credits & Cloud Init** | Claim credits at `goo.gle/justbuildlah-credits`, run `gcloud config set project`, enable `aiplatform.googleapis.com`, `run.googleapis.com`, `cloudbuild.googleapis.com`, verify `google-genai` call works. |
| **10:50 – 11:40 AM** | **Phase 1: Deterministic RF Engine + 60fps Wave Canvas** | Build Python multi-wall ITU-R + diffraction solver, 5-gate DRC checker, `scipy` optimizer, and the browser 60fps 2D FDTD wave + dBm heatmap canvas with **3 built-in presets** (including authentic 4-Room HDB BTO & Google Developer Space). |
| **11:40 – 12:15 PM** | **Phase 2: Gemini 4 Floorplan Vision + Managed Agent Loop** | Wire `gemini-4-hydrogen` structured JSON floorplan extraction + `client.interactions.create` Managed Agent (`antigravity-preview-09-2026`, `environment="remote"`) with SSE live progress + deterministic fallback mirror so stage demo can never timeout. |
| **12:15 – 12:45 PM** | **Quick Lunch** | Eat fast in Developer Space / Engagement Space; test uploading 3 real HDB floorplan JPGs downloaded from HDB/PropertyGuru style layouts. |
| **12:45 – 1:45 PM** | **Phase 3: Gemini Audio (Voice Input + Spoken RF Diagnosis)** | Add browser microphone recording (`MediaRecorder`) + text fallback → multimodal audio constraint parsing & dual-speed router (`gemini-4-hydrogen`) + spoken diagnosis (`gemini-3.8-flash-lite-tts`) so you talk to the floorplan hands-free and it talks back! |
| **1:45 – 2:30 PM** | **Phase 4: Stage Polish & "Aha!" Interactions** | Add interactive **Click-to-Close Door** live wave update, **Before/After Comparison Slider**, **IMDA 23 dBm Legal Power Check**, and show the **"Failed Naive Repeater vs. Hallway Diffraction Bounce"** story clearly in the UI. |
| **2:30 – 3:00 PM** | **Phase 5: First Cloud Run Deploy & Public GitHub Repo** | Deploy early (`2:30 PM`—1 hour before deadline!) to Cloud Run (`asia-southeast1` for fast SG latency, with `GOOGLE_CLOUD_LOCATION=global` for Gemini 4 Interactions), push clean open-source MIT repo (zero secrets!). |
| **3:00 – 3:35 PM** | **Phase 6: Record Crisp 2m30s Demo Video** | Record 1080p screen + mic following the exact 10-second hook rubric; verify live Cloud Run URL works in an incognito window. |
| **3:35 – 3:50 PM** | **Submit to Technical Developers Form** | Submit Cloud Run URL + GitHub repo + video at the Technical Developers Gavel link (`10+ mins` buffer before 4:00 PM lock!). |

---

## 7. Built-In Reliability & Quota Guardrails ($50 Credit Protection)
1. **Default to `gemini-4-hydrogen` (`thinking_level="low"` / `"medium"`)** for rapid vision/audio turns (~pennies per run), saving `gemini-4-neon` / Managed Agent sandbox runs for optimization steps.
2. **Hybrid Managed Agent + Deterministic Sandbox Execution:**
   - Primary path invokes the real Gemini Managed Agent (`antigravity-preview-09-2026`, `environment="remote"`) via the Interactions API and streams each verification step to the UI.
   - Because live stage demos only last 3 minutes with no Q&A, the exact same Python 5-gate `scipy` RF verifier also lives in `backend/rf_engine.py` so interactive slider/door clicks re-verify in **<80ms** locally on Cloud Run without burning $5 of credits per mouse drag!
3. **Zero-Secret Repo Hygiene:** `.gitignore` and `.gcloudignore` block `.env`, `*.json` service account keys, and temp uploads; Cloud Run uses runtime service account ADC (`roles/aiplatform.user`) so zero API keys ever touch GitHub.

---

## 8. The Winning 3-Minute Demo Script (Video & 5:00 PM Finals Stage)
- **`0:00 – 0:10` (The Hook — Result on Screen Immediately):** Show the 4-room HDB floorplan with live cyan electromagnetic waves slamming into the Household Shelter and leaving the Master Bedroom blood-red. *"Every Singaporean knows the HDB bomb shelter kills your Wi-Fi—and putting a repeater inside the dead bedroom fails because the repeater itself gets no signal. DeadZone solves this with real wave physics and Gemini Managed Agents."*
- **`0:10 – 0:55` (Upload Any Floorplan + Speak via Gemini Audio):** Drop a raw HDB BTO floorplan image on screen. Hold the mic button and say: *"Fibre point is behind the living room TV, my partner and I take Zoom calls in the Master Bedroom and Study, don't place anything in the kitchen."* Watch **Gemini 4** vectorize all concrete/brick/glass walls and doors in seconds.
- **`0:55 – 1:50` (The Hard Part + Managed Agent Self-Check):** Trigger **Optimize & Verify**. Point to the live verification log: *"Gemini never guesses coordinates. Our Managed Agent runs a multi-wall diffraction and FDTD wave solver in its sandbox. Look at Attempt 1: placing a repeater near the bedroom failed Gate 3 because wireless backhaul dropped to -69 dBm behind the concrete shelter. On Attempt 2, it discovered a hallway line-of-sight bounce—passing all 5 deterministic gates including Singapore IMDA's 23 dBm power limit."*
- **`1:50 – 2:35` (Interactive Physics Wow):** Click **"Pulse Waves"**—watch 60fps waves diffract cleanly around the bomb shelter corner via the hallway relay node, turning the whole flat emerald green (`42 Mbps → 680 Mbps`). Click the Master Bedroom door to **close it live** and speak: *"What if we upgrade to 6GHz Wi-Fi 7 with the door shut?"*—watch 6GHz attenuation drop and hear Gemini's instant spoken engineering diagnosis.
- **`2:35 – 2:55` (Close on Google Developer Space Meta-Demo):** Click the **Google SG Developer Space** preset—show 335 attendees + concrete pillars solved in 3 seconds on the live Cloud Run URL.

---

## 9. Swarm Parallelization & File Ownership

### Stage 0 — Shared Contract (Coordinator First)
- `backend/__init__.py`, `backend/schemas.py`, `backend/config.py`
- `frontend/src/types.ts`

### Stage 1 — 4 Parallel Swarm Workers (Zero File Overlap)
1. **`rf-engine`:** Owns `backend/rf_engine.py`, `backend/presets.py`, `backend/tests/test_rf_engine.py`
2. **`gemini-services`:** Owns `backend/gemini_vision.py`, `backend/managed_agent.py`, `backend/gemini_audio.py`, `backend/tests/test_gemini_services.py`
3. **`wave-canvas`:** Owns `frontend/src/engine/fdtd.ts`, `frontend/src/components/RFCanvas.tsx`
4. **`ui-shell`:** Owns `frontend/src/api/client.ts`, `frontend/src/components/TopBar.tsx`, `frontend/src/components/ControlDrawer.tsx`, `frontend/src/components/UploadModal.tsx`, `frontend/src/App.tsx`, `frontend/src/index.css`, `frontend/src/main.tsx`

### Stage 2 — Integration & E2E Verification (Coordinator)
- `backend/main.py` (FastAPI orchestrator + SSE + static `frontend/dist` + `/sample_floorplans`)
- Full `pytest` + `npm run build` + live server smoke test.
