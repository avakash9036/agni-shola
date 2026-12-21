# Ooty Hacks 2026 — Mission Strategy & Proposed Concept

**Event:** Ooty Hacks (*"The Summit Expedition"*, 19–20 Dec 2026, 24-hour offline Applied AI Hackathon) `[Event Logistics Require Organizer Confirmation]`  
**Venue `[Confirm at Onboarding]`:** Niligiri Mavatta Vokkaligara Sangam Girriappa Gowder Mandapam, Peytons Road, Ooty, Tamil Nadu  
**Implementation Stack:** Rust (simulation, ONNX inference, server) + Lightweight Interactive Web UI  
**Proposed Primary Concept:** **AGNI-SHOLA** *(for Mission 01 — "The Fireline", if assigned/chosen at kickoff)*

> [!WARNING]
> **Simulation Prototype & Mission Status:** The public Unstop event page lists **both** Mission 01 (*"The Fireline"*) and Mission 02 (*"Echoes of the Wild"*), noting that teams are assigned one of the two and that the **full problem statement, official datasets, and evaluation brief are revealed at kickoff (1:30 PM, 19 Dec 2026)** `[Unconfirmed Until Kickoff]`. **AGNI-SHOLA** is our proposed concept for Mission 01. All runtime throughput, latency, and FPS figures below are **unmeasured targets**, not benchmarked results. This prototype is an **uncalibrated demo only — not operational firefighting guidance**.

---

## 1. Mission Evaluation (24-Hour Offline Rust Lens)

| Evaluation Criterion | Proposed Concept: *The Fireline* (Forest Safety, Simulation, Autonomous Systems) | Public Track: *Echoes of the Wild* (Multimodal AI, CV, Acoustic Intelligence) |
| :--- | :--- | :--- |
| **Why Rust Fits Well** | **Compute-bound simulation.** Parallel Monte Carlo cellular-automaton rollouts (`rayon`), deterministic A\*/optimization solvers, and CPU ONNX risk inference (`ort`) directly showcase Rust's memory safety and multi-core throughput without GC pauses. | **Moderate advantage.** Rust can run ONNX (`ort`) for audio/vision, while `rustfft` handles STFT/Mel-Spectrograms, though CV/audio preprocessing and NMS post-processing take longer to prototype in 24h than in Python. |
| **24-Hour Offline Feasibility** | **High.** Needs only lightweight terrain/elevation/fuel grids (reprojected SRTM/landcover Nilgiris sub-tile) and small tabular/spatial ONNX models (<10 MB target). No GPU dependency or multi-GB media datasets. | **Medium-Risk.** Requires pre-cached audio/image datasets and pretrained CV/acoustic ONNX models; a noisy hackathon hall breaks live microphone demos (requiring pre-cached WAV replay). |
| **Live Demo Impact** | **Interactive Sandbox.** Judges click anywhere on a 2D Nilgiris sub-tile map to ignite a simulated fire, shift wind/humidity, and watch CA spread + heuristic drone/firebreak dispatch respond in real time. | **Replay-Driven.** Usually ends up as "replay an audio clip or image, view class label/score," which feels less dynamic on stage unless paired with a spatial map. |
| **Hour 12 ("The Fog Descends") Fit** | **Natural fit.** Mountain fog = elevation-band visibility dropout, sudden humidity/wind shifts, and comms-denied edge routing—all modeled natively in the simulation. | **Workable, but narrower.** Fog = low-visibility camera-trap degradation (shifting fusion weights toward acoustic-only classification). |
| **Judging Differentiation** | Many hackathon teams build Python/Streamlit dashboards calling weather APIs or LLMs. A **self-contained offline simulation + visual fireline prototype** stands out as focused domain modeling. | Crowded space: many teams run off-the-shelf Python audio/vision pipelines. Requires strong systems/domain framing to differentiate in 24h. |

---

## 2. Why This Project Concept Stands Out (The Idea & Model)

1. **Ecological & Terrain-Specific Modeling:** Rather than treating all forest cells uniformly, AGNI-SHOLA uses **illustrative fuel classes** (*Shola*, *Grassland*, *Eucalyptus*, *Acacia*, *Lantana*) overlaid on a Nilgiris-region terrain backdrop—exploring how preserving moist valley *Shola* patches differs from cutting volatile grass and invasive shrub fuels.
2. **Offline-First Edge Design `[Assumption]`:** Remote watchtowers and field stations in the Nilgiris can experience intermittent cellular coverage. Running the terrain grid, ONNX propensity pass, and simulation locally in a single offline bundle (`agni-shola.exe` + `onnxruntime.dll` + `assets/`) ensures the demo works without cloud APIs or venue Wi-Fi. *(Rust is used simply as the implementation language for clean offline packaging and multi-core execution.)*
3. **Interactive & Quantifiable Simulation Outputs (Uncalibrated):** Rather than static charts, the UI lets judges ignite fires on the terrain, adjust wind/humidity, and inspect **illustrative simulation metrics**: *Hectares Saved (Illustrative)*, *Simulated Containment %*, *Illustrative Risk/Propensity Score*, *Visual Firelines*, and live system telemetry.

---

## 3. Proposed Project Concept: **AGNI-SHOLA** *(Geospatial Wildfire Simulation & Fog-Resilient Fireline Prototype)*

### 3.1 Problem Framing (Nilgiris Context)
The Nilgiris Biosphere Reserve (spanning Mudumalai, Mukurthi, Bandipur corridors, and the Ooty/Coonoor/Gudalur plateau) presents distinct wildfire management challenges:
- **Complex Terrain & Microclimates:** Steep Western Ghats escarpments (1,800 m–2,600 m) create upslope fire acceleration and valley/canyon wind deflection.
- **Shola–Grassland & Invasive Fuel Mosaic:** High-altitude *Shola* forests are confined to moist, sheltered valleys/folds where closed-canopy microclimates and high moisture retard low-intensity surface fires (though young Shola seedlings are **not** intrinsically fire-resistant; Joshi et al., 2020). Surrounding open grasslands experience winter frost (Dec–Feb) that kills frost-intolerant Shola seedlings and cures grass into dry flash fuel, while frost-tolerant exotics (*Acacia mearnsii*, *Eucalyptus*) and invasive *Lantana camara* create volatile ladder fuels and can expand post-fire (Hiremath & Sundaram, 2005; Najar et al., 2019).
- **Responder Workflow & Need `[Unvalidated — Unknown]`:** We have **not** interviewed Tamil Nadu Forest Department personnel or local Nilgiris responders to verify whether they need this tool or whether our workflow assumptions reflect actual field operations. This prototype explores how terrain-aware, offline-capable spatial simulation *could* visualize *illustrative* fireline placement and routing under hypothetical scenarios.

### 3.2 Core AI & Simulation Architecture
AGNI-SHOLA pairs **ONNX Risk Scoring** with a **Parallel Heuristic Cellular Automaton** and **Route/Firebreak Optimization** in one Rust workspace:

1. **Spatial Feature & Toy/Synthetic ONNX Layer (`ort` + Spatial Grid):**
   - A lightweight ONNX model (`toy_propensity_opset15.onnx`, <5 MB target, exported from `scikit-learn` `MLPRegressor` → `skl2onnx` on a synthetic/UCI-Portugal sanity-check dataset) takes an exact **8-feature `Array2<f32>`** vector (`[65536, 8]`) with clamped/normalized inputs (`elevation_norm`, `slope_norm`, `aspect_cos`, `fuel_flammability_code` [arbitrary toy encoding], `ambient_temp_norm`, `rel_humidity_norm`, `dist_road_norm`, `dist_settlement_norm`) and outputs `onnx_propensity_score ∈ [0, 1]` per `50 m × 50 m` cell.
   - **How it is consumed:** `sim-engine` uses `onnx_propensity_score` as an illustrative initial ignition-susceptibility prior and displays it strictly as **"Demo ONNX Propensity Score (Uncalibrated Pipeline)"**—and if ONNX is bypassed by the Rust fallback, the UI label switches to **"Pure-Rust Fallback Propensity (ONNX Bypassed)"**. Changing spread based on this score **does not** validate predictive AI.
   - *Data Note:* The UCI Forest Fires dataset (Cortez & Morais, 2007) is a 517-row burned-area regression dataset from northeast Portugal and **cannot** train or validate a Nilgiris ignition/spread model; it is used *only* as a toy `skl2onnx` → `ort` pipeline sanity check.
2. **Parallel Explicit Slope-Wind-Moisture Cellular Automaton (`rayon`):**
   - Simulates **uncalibrated heuristic** fire propagation across the `256 × 256` Nilgiris-region terrain backdrop (UTM Zone 43N `E: 672,200–685,000 m, N: 1,274,000–1,286,800 m`) with explicit time step `Δt = 1.0 min/tick`, `Δx = 50 m`, **uniform `W_global` in MVD** (orographic `W_local` is Stretch), distinct `rel_humidity ∈ [0, 1]` vs. equilibrium `fine_fuel_moisture ∈ [0.05, 0.40]`, and explicit per-`FuelClass` per-tick probabilities over 8-connected Moore neighbors. *(Explicitly an uncalibrated heuristic CA—**not** a calibrated physics-based Rothermel 1972 or CFD model.)*
   - Uses `rayon` across CPU cores to run **N = 128 parallel Monte Carlo rollouts** (target: `100–500 rollouts/sec`, unmeasured until Hour 18.5–20 benchmark), producing an **illustrative** burn-contour overlay (10%, 50%, 90% simulated contours).
3. **Greedy Wavefront Visual Fireline Heuristic *(Included in MVD)* & A\* Routing *(Optional Stretch)*:**
   - **MVD Visual Fireline Heuristic:** Evaluates unburned cuttable cells (`Grassland`, `Lantana`, `Acacia`, `Eucalyptus` — excluding `Shola`, `Water`, `Road` [existing break], and `Settlement` [non-cuttable]) on the **exterior boundary** of the `0.50` burn contour (`burn_probability[c] < 0.50` with at least one 8-neighbor `>= 0.50`), ranks them by `score(c) = burn_probability[c] * cell_priority[c] / cut_cost_min[c]` (`cell_priority ∈ [0.1, 1.0]`; `cut_cost_min ∈ {2,4,5,6} > 0`), and greedily marks top-scoring cells until cumulative `cut_cost_min <= B_cut` (`40 min`). **Explicitly a non-contiguous visualization heuristic**—not guaranteed to form a continuous barrier and **not** operational resource optimization.
   - **Optional Stretch Routing:** Positive-cost grid **A\*** UAV/scout routing, orographic `W_local`, and illustrative $T_{10}$ egress gating are deferred to Stretch after Hour 12. Neither output is evidence of real-world hectares saved, containment, or response safety.

### 3.3 Realistic 24-Hour Scope: Minimum Viable Demo (MVD) vs. Optional Stretch

> [!IMPORTANT]
> **Honest Assessment vs. Mission 01 Advertised Brief:** Mission 01 (*"The Fireline"*) advertises **Predictive AI**, **Physics-Based Simulation**, and **Resource Optimization**. While the revised 24-hour MVD includes a demo component for each area (*ONNX propensity pass*, *parallel CA spread*, and *greedy wavefront fireline heuristic*), **it demonstrates systems engineering and uncalibrated heuristic simulation—NOT validated predictive AI, calibrated fire physics, or operational optimization**:
> 1. **Predictive AI Gap:** Without a local Nilgiris ground-truth dataset, the ONNX pass demonstrates **runtime inference mechanics only**, not validated local prediction.
> 2. **Physics-Based Simulation Gap:** The `rayon` engine is an **uncalibrated heuristic CA**, not a calibrated physical fire-behavior model (Rothermel 1972 or coupled CFD).
> 3. **Resource Optimization Gap:** The greedy wavefront heuristic optimizes over uncalibrated heuristic spread outputs rather than validated fire physics.
>
> **Implication:** Do **not** claim the MVD satisfies calibrated or operational Mission 01 standards; present it strictly as a **demo-only simulation prototype**, and confirm at kickoff whether the organizer's actual datasets/rubric bridge these gaps.

Because building a full geospatial, ONNX, Monte Carlo, optimization, fog-sensing, and acoustic pipeline in 24 hours is high-risk, scope is strictly tiered:
- **Minimum Viable Demo (MVD — Must Ship by Hour 12):**
  1. Single pre-prepared `256 × 256` (`12.8 × 12.8 km`, EPSG:32643) Nilgiris sub-tile loaded offline (from SRTM 30 m + ESA WorldCover 10 m + OSM roads, with illustrative fuel sub-classes).
  2. One CPU ONNX pipeline pass (`ort`) producing **`onnx_propensity_score`** (labeled **"Demo ONNX Propensity Score — Uncalibrated"**).
  3. One `rayon` parallel **uncalibrated heuristic CA** spread simulation + **greedy wavefront firebreak heuristic** (`B_cut` budget) with interactive Canvas "God Mode", **1-click curated scenarios**, and a prominent **"DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR FIRE RESPONSE"** banner.
  4. Live Rust telemetry HUD displaying **actual measured** metrics (`rollouts/sec | inference ms | RAM MB`) on the demo machine.
- **Optional / Stretch Features (Only If MVD Passes Hour-12 Gate):**
  - Split-screen *"Do Nothing vs. AGNI-SHOLA"* comparison with **illustrative** *Hectares Saved*, *Firelines*, and *Routes* (plus illustrative $T_{10}$ egress margins for 3–4 person teams).
  - Hour-12 *"The Fog Descends"* elevation-band occlusion, **Heuristic Occupancy Belief Filter**, and non-directional `2.0–7.5 kHz` `rustfft` acoustic triggers.
  - Explainable cell inspector showing heuristic feature contributions.

### 3.4 Planning Scenario for Hour 12: "The Fog Descends" `[Unconfirmed — Pending Kickoff]`
*"The Fog Descends"* is a **planning scenario** `[Unconfirmed — Pending Kickoff]` based on Ooty's winter mist, mapping onto three modular `FogModeConfig` twist archetypes:

| Possible Hour 12 Twist `[Planning Scenario]` | How AGNI-SHOLA Adapts (<2 Hours Target) |
| :--- | :--- |
| **1. Sensor / Visibility Degradation** (fog obscuring optical/satellite feeds) | Enable **Fog / Elevation-Band Dropout Mode**: occlude optical observation inside `[z_fog_base_m, z_fog_top_m]` (plus `visibility_dropout` random masking above `z_fog_top_m`), update an **$O(N_{\text{cells}})$ Heuristic Occupancy Belief Filter** from clear cells + non-directional `2.0–7.5 kHz` acoustic triggers, and route scouts to high-entropy frontier cells. |
| **2. Sudden Microclimate Shift** (fog spikes humidity, drops temp, shifts katabatic winds) | Update weather forcing so fog raises surface fine-fuel moisture while grounding high-altitude optical UAVs, shifting optimizer priority toward **ground-crew fireline cuts**. |
| **3. Comms Blackout / Edge Autonomy** (central server unreachable) | Switch to **decentralized edge mode**: each simulated unit runs local A\* + optional `TacticalDelta` sync logs when connectivity resumes. |

*(If Hour 12 introduces a specific dataset or payload format, the `TerrainDataSource` / `SensorStream` traits allow plugging in a new CSV/JSON parser without rewriting `sim-engine` or `ui/`.)*

---

## 4. Plan B Pivot: Mission 02 — "Echoes of the Wild" (VANA-PULSE)

If Mission 02 (*Echoes of the Wild*) is assigned at kickoff, **VANA-PULSE** (`Offline Edge Acoustic Biodiversity Prototype`) is a **separate, conditional MVD**—not a quick or reliable drop-in pivot. Only the `axum` + `tokio` + `ort` + `rusqlite` server shell carries over; Mission 02 requires **its own** `16 kHz` mono audio pipeline, **separate** ONNX model (`YAMNet` `waveform` input), **separate** WAV dataset, and **different** UI overlays. *(Camera-trap `MobileNetV3` vision is deferred to Stretch; if organizer rules prohibit pre-caching `YAMNet` or `ESC-50`/`ESC-10` WAVs, fallback is a pure-Rust `rustfft` spectral-energy demo with no AudioSet class claims.)*

### Pretrained Models, Exact Class-List Verification & Licenses (Plan B)
Before claiming any detection in the UI or pitch, the team **must inspect the exact `class_map.csv` / `labels.txt` bundled with the downloaded ONNX artifact**:
- **Audio Classification — YAMNet (Google / TensorFlow Hub):** **Apache 2.0** (code) / **CC BY 4.0** (weights/docs), exported to ONNX via `tf2onnx`. Supports **521 AudioSet classes**, including `Bird`, `Bird vocalization, bird call, bird song`, `Chainsaw`, `Gunshot, gunfire`, `Fire`, `Crackling`, `Wind`, and `Rain`. **Does not** support fine-grained Indian endemic species (e.g., *Nilgiri Tahr*).
- **Avian + Non-Bird Bioacoustics — BirdNET:** **MIT** (Analyzer code); **v2.4 weights are `CC BY-NC-SA 4.0`** (non-commercial) while **v3.0+ weights are `Apache 2.0` + Acceptable Use Policy**. Supports bird species in its label file plus expanded non-bird classes only if present in the exact downloaded version's label map (**not** a general mammal classifier).
- **Camera-Trap Image Classification — MobileNetV3 (ImageNet-1K):** **Apache 2.0 / BSD-3-Clause** (ONNX Model Zoo / `torchvision` → ONNX). Supports 1,000 ImageNet classes (includes `Indian elephant`, `tiger`, `leopard`, `wild boar` — **not** *Nilgiri Tahr*). *(Ultralytics YOLOv8n is `AGPL-3.0` strong copyleft and is omitted.)*
- **Sample Audio Dataset — ESC-50 / ESC-10:** **ESC-50** full dataset is **`CC BY-NC`** (non-commercial); **ESC-10** subset is **`CC BY`**. Neither is public-domain; full attribution must be logged in `DISCLOSURES.md`.

### Architectural Differences (Not a Drop-In Swap)
| Component | Proposed Mission 01 (*The Fireline*) | Mission 02 Pivot (*Echoes of the Wild*) |
| :--- | :--- | :--- |
| **Shared Shell Only** | `axum` REST/WS server, `tokio`, `ort`, `rusqlite` | Reusable server/runtime shell only; requires **separate** Mission 02 routes, DTOs, and UI views |
| **ML & Preprocessing** | Tabular `[65536, 8]` ONNX propensity pass | **Separate MVD pipeline:** `16 kHz` mono PCM → `YAMNet` ONNX (`waveform: [N]`, internal log-Mel) + `rustfft` for UI spectrogram only (`MobileNetV3` = Stretch) |
| **Parallel Compute (`rayon`)** | Parallel Monte Carlo CA rollouts | Parallel audio windowing / Mel-Spectrogram extraction across pre-recorded node clips |
| **Map & Spatial Layer** | Illustrative burn-probability + fireline/route overlays | **Simulated Node Detection Map:** per-node verified-class detections + **non-directional circular node-radius alerts** *(no bearing or multi-node triangulation)* |
| **Hour 12 ("Fog Descends")** | Elevation-band fog + occupancy belief | **Simulated camera-trap occlusion:** camera confidence weights drop in fog, shifting fusion weights to **Acoustic Classification** |
