# Ooty Hacks 2026 — Rust & Applied AI System Architecture

**Proposed Project:** **AGNI-SHOLA** *(Proposed Mission 01: "The Fireline")* & **VANA-PULSE** *(Plan B: Mission 02 "Echoes of the Wild")*  
**Verified Local Toolchain (Windows `x86_64-pc-windows-gnu`):** `rustc 1.100.1`, `cargo 1.100.1`, `Node.js v24.19.0`, `Python 3.10.6`  
**Design Goal:** A self-contained, offline-first `--release` desktop bundle (`agni-shola.exe` + `onnxruntime.dll` + `assets/`) targeting CPU ONNX inference, parallel Monte Carlo CA simulation, and interactive Canvas rendering—immune to venue Wi-Fi dropouts. *(All throughput, latency, FPS, and RAM figures below are **unmeasured targets** until benchmarked on the demo laptop in Hour 18–20.)*

> [!WARNING]
> **Simulation Prototype Disclaimer:** This architecture describes a 24-hour hackathon simulation prototype. It is **not** a calibrated physical fire-behavior model and **not** operational firefighting software.

---

## 1. Architectural Principles (24-Hour Offline Hackathon)

1. **Self-Contained Offline Bundle (`rust-embed` + `rusqlite` `bundled` + `ort` `load-dynamic`):**
   - Compile the React/Vite static bundle (`ui/dist`) directly into the `axum` server binary via `rust-embed`, and compile SQLite statically via `rusqlite` (`features = ["bundled"]`)—eliminating Python virtualenvs, Docker containers, and external DB servers.
   - Because the active Windows Rust toolchain on the verified machine is `x86_64-pc-windows-gnu` (where `ort-sys@2.0.0-rc.15` has no prebuilt `download-binaries` artifact), `ort` is configured with `default-features = false, features = ["std", "ndarray", "load-dynamic"]`. Therefore, the offline deployment is a **bundle** containing `agni-shola.exe`, `onnxruntime.dll` (placed next to the `.exe`), and `assets/`—and per ONNX Runtime's Windows installation requirements, **Microsoft Visual C++ 2019 (or 2015–2022) Redistributable** (`vcruntime140.dll`, `msvcp140.dll`) must be installed on the demo laptop.
2. **Export in Python, Infer in Rust (`ort` + `ndarray`):**
   - Use `Python 3.10.6` *only* during pre-event prep or offline data conversion to export lightweight models to `.onnx`.
   - Run all runtime inference in Rust via `ort` on CPU (target `<5 ms` per batched grid pass for tabular/MLP models, unmeasured until Hour 18–20).
3. **Zero-Conflict Crate Boundaries:**
   - Split the Cargo workspace into 5 crates so 1–4 team members can work in parallel without merge conflicts.
4. **Trait-Based Hour-12 ("The Fog Descends") & Plan-B Pivot:**
   - `TerrainDataSource` / `SensorStream` and `SimulationEngine` sit behind Rust traits so Hour-12 twist adapters or a Mission 02 pivot plug in without rewriting `api-server` or `ui/`.

---

## 2. Cargo Workspace Layout (`crates/`)

```text
agni-shola/
├── Cargo.toml                  # Workspace root + exact pinned [workspace.dependencies]
├── Cargo.lock                  # Committed lockfile (required for `cargo fetch --locked`)
├── .cargo/
│   └── config.toml             # Offline vendoring: replace crates.io with ./vendor
├── vendor/                     # Pre-cached crates (`cargo vendor ./vendor`)
├── onnxruntime.dll             # Pre-cached Windows x64 ONNX Runtime DLL (for `load-dynamic`)
├── assets/
│   ├── models/                 # Pre-downloaded .onnx models
│   ├── datasets/               # Reprojected 256x256 (12.8x12.8 km, EPSG:32643) sub-tile + Plan B clips
│   └── scenarios/              # Curated JSON scenarios (Baseline, Critical, Fog-Mode)
├── crates/
│   ├── core-types/             # Shared structs, traits, JSON/WS DTOs, grid math
│   ├── ai-engine/              # `ort` ONNX session wrapper, feature prep, `rustfft` STFT
│   ├── sim-engine/             # `rayon` heuristic CA + A* dispatch + fog belief estimator
│   ├── data-store/             # `rusqlite` (bundled) event/telemetry persistence + grid loader
│   └── api-server/             # `axum` REST + WebSocket server + `rust-embed` static UI
├── ui/                         # React + Vite + TypeScript + HTML5 Canvas + package-lock.json
├── DISCLOSURES.md              # Log of all OSS crates, models, datasets, and licenses
└── README.md
```

### Crate Responsibilities
| Crate | Purpose | Key Dependencies |
| :--- | :--- | :--- |
| **`core-types`** | Zero-I/O domain types: `GridCell`, `WeatherState`, `FogModeConfig`, `WsTickFrame`, `TacticalDelta`, `SensorStream` trait. | `serde`, `serde_json`, `thiserror` |
| **`ai-engine`** | Loads `.onnx` models via `ort` (`load-dynamic`), builds `ndarray::Array2<f32>` feature tensors, runs batched CPU inference, and runs Plan B / Fog `rustfft` STFT. | `ort`, `ndarray`, `rayon`, `rustfft` |
| **`sim-engine`** | Runs `N = 128` parallel Monte Carlo explicit heuristic CA rollouts via `rayon` + `rand_xoshiro`, greedy wavefront firebreaks (MVD), A\* routing (Stretch), and fog belief filter. | `core-types`, `rayon`, `ndarray`, `rand`, `rand_xoshiro` |
| **`data-store`** | Loads the pre-baked `256×256` Nilgiris sub-tile from `assets/datasets/` and persists snapshots/alerts to local `rusqlite` (WAL mode). | `core-types`, `rusqlite` (`bundled`), `serde_json` |
| **`api-server`** | Binary entrypoint. Runs `tokio` simulation loop, serves `axum` REST + `/ws/stream` WebSocket, and embeds `ui/dist` via `rust-embed`. | `axum`, `tokio`, `tower-http`, `tracing`, `tracing-subscriber`, `rust-embed` |

---

## 3. Pinned Crate Choices & Rationale

| Layer | Pinned Crate | Rationale |
| :--- | :--- | :--- |
| **Web / WS** | `axum =0.8.9` + `tokio =1.54.2` + `tower-http =0.7.1` | Built-in WebSocket extractor (`axum::extract::ws`), CORS/static handling, clean async integration. |
| **Parallelism** | `rayon =1.12.0` | `par_iter()` distributes `N = 128` Monte Carlo CA rollouts across all CPU cores. |
| **ML Inference** | `ort =2.0.0-rc.15` (`load-dynamic`, `ndarray`) + `ndarray =0.17.2` | Runs `.onnx` models on CPU; `load-dynamic` avoids `ort-sys` `windows-gnu` prebuilt binary errors by loading `onnxruntime.dll` at runtime. |
| **Fast RNG** | `rand =0.10.5` + `rand_xoshiro =0.8.2` | Seeded per-thread PRNGs without lock contention. |
| **Persistence** | `rusqlite =0.44.0` (`bundled`) | Compiles C SQLite statically; zero external DB server required. |
| **Audio DSP** | `rustfft =6.4.1` | Pure-Rust FFT for Hour-12 acoustic crackle scoring and Mission 02 Mel-Spectrograms. |
| **Frontend UI** | React + Vite + TypeScript + HTML5 Canvas (`rust-embed =8.14.0`) | Interactive 2D heatmap, wind dial, and split-screen view. *(Solo-dev fallback: single embedded `index.html` Canvas, skipping Node.)* |

---

## 4. Coordinate Reference System, Terrain Sources, ONNX Contract & CA Equations

### 4.1 CRS, Terrain/Land-Cover Sources & Sub-Tile Extent
1. **Source Datasets (Exact):**
   - **Elevation:** NASA/USGS **SRTM 1-arc-second (~30 m) DEM** (WGS84, EPSG:4326).
   - **Base Land Cover:** **ESA WorldCover 10 m (2021)** (`Tree cover`, `Grassland`, `Shrubland`, `Built-up`, `Permanent water`). *Limitation:* ESA WorldCover does **not** distinguish *Shola* vs. *Eucalyptus* vs. *Acacia* vs. *Lantana*; therefore, those Nilgiris sub-classes in the `256 × 256` tile are **illustrative heuristic assignments** (e.g., valley-fold tree cover >1,800 m → `Shola`; road-buffer shrubland → `Lantana`) unless an official forest-type shapefile is provided at kickoff.
   - **Roads:** **OpenStreetMap** (`highway=*` vector lines rasterized to `Road` cells).
2. **Reprojection & Grid Extent:** All layers are reprojected to **UTM Zone 43N (EPSG:32643)** and resampled to `50 m × 50 m` cells (bilinear for elevation; nearest-neighbor for `FuelClass`). A single `256 × 256` grid (`65,536` cells) covers **`12.8 km × 12.8 km` (`163.84 km²`)**—targeting the Mudumalai–Moyar sub-tile (**`E: 672,200–685,000 m, N: 1,274,000–1,286,800 m`**, `~11.520°N–11.635°N, 76.580°E–76.697°E`), not the entire Nilgiris District (`~2,545 km²` per official district figures; `~2,452–2,545 km²` across district records `[15]`).
3. **Exact 8-Feature ONNX Artifact & Input Contract (`ai-engine`):**
   - **Artifact & Export:** `assets/models/toy_propensity_opset15.onnx` (**ONNX opset 15**, `ort =2.0.0-rc.15`), exported via `skl2onnx` from a `scikit-learn` `MLPRegressor(hidden_layer_sizes=(16,))` trained on synthetic/UCI-Portugal pipeline sanity-check data.
   - **Input Tensor `input: float32[65536, 8]`:** `[0] elevation_norm = clamp(elevation_m / 2600.0, 0.0, 1.0)` (`0–2600 m`), `[1] slope_norm = clamp(slope_rad / 1.0, 0.0, 1.0)`, `[2] aspect_cos = cos(aspect_rad)` (`[-1,1]`), `[3] fuel_flammability_code` (`Water=0.0, Road=0.0, Settlement=0.10, Shola=0.15, Grassland=0.75, Acacia=0.80, Eucalyptus=0.85, Lantana=0.90` — **arbitrary toy numeric encodings**, not learned physical flammability), `[4] ambient_temp_norm = clamp((temp_c - 5.0) / 35.0, 0.0, 1.0)` (`5–40 °C`), `[5] rel_humidity_norm = clamp(rel_humidity, 0.0, 1.0)` (distinct from fuel moisture), `[6] dist_road_norm = clamp(dist_road_m / 2000.0, 0.0, 1.0)`, `[7] dist_settlement_norm = clamp(dist_settlement_m / 2000.0, 0.0, 1.0)`.
   - **Output Tensor & Consumption:** `output: float32[65536, 1]` clamped to `[0.0, 1.0]` (`onnx_propensity_score`). Shape-and-finiteness smoke test at Hour 4–6: verify `input: float32[65536, 8]` produces `output: float32[65536, 1]` with all finite `f32 ∈ [0.0, 1.0]`. Consumed by `sim-engine` as an illustrative initial susceptibility prior and displayed as **"Demo ONNX Propensity Score (Uncalibrated Pipeline)"** (or **"Pure-Rust Fallback Propensity — ONNX Bypassed"** if bypassed). UCI Forest Fires (Cortez & Morais, 2007) **cannot** train or validate a Nilgiris risk model.

### 4.2 Explicit Simulation & Visual Fireline Loop (`sim-engine`)
Runs on `tokio::task::spawn_blocking` / `rayon` (target **10–20 sim ticks/sec**, UI target **60 FPS**; live HUD readings in Hour 9–11 are **provisional** until the formal Hour 18.5–20 benchmark). *Rust throughput proves engineering speed, **not** physical fire-model accuracy.*
1. **Explicit Slope-Wind-Moisture Heuristic CA (`rayon` — MVD Core):**
   - **State & Sampling Semantics:** Discrete time step `Δt = 1.0 min/tick`, `Δx = 50 m`, **8-connected Moore neighborhood `N_8(v)`**, cell states `{Unburned, Burning, Burned}` (a `Burning` cell burns for `1` tick then transitions to `Burned`), sampled with `rand_xoshiro::Xoshiro256PlusPlus`.
   - **Humidity-to-Moisture Mapping:** Atmospheric `rel_humidity ∈ [0, 1]` maps to **fine-fuel moisture `m_f ∈ [0.05, 0.40]`** via `m_f = clamp(0.05 + 0.35 * rel_humidity, 0.05, 0.40)` (moisture damping `η_m = exp(-3.0 * m_f)`).
   - **Per-Tick Base Probabilities (`p_base[FuelClass]`):** `Water=0.0, Road=0.02, Settlement=0.08, Shola=0.06, Grassland=0.45, Acacia=0.40, Eucalyptus=0.50, Lantana=0.55` (dimensionless per-tick probabilities).
   - **Pairwise & Combined Transition (`u → v`):** `P_spread(u→v) = clamp(p_base[v] * η_m * (0.5 + 0.5 * onnx_propensity[v]) * exp(0.8 * slope_uv) * (1.0 + 0.4 * (W_global·dir_uv / 30.0)), 0.0, 0.95)`, using **uniform `W_global` (`km/h`) in MVD** (`W_local(c)` is Stretch). Multiple burning neighbors combine via independent union: `P_total(v) = 1.0 - ∏_{u ∈ Burning ∩ N_8(v)} (1.0 - P_spread(u→v))`. *(Explicitly an uncalibrated heuristic CA, **not** a calibrated Rothermel 1972 model.)*
2. **Greedy Wavefront Visual Fireline Heuristic *(MVD Core)* & Stretch Optimizer:**
   - **MVD Visual Heuristic:** Evaluates unburned cuttable cells (`Grassland`, `Lantana`, `Acacia`, `Eucalyptus` — excluding `Shola`, `Water`, `Road` [already-existing low-fuel break], and `Settlement` [non-cuttable]) on the **exterior boundary** of the `0.50` contour (`burn_probability[c] < 0.50` AND `∃ n ∈ N_8(c): burn_probability[n] >= 0.50`). Ranks candidates by `score(c) = burn_probability[c] * cell_priority[c] / cut_cost_min[c]` where `cell_priority[c] ∈ [0.1, 1.0]` (`1.0` adjacent to `Settlement`/`Shola`, `0.4` elsewhere) and `cut_cost_min ∈ {2, 4, 5, 6}` `min` (strictly `> 0`, preventing division by zero), greedily marking cells until cumulative `cut_cost_min <= B_cut` (`40 min`). **Non-contiguous visualization heuristic**—not operational resource optimization.
   - **Optional Stretch:** Orographic `W_local(c)`, positive-cost **A\*** UAV/scout routing, and split-screen *"Do Nothing vs. AGNI-SHOLA"* deltas (**illustrative, uncalibrated** `hectares_saved` and `containment_pct`).

### 4.3 Planning Scenario: Hour 12 ("The Fog Descends") `[Unconfirmed]`
A single aligned runtime struct `FogModeConfig` toggles without restarting:
- `enabled: bool`, `visibility_dropout: f32` (`[0.0, 1.0]`, fraction of cells above `z_fog_top_m` randomly masked from optical UI updates per tick), `humidity_spike: f32` (`[0.0, 1.0]`, computing `rel_humidity_eff = clamp(rel_humidity + humidity_spike, 0.0, 1.0)` inside `[z_fog_base_m, z_fog_top_m]` before mapping to `m_f`), `comms_blackout: bool` (disables central auto-sync, queues simulated events into `TacticalDelta` buffer, and shows `"OFFLINE MESH"` badge), `z_fog_base_m: f32`, `z_fog_top_m: f32`, `acoustic_enabled: bool`.
- An $O(N_{\text{cells}})$ **Heuristic Occupancy Belief Filter** updates from clear cells, non-directional `rustfft` crackle triggers (`16 kHz` mono, `512`-point Hann-windowed FFT, `256`-sample hop, `59` complete frames [no edge padding] averaged per `0.975 s` window; `2.0–7.5 kHz` vs. `50–400 Hz`, `M = 3` of `N = 5` windows `>= 2.5`), and wind advection.

### 4.4 Plan B Pivot: Mission 02 ("Echoes of the Wild" — VANA-PULSE)
- **Separate Conditional MVD (Not a Drop-In Swap):** Only the `axum`/`tokio`/`ort`/`rusqlite` shell carries over. Mission 02 MVD scopes to **one** audio pipeline (`MobileNetV3` camera-trap vision = Stretch); if pre-caching models/WAVs is disallowed, fallback is a pure-Rust `rustfft` spectral-energy demo.
- **Exact `YAMNet` ONNX Contract & Clip Windowing:** `tf2onnx` export of `tfhub.dev/google/yamnet/1` accepting `16,000 Hz` mono `float32` PCM **`waveform: [num_samples]`** (`[-1.0, +1.0]`, internal 64-band log-Mel frontend) and outputting **`scores: float32[num_frames, 521]`** (`yamnet_class_map.csv`—**no** *Nilgiri Tahr* claims). Audio clips are segmented into **`0.975 s` (`15,600`-sample) windows** with a **`0.48 s` (`7,680`-sample) hop**; short WAVs (`< 15,600` samples) are **zero-padded to `15,600` samples**. Verify the actual ONNX export's input/output tensor names and shapes at Hour 4–6. `rustfft` is used for UI spectrogram display only.
- Renders **non-directional circular node-radius alerts** on the Canvas map (no bearing estimation or multi-node acoustic triangulation).

---

## 5. Offline-First Build & Verification Procedure

1. **Verified Cargo Lockfile & Vendoring Order (Tested on `rustc 1.100.1` `x86_64-pc-windows-gnu`):**
   - Create workspace `Cargo.toml` with the exact pins below and minimal `src/main.rs` stubs.
   - Run `cargo generate-lockfile` to create `Cargo.lock`, and **commit `Cargo.lock`**.
   - Run `cargo fetch --locked` and `cargo vendor ./vendor`, then write `.cargo/config.toml`:

     ```toml
     [source.crates-io]
     replace-with = "vendored-sources"

     [source.vendored-sources]
     directory = "vendor"
     ```
   - Run `cargo check --offline` and `cargo build --release --offline` to pre-populate `target/`.
2. **Verified Frontend Order (`ui/`):**
   - Run `npm install` while online to generate `package-lock.json` and populate `node_modules/` + the npm cache; **commit `package-lock.json`**.
   - Verify offline builds with `npm ci --offline` and `npm run build` with Wi-Fi disabled. Never use external CDN fonts or remote map tiles.

---

## 6. Aligned API & WebSocket Contracts (Freeze at Hour 1)

### REST Endpoints (`axum` on `127.0.0.1:8080`)
| Method & Path | Request Body | Response | Purpose |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | — | `{"status":"ok","mode":"fireline","offline":true,"sim_threads":8}` | Health & engine telemetry check |
| `GET /api/terrain` | — | `TerrainGridDto` (width, height, crs, elevation, fuel_type) | One-time sub-tile load on UI mount |
| `GET /api/scenarios` | — | `Vec<ScenarioMeta>` | List curated 1-click demo scenarios |
| `POST /api/scenario/{id}` | — | `200 OK` | Load Baseline / Critical / Fog-Mode |
| `POST /api/ignite` | `{"x": 120, "y": 85, "intensity": 0.9}` | `200 OK` | Judge "God Mode" click-to-ignite |
| `POST /api/env` | `{"wind_speed_kmh": 28.0, "wind_dir_deg": 45.0, "humidity": 0.25}` | `200 OK` | Live weather slider updates |
| `POST /api/fog` | `{"enabled": true, "visibility_dropout": 0.6, "humidity_spike": 0.25, "comms_blackout": false, "z_fog_base_m": 1600.0, "z_fog_top_m": 2100.0, "acoustic_enabled": true}` | `200 OK` | Toggle Hour-12 `FogModeConfig` |
| `POST /api/sync/merge` | `Vec<TacticalDelta>` | `200 OK` | **[Optional Stretch]** Merge comms-blackout sync deltas |

### WebSocket Stream (`GET /ws/stream`)
Server pushes `WsTickFrame` JSON at target `10–15 Hz` (with sparse coordinate arrays capped at `max_ws_cells = 1500` to bound JSON frame size under a `<48 KB` target):
```json
{
  "tick": 142,
  "telemetry": {
    "inference_ms": 0.0,
    "mc_rollouts_per_sec": 0.0,
    "memory_mb": 0.0,
    "fog_mode": false
  },
  "metrics": {
    "hectares_burned_protected": 14.2,
    "hectares_burned_uncontrolled": 89.5,
    "hectares_saved": 75.3,
    "containment_pct": 84.0
  },
  "burn_prob_sparse": [[120, 85, 0.95], [121, 85, 0.88]],
  "entropy_sparse": [[115, 90, 0.72]],
  "active_fires": [[120, 85], [121, 86]],
  "firebreaks": [[124, 80], [124, 81], [124, 82]],
  "agents": [
    {"id": "uav-1", "kind": "Drone", "x": 118, "y": 82, "status": "Dropping", "path": [[118,82],[120,84]]}
  ],
  "alerts": [
    {"level": "WARN", "msg": "Simulated upslope spread toward Shola Corridor B"}
  ]
}
```
*(Note: Sparse coordinate tuples `[[x, y, val], ...]` are used rather than run-length encoding; if active cells exceed `max_ws_cells`, the server downsamples or filters below threshold `0.05` to prevent WebSocket frame spikes.)*

---

## 7. Verified Cargo Pins & Offline Bundle Sizes

### 7.1 Exact Tested `Cargo.toml` Pins (`rustc 1.100.1`, `x86_64-pc-windows-gnu`)
```toml
[workspace.dependencies]
axum = { version = "=0.8.9", features = ["ws"] }
tokio = { version = "=1.54.2", features = ["full"] }
tower-http = { version = "=0.7.1", features = ["cors"] }
serde = { version = "=1.0.230", features = ["derive"] }
serde_json = "=1.0.157"
rayon = "=1.12.0"
ndarray = "=0.17.2"
ort = { version = "=2.0.0-rc.15", default-features = false, features = ["std", "ndarray", "load-dynamic"] }
rusqlite = { version = "=0.44.0", features = ["bundled"] }
rand = "=0.10.5"
rand_xoshiro = "=0.8.2"
rustfft = "=6.4.1"
rust-embed = "=8.14.0"
tracing = "=0.1.44"
tracing-subscriber = "=0.3.23"
thiserror = "=2.0.21"
```

### 7.2 Consistent Offline Bundle & Asset Size Breakdown
| Component | Status | Size / Estimate | License & Notes |
| :--- | :--- | :--- | :--- |
| **Rust `--release` binary (stub)** | **Measured (stub)** | `~1.17 MB` (`1,223,526` bytes) | Minimal pinned-deps `--release` stub; full app + `ui/dist` + bundled `rusqlite` will be larger |
| **Cargo `vendor/` source cache** | **Measured** | `~105.1 MB` (`110,255,376` bytes) | Build-time only (not shipped in runtime bundle) |
| **Windows `onnxruntime.dll` (`x64` CPU)** | **Target Estimate** | `~15–20 MB` | Shipped next to `.exe` for `ort` `load-dynamic` |
| **Mission 01 ONNX model + `256×256` sub-tile** | **Target Estimate** | `<15 MB` total | `12.8×12.8 km` EPSG:32643 grid + `<5 MB` `.onnx` |
| **Plan B models (`YAMNet` / `BirdNET` / `MobileNetV3`)** | **Target Estimate** | `~25–45 MB` | `YAMNet` (Apache 2.0/CC BY 4.0); `BirdNET` v3.0+ (Apache 2.0+AUP) or v2.4 (`CC BY-NC-SA 4.0`); `MobileNetV3` (Apache 2.0/BSD-3) |
| **Plan B sample audio/images (`ESC-50`/`ESC-10`)** | **Target Estimate** | `~30–50 MB` | **ESC-50 is `CC BY-NC`**; **ESC-10 is `CC BY`** (not public-domain) |
| **Frontend `ui/node_modules` (build-time only)** | **Target Estimate** | `~80–120 MB` | Build-time only; compiled `ui/dist` is `<1 MB` embedded in `.exe` |
