# Ooty Hacks 2026 — Competitive Landscape Analysis & Differentiation

**Scope:** Competitive analysis (R1), Nilgiris ecological grounding, and mechanism-level differentiation (R2) for **AGNI-SHOLA** *(proposed concept for Mission 01: "The Fireline")*, aligned with [`00-README-MASTER-PLAN.md`](./00-README-MASTER-PLAN.md), [`01-mission-strategy.md`](./01-mission-strategy.md), [`02-rust-architecture.md`](./02-rust-architecture.md), and [`03-24h-execution-plan.md`](./03-24h-execution-plan.md).

> [!WARNING]
> **Simulation Prototype Disclaimer:** All mathematical mechanisms, heuristic parameters, and safety-margin calculations below are **illustrative hackathon simulation concepts**. They are **not** calibrated against field fire-behavior data and **must not** be used for operational firefighting or life-safety decisions.

---

## Executive Verdict

1. **Does an exact equivalent to AGNI-SHOLA exist?** **Partially—in fragmented research and commercial pieces, notably one Rust-core RL project (`RoblabWh/ROSHAN`).**
   - `RoblabWh/ROSHAN` pairs a pure-Rust Rothermel-style CA core with PyTorch multi-UAV suppression; `MadeInShineA/forest-fire-simulation` pairs a Scala simulation backend with a Rust (`Bevy`/`egui`) 3D frontend; `Cell2Fire` + Murray et al. (2024) couple parallel CA spread with RL-based firebreak placement; `WindNinja` computes diagnostic terrain slope winds; and commercially, **Pano AI + Technosylva + Rain** chain optical detection, predictive spread, and aerial dispatch.
   - **What is distinct here (Target):** Packaging a CPU ONNX propensity layer (`ort`), an uncalibrated Slope-Wind-Moisture CA (`rayon`), a visual fireline heuristic, and optional stretch ecological/egress/fog heuristics into a **self-contained offline desktop bundle** (`agni-shola.exe` + `onnxruntime.dll` + `assets/`) without Python/PyTorch/cloud runtime dependencies.
2. **Strategic Consequence:** Pitching *"Rust + CA + Monte Carlo + A\* drone routing + Kalman fog toggle"* risks blending into existing research (`ROSHAN`, `Cell2Fire`) or Devpost patterns.
3. **How AGNI-SHOLA Differentiates (Demo Scope Honesty):** Focus the engineering and demo narrative on **four Nilgiris-region terrain backdrop + illustrative fuel-class mechanisms (plus one optional stretch sync log)** inside the workspace, with all performance numbers reported as **targets** until benchmarked in Hour 18.5–20. Note plainly that the 24-hour MVD demonstrates **offline systems engineering and interactive heuristic simulation**, and does **not** by itself satisfy validated predictive AI, calibrated fire physics, or operational resource optimization without local ground-truth data and stretch modules.

---

## 1. Competitive Landscape Analysis (R1)

*(Sourced facts are cited in Section 7; architectural limitations in Nilgiris fog/offline contexts are marked as **inference** where not explicitly published by the vendor.)*

### 1.1 Open-Source & Rust/Hybrid Wildfire Simulators

| Project / Tool | Sourced Stack & Core Mechanism | Comparison to AGNI-SHOLA | Observed Gap / Scope Difference |
| :--- | :--- | :--- | :--- |
| **`RoblabWh/ROSHAN`** *(GitHub) [12]* | Pure-Rust simulation core (`--fire-model rothermel`) + PyTorch multi-UAV RL + viewer; models UAVs, ground stations, and retardant drops. | **Closest overlap on Rust + CA + UAVs.** Shows Rust CA + UAVs is not novel alone. | Requires Python/PyTorch runtime (not a self-contained `ort` desktop bundle); no tactical firebreak-cutting heuristic, no crew-egress time gate, no fog occlusion model. `[Sourced: 12]` |
| **`MadeInShineA/forest-fire-simulation`** *(GitHub) [12]* | Scala simulation backend (NDJSON step streaming) + Rust (`Bevy`/`egui`) 3D frontend. | Overlaps on probabilistic CA + Rust UI. | Multi-runtime Scala+Rust stack; focused on visualization/experimentation rather than ONNX scoring, firebreak optimization, or fog dropout. `[Sourced: 12]` |
| **`Cell2Fire`** *(C++ / Python)* + **Murray et al. (2024)** *[12]* | Parallel elliptical CA (Canadian FBP) + Monte Carlo burn probability; Murray et al. couple Cell2Fire with CNN/DQN for firebreak placement (`40×40` grids). | Overlaps on parallel CA Monte Carlo + firebreak placement. | Firebreaks are static pre-processed raster masks; workstation C++/Python setup without live UAV routing, egress-time gating, or fog occlusion. `[Sourced: 12]` |
| **`ELMFIRE`** *(EPLv2; Fortran/Pyrecast) [12]* | Rothermel/CFFDRS + Eulerian level-set front tracking + Monte Carlo ensembles + Potential Control Location (PCL) + spotting. | Overlaps on physics-based spread + Monte Carlo + control-line evaluation. | Workstation/cluster oriented; sub-grid barrier bleed occurs when lines are narrower than raster cells; no live edge UI or fog acoustic assimilation. `[Sourced: 12]` |
| **`WindNinja`** *(USDA Forest Service) [12]* | C++ diagnostic terrain wind model simulating orographic deflection and diurnal slope winds on laptops. | Models terrain-wind effects absent from uniform-wind CAs. | External pre-processor generating wind rasters for `FARSITE`/`FlamMap`, not an inline tensor coupled to live interactive CA rollouts. `[Sourced: 12]` |
| **BurnP3+** *(CFS/SyncroSim)* & **CSIRO Spark** *[12]* | **BurnP3+:** Monte Carlo wrapper around Prometheus/Cell2Fire. **Spark Operational:** GPU-accelerated real-time ensemble projection. | Overlaps on burn-probability contours (`10%/50%/90%`). | BurnP3+ targets strategic multi-year planning; Spark projects spread operationally without offline fog-acoustic edge assimilation. `[Sourced: 12]` |
| **FlamMap / FARSITE / WRF-SFIRE / QUIC-Fire** *[12]* | Huygens ellipse (`FARSITE`), coupled 2-way NWP (`WRF-SFIRE`), 3D stand-level `QUIC-Fire`. | Covers desktop planning and coupled research physics. | `WRF-SFIRE` requires HPC clusters; `QUIC-Fire` targets meter-scale prescribed burns; desktop tools lack closed-loop autonomous dispatch. `[Sourced: 12]` |

### 1.2 Commercial, Government & Indian Systems

| Platform / Initiative | Sourced Core Mechanism | Comparison to AGNI-SHOLA | Nilgiris / Hour-12 Context *(Facts vs. Inference)* |
| :--- | :--- | :--- | :--- |
| **Pano AI + Technosylva + Rain** *[13]* | **Pano AI:** 360° mountaintop optical/low-light cameras + cloud AI smoke detection. **Technosylva:** cloud predictive spread. **Rain:** aerial suppression integration. | Commercial detect → predict → dispatch pipeline. | **Sourced `[13]`:** Relies on camera vision and cloud/partner integrations. **Inference:** Optical line-of-sight is degraded by dense mountain fog, and cellular/backhaul dead zones limit cloud-tethered workflows. |
| **OroraTech & FireSat** *(Earth Fire Alliance) [13]* | **OroraTech:** TIR CubeSat constellation + cloud API. **FireSat:** planned high-cadence thermal constellation. | Global spaceborne thermal detection. | **Sourced `[13]`:** Spaceborne thermal-infrared sensing. **Inference:** Dense cloud/orographic fog attenuates spaceborne IR, and ground/cloud backhaul is required; no local crew-egress routing. |
| **Dryad Silvanet & Vibrant Planet Land Tender** *[13]* | **Dryad:** solar tree-mounted gas-sensing (`H2/CO/VOC`) LoRaWAN mesh. **Land Tender:** cloud planning + RROI fuel treatment. | Dryad targets early smoldering detection; Land Tender targets multi-month fuel ROI. | **Sourced `[13]`:** Dryad detects smoldering ignition; Land Tender is a cloud planning SaaS. Neither provides offline real-time spread + tactical dispatch. |
| **NASA ACERO** *[13]* | Portable airspace management (PAMS) for uncrewed firefighting in low-visibility/smoke. | Validates low-visibility uncrewed operations. | **Sourced `[13]`:** Focuses on airspace deconfliction and situational awareness rather than CA firebreak optimization. |
| **FSI FAST 3.0 / Van Agni & ISRO Bhuvan** *(India) [13]* | Near-real-time SNPP-VIIRS (`~375 m`) and MODIS (`~1 km`) hotspot alerts down to beat level + Large Forest Fire tracking. | Official Indian operational baseline. | **Sourced `[13]`:** `~375 m` VIIRS / `~1 km` MODIS pixel resolution and satellite overpass cadence. **Inference:** Small incipient fires below pixel/cloud thresholds are missed until escalation; no predictive spread or tactical dispatch. |

### 1.3 Academic Literature & Saturated Hackathon Patterns

- **Partial Observability & Acoustic Sensing Literature:**
  - *Julian & Kochenderfer (2019)*: Belief-map tracking and autonomous aircraft guidance over noisy wildfire imagery.
  - *Shobeiry et al. (2021)* & *Lin, Liu & Wotton (2019)*: POMDP and Kalman/EnKF belief propagation for UAV wildfire tracking.
  - *Huang, Downey & Bakos (2022)* & *Zhang et al. (2019)*: Edge ML acoustic wildfire classification (surface crackling and sound-spectrum analysis) on embedded/IoT nodes unaffected by visual smoke/fog.
  - *Butler (2014)*: Wildland firefighter safety zones and Margin-of-Safety principles (safe separation distance, travel/work time vs. fire arrival time).
- **Hackathon Pattern Warning:** *"Click map → generic CA spread → weather sliders → drone icon"* is a common Devpost pattern. Even in Rust, generic CA + A\* risks reading as incremental unless **Nilgiris ecology, elevation-band fog physics, and egress-time gating** are central.

---

## 2. Mapped Structural Gaps (Nilgiris + Hour-12 Context)

1. **Ecological Inversion (*Shola* Preservation vs. *Lantana* Cycle):**
   - Joshi, Ratnam, & Sankaran (2020) demonstrated that **winter frost** in open Nilgiris grasslands kills frost-intolerant *Shola* tree seedlings, maintaining the sharp Shola–grassland boundary, whereas frost-tolerant exotics (*Acacia mearnsii*, *Eucalyptus*) can invade grasslands. Mature closed-canopy Shola patches retain higher moisture in sheltered valleys, retarding low-intensity surface fires (though young Shola trees are **not** intrinsically fire-resistant). Conversely, invasive *Lantana camara* suppresses Shola regeneration (Najar, Puyravaud, & Davidar, 2019) and participates in a fire–*Lantana* feedback cycle (Hiremath & Sundaram, 2005). Generic optimizers that minimize raw area burned miss this ecological distinction.
2. **Orographic Winds & Sub-Grid Barrier Permeability:**
   - Steep Western Ghats slopes (>1,800 m) and canyons induce daytime upslope (anabatic) and nighttime downslope (katabatic) winds. Furthermore, on a `50 m × 50 m` raster grid, a narrow `6–9 m` (`20–30 ft`) hand-cut fireline is `>5×` narrower than one cell—so the CA must model **sub-grid permeability** and **ember-jump breaches** rather than treating every barrier as an impassable wall.
3. **Altitude-Coupled Fog Occlusion (Hour-12: *"The Fog Descends"*):**
   - Uniform random cell masking (`dropout_ratio`) ignores orographic fog geometry: mountain fog typically forms in **elevation bands** ($z \in [z_{\text{fog\_base}}, z_{\text{fog\_top}}]$), dampening fine-grass moisture and occluding optical cameras while leaving ridge tops above $z_{\text{fog\_top}}$ visible and ground acoustic nodes operational.
4. **Illustrative Egress-Time Gating:**
   - Inspired by Butler (2014), cutting firelines in fog is hazardous if fire arrives before crews finish and egress. Adding a stochastic arrival-time quantile ($T_{10}$) vs. simulated egress-time gate illustrates this constraint inside the optimizer (strictly as a **simulation heuristic**, not operational safety verification).

---

## 3. Differentiation Proposals (R2)

### Proposal 1: Shola-Shield & Lantana-Trap Objective (+ Winter Frost-Cure)

- **Schema Extension (`core-types`):** Add `Acacia` to `FuelClass`, `corridor_priority: f32`, and a precomputed 8-neighbor `lantana_adjacent: bool` flag on `GridCell`. Keep `ignition_risk.onnx` at `[65536, 8]` and apply a heuristic **Frost-Cure Modifier** (`1.35` when `elevation_m > 1800.0 && fuel == Grassland`) in `sim-engine`.
- **Per-Rollout Shola Moisture State (`sim-engine` — Optional Stretch):** Each `rayon` rollout tracks a fixed-point `m_shola: Vec<u16>` (`65,536 × 2 B = 128 KB`), initialized to `1000` (representing `1.000` normalized canopy moisture). Each tick (`Δt = 1.0 min`), burning neighbors deplete it via `delta = round(k_rad * I_adj * dt * 1000.0).clamp(0.0, 1000.0) as u16` and `m_shola[c] = m_shola[c].saturating_sub(delta)` (zero underflow). **Connection to CA:** while `m_shola[c] > 0` and `I_adj < I_crit`, `P_spread(u → c)` is damped by `0.15×`; once `m_shola[c] == 0`, `P_spread` reverts to full `p_base[Shola]`.
- **Dimensionless Dual-Objective Fireline Cost with Hard No-Cut Filter *(Optional Stretch Optimizer)*:** Skip `Shola` and `Water` cells during candidate generation (`if matches!(cell.fuel_type, FuelClass::Shola | FuelClass::Water) { continue; }`). Score candidate barrier sets $S$ using normalized, dimensionless terms:
  $$J(S) = E\big[\text{ValueSaved}_{\text{norm}}(S) - \gamma_{\text{regen}} \cdot \text{LantanaFrac}(S)\big] - \lambda_{\text{cut}} \cdot \frac{\sum_{c \in S} \text{CutCost}(c)}{B_{\text{cut}}}$$
  - **Variables & Units:** $\text{ValueSaved}_{\text{norm}}(S) \in [0, 1]$ = normalized expected ecological + settlement priority saved (dimensionless); $\text{LantanaFrac}(S) \in [0, 1]$ = fraction of burned cells adjacent to *Lantana* (dimensionless); $\gamma_{\text{regen}}, \lambda_{\text{cut}}$ = dimensionless trade-off weights; $\text{CutCost}(c)$ = simulated crew-minutes to cut cell $c$ (`min`), normalized by total budget $B_{\text{cut}}$ (`min`), making every term dimensionless.
- **Feasibility:** **MVD (CA fuel rules + greedy wavefront budget `B_cut` ~2.5 hrs in Hour 6.5–9); Dual-Objective Optimizer = Optional Stretch (Hour 13–16)**.

---

### Proposal 2: Guarded Orographic Wind-Tunneling & Capped Ember Spotting

- **Flat-Safe, Bounded Orographic Wind (`sim-engine` startup):** From `elevation_m` gradient $\nabla z(c)$ (`m / m`, dimensionless across `50 m` cell spacing), define bounded slope weight $s(c) = \min(1.0, \|\nabla z(c)\| / g_{\text{ref}})$ with $g_{\text{ref}} = 0.6$ (`m/m`, $\approx 31^\circ$) and $\epsilon$-guarded unit upslope normal:
  $$\hat{\mathbf{n}}(c) = \begin{cases} \nabla z(c) / \|\nabla z(c)\| & \text{if } \|\nabla z(c)\| > 10^{-4} \\ \mathbf{0} & \text{otherwise} \end{cases}$$
  Compute local wind $\mathbf{W}_{\text{local}}(c)$ (`km/h`) whenever weather/fog changes:
  $$\mathbf{W}_{\text{local}}(c) = \mathbf{W}_{\text{global}} - \alpha_{\text{deflect}}\, s(c)\, (\mathbf{W}_{\text{global}} \cdot \hat{\mathbf{n}}(c))\,\hat{\mathbf{n}}(c) + \beta_{\text{thermal}}(t, \text{fog})\, s(c)\, \hat{\mathbf{n}}(c)$$
  - **Variables & Units:** $\mathbf{W}_{\text{global}}, \mathbf{W}_{\text{local}}(c)$ in `km/h`; $\alpha_{\text{deflect}} \in [0, 0.6]$ (dimensionless deflection factor, avoiding windward stagnation); $\beta_{\text{thermal}} \in [-10, +10]\text{ km/h}$ (`> 0` daytime anabatic upslope, `< 0` nighttime/fog katabatic downslope).
- **Bounded Ballistic Ember Spotting:** When crown-fuel cells (`Eucalyptus`, `Acacia`, `Lantana`) burn intensely and $\|\mathbf{W}_{\text{local}}(c)\| > w_{\min}$ (`8 km/h`), sample $k \in \{0,1,2\}$ embers along $\mathbf{W}_{\text{local}}(c)$ with jump distance clamped to `max_spot_cells = 10` (`500 m` at `50 m/cell`). All heuristic coefficients (`alpha_deflect`, `beta_thermal`, spotting scale) are **uncalibrated demonstration parameters** logged in `DISCLOSURES.md`.
- **Feasibility:** **Optional Stretch (Hour 13–16)** — MVD uses uniform `W_global`.

---

### Proposal 3: Elevation-Band Fog Physics + Non-Directional `rustfft` Crackle Trigger & Heuristic Belief Filter (Hour-12)

- **Aligned `FogModeConfig` (`core-types` & `POST /api/fog`):** Uses `z_fog_base_m` (`m` ASL), `z_fog_top_m` (`m` ASL), `visibility_dropout` (`[0.0, 1.0]`), `humidity_spike` (`[0.0, 1.0]`), `comms_blackout: bool`, and `acoustic_enabled: bool` (matching `02-rust-architecture.md`). Cells with $z(c) \in [z_{\text{fog\_base}}, z_{\text{fog\_top}}]$ are optically occluded and apply `rel_humidity_eff = clamp(rel_humidity + humidity_spike, 0.0, 1.0)` before mapping into `fine_fuel_moisture`.
- **Honest Non-Directional `rustfft` Acoustic Trigger (`ai-engine`):** Uses attributed **ESC-50 `crackling_fire.wav` (`CC BY-NC`)** / **ESC-10 (`CC BY`)** + wind/rain clips resampled to **`16 kHz` mono** (Nyquist limit **`8 kHz`**). Simulated nodes run a **`512`-point Hann-windowed `rustfft`** (`32 ms` frame, `256`-sample / `16 ms` hop, `50%` overlap → `59` complete frames [no edge padding] averaged per `0.975 s` window) computing `E(2.0–7.5 kHz) / E(50–400 Hz)` with **`M = 3` of `N = 5` consecutive `0.975 s` windows** exceeding `crackle_ratio >= 2.5`, emitting **non-directional circular node-radius triggers** (`AcousticTrigger { node_id, radius_m, crackle_ratio }`) — **no** `bearing_rad`, directional cone, or multi-node triangulation. `crackle_ratio` is an **uncalibrated demo trigger** with no measured FP/FN rates against rain, wind, or wildlife.
- **$O(N_{\text{cells}})$ Heuristic Occupancy Belief Filter (`sim-engine`):** Maintains `p_fire[65536]: f32` and `entropy[65536]: f32` updated via illustrative heuristic weights (clear-cell observations above `z_fog_top`, circular acoustic-node priors inside the fog band, and wind advection)—explicitly a **heuristic belief visualization**, not a formally calibrated Bayesian sensor-likelihood estimator.
- **Decoupled VoI Target Selection + Positive-Cost A\*:** Selects scout target $c^*$ via:
  $$c^* = \arg\max_{c \in \text{FogFrontier}} \Big(\hat{H}(p_{\text{fire}}(c)) \cdot \big(1 + w_{\text{threat}} \cdot \widehat{\text{ValueAtRisk}}(c)\big)\Big)$$
  - **Variables & Units:** $\hat{H}(p_{\text{fire}}(c)) \in [0,1]$ = normalized binary Shannon entropy (dimensionless); $w_{\text{threat}} \ge 0$ = threat weight (dimensionless); $\widehat{\text{ValueAtRisk}}(c) \in [0,1]$ = normalized cell priority. Routes scouts with strictly positive-cost A\* (`step_cost = dist_m + w_risk * Hazard(v)` in meters-equivalent).
- **Feasibility:** **Hour-12 Twist Target (~3 hours in Hour 12–15)**.

---

### Proposal 4: Illustrative Butler-Inspired Egress Gate ($T_{10}$) & Amortized Tournament

> [!WARNING]
> **No Guaranteed Safe Anchors:** `Water`, `Road`, and `Shola` cells are used here strictly as **illustrative low-fuel simulation anchor classes** for heuristic routing—**never** as guaranteed real-world crew safety zones. All outputs (e.g., `+14 min` illustrative margin) are **unvalidated simulation figures**.

- **Sparse Active-Frontier Queues & $T_{10}$ Quantile:** Rollouts iterate over active burning frontier indices (`Vec<u32>`). Across `128` rollouts, a fixed-size running min-array of length $k = \lceil 0.10 \cdot 128 \rceil = 13$ `u16` ticks tracks the 10th-percentile arrival time $T_{10}(c)$ (`ticks`, converted to **minutes** via $\Delta t_{\text{tick}}$).
- **Multi-Source Dijkstra `T_egress` Field:** One multi-source Dijkstra from illustrative anchor cells (`{Water, Road, Shola}`) produces `T_egress[65536]` in **minutes** whenever anchors/cuts update. Candidate segment $S$ passes the illustrative egress gate iff:
  $$T_{\text{approach}}(g \to S) + T_{\text{cut}}(S) + \max_{c \in S} T_{\text{egress}}(c) \le \min_{c \in S} T_{10}(c) - \Delta_{\text{margin}}$$
  - **Variables & Units:** $T_{\text{approach}}(g \to S)$ = simulated crew travel time to segment $S$ (`min`); $T_{\text{cut}}(S)$ = simulated fireline cutting time (`min`); $T_{\text{egress}}(c)$ = simulated travel time from cell $c$ to nearest anchor (`min`); $T_{10}(c)$ = 10th-percentile simulated fire arrival time (`min`); $\Delta_{\text{margin}}$ = illustrative safety buffer (`min`, e.g., `5 min`).
- **Amortized 3-Doctrine Tournament:** Runs 3 strategies (*Direct Flank*, *Shola-Anchored Setback*, *Fog-Safe Ridge Cut*, `3 × 64` rollouts) **only on planner recompute** (every `10` ticks or on user input), reporting illustrative *Worst-Case Regret* alongside *Hectares Saved (Simulated)*.
- **Feasibility:** **Optional Stretch (Hour 13–16, 3–4 person teams only)**; cut for 1–2 person MVD, and skip 3-doctrine tournament unless ahead of schedule.

---

### Proposal 5: Auditable `TacticalDelta` Sync Log *(Optional Stretch / Comms-Blackout)*

- **Mechanism:** `<512-byte` `TacticalDelta { sim_tick: u32, lamport_ts: u64, node_id: u16, action: TacticalAction }` stored in `rusqlite` and exchanged via optional `POST /api/sync/merge`. Logs are sorted by `(sim_tick, lamport_ts, node_id)` and replayed from `tick = 0` using a shared `base_seed`.
- **Determinism Qualification:** Guaranteed only as a **single-machine / same-binary deterministic target** (cross-platform bit-identical floating-point replay across heterogeneous CPUs/OSes is **not** claimed due to IEEE-754 FMA and `libm` differences).
- **Feasibility:** **Optional Stretch (Hour 13–15)** — build only if Hour 12 introduces comms blackout or a 4-person team is ahead of schedule.

---

## 4. Baseline-to-Innovation Delta, Realistic 24h Scope & Team-Size Cutline

| Innovation | Tier | Workspace Crates Touched | Solo / 2-Dev Team | 3–4 Dev Team | Schedule Slot |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Shola-Shield / Lantana-Trap + Greedy Wavefront (`B_cut`)** | **MVD** *(Full Dual-Obj = Stretch)* | `core-types`, `sim-engine` | **CA Fuel Rules + Greedy Wavefront in MVD** (~2.5 hrs) | **CA Fuel Rules + Greedy Wavefront in MVD** (~2.5 hrs) | Hour 6.5–9 (MVD) / Hour 13–16 (Stretch) |
| **2. Guarded Wind-Tunnel (`W_local`) + Capped Spotting** | **Optional Stretch** | `sim-engine` | **Cut for MVD** (MVD uses uniform `W_global`) | **Optional Stretch** (Hour 13–16) | Hour 13–16 |
| **3. Elevation Fog + `rustfft` + VoI A\*** | **Hour-12 / Stretch** | `core-types`, `ai-engine`, `sim-engine`, `api-server`, `ui` | **Hour-12 Core** (elevation fog + belief + VoI) | **Hour-12 Core** (`rustfft` + belief + VoI, incl. 1h recovery) | Hour 12–17 |
| **4. Illustrative $T_{10}$ Egress Gate + Tournament** | **Optional Stretch** | `sim-engine`, `ui` | **Cut for MVD** (add only after Hour 12 if stable) | **Optional Stretch** (illustrative gate only; skip tournament unless ahead) | Hour 13–16 |
| **5. `TacticalDelta` Sync Log** | **Optional Stretch** | `core-types`, `data-store`, `api-server` | **Cut** | **Optional Stretch** (~2 hrs) | Hour 13–16 |

---

## 5. Pitch Positioning (Avoiding Saturated Traps)

1. **Avoid:** *"We built a fast wildfire simulator in Rust."* (Rust is just the implementation language—not the point of the project.)
2. **Lead with:** *"Remote Nilgiris ranges face intermittent connectivity, steep terrain, and dense winter fog. AGNI-SHOLA is an offline-first simulation prototype—explicitly uncalibrated and not for operational firefighting—that uses illustrative fuel classes (Shola, Grassland, Lantana) on a Nilgiris-region terrain backdrop with slope-wind-moisture spread and budget-constrained visual fireline placement; under fog occlusion, it combines elevation-band visibility loss with a heuristic occupancy belief filter and acoustic crackle triggers to guide scout routing."*
3. **Demo Beats (Illustrative Simulation):**
   - **Beat 1:** Show a narrow naive line breached by capped ember spotting in "Do Nothing / Naive", while AGNI-SHOLA places an illustrative setback line anchored near a Shola patch (displaying *illustrative* egress margin and Lantana-risk avoided).
   - **Beat 2:** Toggle Fog Mode → valley inside `[z_fog_base_m, z_fog_top_m]` occludes, occupancy entropy rises, a simulated acoustic crackle alert triggers, and a VoI-routed scout updates the belief grid.

---

## 6. Disclosures Note
All crates, pinned versions, pretrained models, datasets (including `ESC-50` `CC BY-NC` / `ESC-10` `CC BY`), and uncalibrated heuristic parameters (`alpha_deflect`, `beta_thermal`, spotting scale, frost-cure factor) must be logged in `DISCLOSURES.md` during Hour 18–20.

---

## 7. Bibliography & Source Links

1. **Ooty Hacks Event Page (Unstop / HackHere):** *Ooty Hacks — The Summit Expedition*, Unstop, [https://unstop.com/hackathons/ooty-hacks-hackhere-1768100](https://unstop.com/hackathons/ooty-hacks-hackhere-1768100) and HackHere, [https://hackhere.in](https://hackhere.in).
2. **Rothermel, R. C. (1972):** *A mathematical model for predicting fire spread in wildland fuels*, USDA Forest Service Research Paper INT-115, [https://www.fs.usda.gov/rm/pubs_int/int_rp115.pdf](https://www.fs.usda.gov/rm/pubs_int/int_rp115.pdf).
3. **Butler, B. W. (2014):** *Wildland firefighter safety zones: A review of past science and summary of future needs*, International Journal of Wildland Fire, 23(3), 295–308, [https://www.fs.usda.gov/research/treesearch/46461](https://www.fs.usda.gov/research/treesearch/46461).
4. **Joshi, A. A., Ratnam, J., & Sankaran, M. (2020):** *Frost maintains forests and grasslands as alternate states in a montane tropical forest–grassland mosaic; but alien tree invasion and warming can disrupt this balance*, Journal of Ecology, DOI: [10.1111/1365-2745.13239](https://doi.org/10.1111/1365-2745.13239) (summary via Mongabay India: [https://india.mongabay.com/2020/02/frost-keeps-nilgiri-grasslands-and-shola-forests-in-check/](https://india.mongabay.com/2020/02/frost-keeps-nilgiri-grasslands-and-shola-forests-in-check/)).
5. **Hiremath, A. J., & Sundaram, B. (2005):** *The fire–Lantana cycle hypothesis in Indian forests*, Conservation and Society, 3(1), 26–42, [https://www.conservationandsociety.org/](https://www.conservationandsociety.org/).
6. **Najar, M. U. I., Puyravaud, J.-P., & Davidar, P. (2019):** *Shola tree regeneration is lower under Lantana camara L. thickets in the upper Nilgiris plateau, India*, Journal of Threatened Taxa, 11(12), 14562–14568, DOI: [10.11609/jott.4918.11.12.14562-14568](https://doi.org/10.11609/jott.4918.11.12.14562-14568).
7. **Cortez, P., & Morais, A. (2007):** *A Data Mining Approach to Predict Forest Fires using Meteorological Data*, EPIA 2007; UCI Forest Fires Dataset, [https://archive.ics.uci.edu/dataset/162/forest+fires](https://archive.ics.uci.edu/dataset/162/forest+fires).
8. **Huang, H.-T., Downey, A. R. J., & Bakos, J. D. (2022):** *Audio-Based Wildfire Detection on Embedded Systems*, MDPI Electronics, 11(9), 1417, [https://www.mdpi.com/2079-9292/11/9/1417](https://www.mdpi.com/2079-9292/11/9/1417).
9. **Zhang, S., et al. (2019):** *Wildfire Detection Using Sound Spectrum Analysis Based on the Internet of Things*, MDPI Sensors, 19(23), 5093, [https://www.mdpi.com/1424-8220/19/23/5093](https://www.mdpi.com/1424-8220/19/23/5093).
10. **Julian, K. D., & Kochenderfer, M. J. (2019):** *Distributed Wildfire Surveillance with Autonomous Aircraft Using Deep Reinforcement Learning*, AIAA Journal of Guidance, Control, and Dynamics, 42(8), 1768–1778, DOI: [10.2514/1.G004106](https://doi.org/10.2514/1.G004106).
11. **Shobeiry, P., Xin, M., Hu, X., & Chao, H. (2021) & Lin, Z., Liu, H. H. T., & Wotton, M. (2019):** *UAV Path Planning for Wildfire Tracking Using Partially Observable Markov Decision Process* (AIAA Scitech 2021 Forum, DOI: [10.2514/6.2021-1677](https://doi.org/10.2514/6.2021-1677)) and *Kalman Filter-Based Large-Scale Wildfire Monitoring With a System of UAVs* (IEEE Trans. Industrial Electronics, 66(1), 606–615, DOI: [10.1109/TIE.2018.2823658](https://doi.org/10.1109/TIE.2018.2823658)).
12. **Open-Source Wildfire Simulators:** `RoblabWh/ROSHAN` ([https://github.com/RoblabWh/ROSHAN](https://github.com/RoblabWh/ROSHAN)), `MadeInShineA/forest-fire-simulation` ([https://github.com/MadeInShineA/forest-fire-simulation](https://github.com/MadeInShineA/forest-fire-simulation)), `Cell2Fire` ([https://github.com/cell2fire/Cell2Fire](https://github.com/cell2fire/Cell2Fire)), Murray et al. (2024) ([https://arxiv.org/abs/2402.07891](https://arxiv.org/abs/2402.07891)), `ELMFIRE` ([https://github.com/lautenberger/elmfire](https://github.com/lautenberger/elmfire)), `WindNinja` ([https://weather.firelab.org/windninja/](https://weather.firelab.org/windninja/)), `BurnP3+` ([https://apexrms.com/burnp3plus/](https://apexrms.com/burnp3plus/)), `CSIRO Spark` ([https://research.csiro.au/spark/](https://research.csiro.au/spark/)).
13. **Commercial, Government & Indian Systems:** `Pano AI` ([https://www.pano.ai/](https://www.pano.ai/)), `Technosylva` ([https://technosylva.com/](https://technosylva.com/)), `Rain` ([https://www.rain.aero/](https://www.rain.aero/)), `OroraTech` ([https://ororatech.com/](https://ororatech.com/)), `Earth Fire Alliance / FireSat` ([https://www.earthfirealliance.org/](https://www.earthfirealliance.org/)), `Dryad Silvanet` ([https://www.dryad.net/](https://www.dryad.net/)), `Vibrant Planet` ([https://www.vibrantplanet.net/](https://www.vibrantplanet.net/)), `NASA ACERO` ([https://www.nasa.gov/directorates/armd/aosp/acero/](https://www.nasa.gov/directorates/armd/aosp/acero/)), `FSI FAST 3.0 / Van Agni` ([https://fsiforestfire.gov.in/](https://fsiforestfire.gov.in/)), `ISRO Bhuvan` ([https://bhuvan.nrsc.gov.in/](https://bhuvan.nrsc.gov.in/)).
14. **ML Models, Runtimes & Datasets:** `ort` crate ([https://crates.io/crates/ort](https://crates.io/crates/ort)), **ONNX Runtime Windows Install Requirements** ([https://onnxruntime.ai/docs/install/](https://onnxruntime.ai/docs/install/)), `YAMNet` ([https://www.tensorflow.org/hub/tutorials/yamnet](https://www.tensorflow.org/hub/tutorials/yamnet)), `BirdNET-Analyzer` ([https://github.com/birdnet-team/BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer)), `ESC-50 / ESC-10` ([https://github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50)), **ESA WorldCover 10 m (2021)** ([https://esa-worldcover.org/](https://esa-worldcover.org/)).
15. **Nilgiris District Geography:** Nilgiris District Official Portal ([https://nilgiris.nic.in/](https://nilgiris.nic.in/)) and *About District* ([https://nilgiris.nic.in/about-district/](https://nilgiris.nic.in/about-district/)).
