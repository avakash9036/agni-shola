# Ooty Hacks 2026 — Master Execution Plan

**Event:** Ooty Hacks (*"The Summit Expedition"*, 19–20 Dec 2026, 24-hour offline Applied AI Hackathon) `[Details Below Require Organizer Confirmation]`  
**Venue `[Confirm at Onboarding]`:** Niligiri Mavatta Vokkaligara Sangam Girriappa Gowder Mandapam, Peytons Road, Ooty, Tamil Nadu  
**Schedule `[Confirm at Onboarding]`:** Onboarding 12:00 PM–1:00 PM (19 Dec) • Kickoff 1:30 PM (19 Dec) • 24h End 1:30 PM (20 Dec) • Planning Scenario (*"The Fog Descends"*, unconfirmed) ~1:30 AM (20 Dec)  
**Meals `[Confirm at Onboarding]`:** Light refreshments/snacks only; full meals not listed as provided.  
**Status:** Toolchain versions (`rustc 1.100.1`, `cargo 1.100.1`, `Node.js v24.19.0`, `Python 3.10.6`) and Cargo dependency resolution are **verified locally**; all runtime throughput, latency, FPS, RAM, and bundle-size figures are **unmeasured targets** until benchmarked on target hardware.

> [!WARNING]
> **Simulation Prototype Disclaimer:** AGNI-SHOLA / VANA-PULSE is a **24-hour hackathon simulation prototype** for demonstration and research exploration only. It is **not** calibrated for real-world wildfire behavior, **not** operational firefighting guidance, and **not** a life-safety tool.

---

## 1. Proposed Strategy Summary

* **Proposed Primary Concept (If Assigned Mission 01 at Kickoff):** Mission 01 — *"The Fireline"* → **AGNI-SHOLA** *(Geospatial Wildfire Simulation, Ecological Risk & Fog-Resilient Fireline Prototype, implemented in Rust)*. The public Unstop event page lists **both** Mission 01 (*"The Fireline"*) and Mission 02 (*"Echoes of the Wild"*), noting that teams are assigned one of the two missions and that the **full problem statement, datasets, and evaluation brief are revealed at kickoff (1:30 PM, 19 Dec 2026)**—so exact final requirements remain `[Unconfirmed — Revealed at Kickoff]`.
  * **Core Idea:** Explore how an offline-first terrain simulation can model the Nilgiris-region **Shola–Grassland–Lantana** mosaic, slope-wind-moisture fire spread, budget-constrained visual fireline placement, and fog-band visibility loss using local compute. *(Rust is simply the implementation language used to package the simulation and ONNX pipeline cleanly offline.)*
  * **Minimum Viable Demo (MVD — 24h Core Scope):**
    1. *ONNX Pipeline (`ort`):* Loads one pre-prepared `256×256` (`12.8×12.8 km` = `163.84 km²`, EPSG:32643, UTM Zone 43N `E: 672,200–685,000 m, N: 1,274,000–1,286,800 m`) Nilgiris-region terrain backdrop with **illustrative** fuel classes, and runs one CPU ONNX pass (`[65536, 8] -> [65536, 1]`) outputting an **uncalibrated Demo ONNX Propensity Score** *(if bypassed by the pure-Rust fallback, the UI label switches to **"Pure-Rust Fallback Propensity — ONNX Bypassed"**)*.
    2. *Parallel Simulation (`rayon`):* Runs an **explicit, uncalibrated Slope-Wind-Moisture Cellular Automaton** (`Δt = 1.0 min/tick`, `Δx = 50 m`, uniform `W_global` in MVD, distinct `rel_humidity` vs. `fine_fuel_moisture ∈ [0.05, 0.40]`)—explicitly **not** a physical Rothermel (1972) or CFD model.
    3. *Visual Fireline Heuristic (MVD):* Ranks unburned cuttable cells (`Grassland`, `Lantana`, `Acacia`, `Eucalyptus` — excluding `Shola`, `Water`, `Road`, and `Settlement`) on the exterior `0.50` contour boundary (`burn_prob < 0.50` with an 8-neighbor `>= 0.50`) by `burn_prob * cell_priority / cut_cost_min` (`cut_cost_min > 0`) up to budget `B_cut` (`min`)—explicitly a **non-contiguous visual heuristic**, not operational resource optimization—plus an interactive Canvas UI.
  * **Optional / Stretch Modules (Only If MVD Passes Hour-12 Gate):** Guarded orographic wind-tunneling (`W_local`) + capped spotting (`500 m`), split-screen *"Do Nothing vs. AGNI-SHOLA"*, A\* route heuristic, illustrative $T_{10}$ egress gate, planning scenario *"The Fog Descends"* (`FogModeConfig`, **Heuristic Occupancy Belief Filter**, non-directional `2.0–7.5 kHz` `rustfft` crackle trigger), and `TacticalDelta` sync log.
  * **Mission 01 Technical-Focus Verdict (Honest Assessment):** While the MVD includes a demo component for all three advertised areas (*ONNX inference*, *parallel CA spread*, and *visual fireline heuristic*), it demonstrates **offline systems engineering and uncalibrated heuristic simulation—NOT validated predictive AI, calibrated fire physics, or operational resource optimization**:
    - *Predictive AI:* Without a local Nilgiris ground-truth dataset, the ONNX pass only proves inference pipeline mechanics (`ort`), not validated local fire prediction.
    - *Physics-Based Simulation:* The `rayon` engine is an **uncalibrated heuristic CA**, not a calibrated physical fire-behavior model.
    - *Resource Optimization:* The greedy wavefront selection is a non-contiguous visual heuristic over uncalibrated spread outputs, not operational optimization.
    - *Conclusion:* Do **not** imply the MVD meets a calibrated/operational Mission 01 standard; present it honestly as a **demo-only simulation prototype**.
  * **Responder Need & Field Workflow `[Unvalidated Assumption]`:** We have **not** validated with local Nilgiris forest responders whether they need this tool or whether our workflow assumptions reflect field conditions.
* **Hour-12 Planning Scenario ("The Fog Descends") `[Unconfirmed]`:** Treated as a planning scenario pending kickoff reveal. Modular `FogModeConfig` toggles elevation-band occlusion, `visibility_dropout`, `comms_blackout`, and a **Heuristic Occupancy Belief Filter** on a dedicated `feat/fog-twist` branch.
* **Plan B Pivot (If Assigned Mission 02 — *"Echoes of the Wild"*):** **VANA-PULSE** is a **separate, conditional MVD**—not a reliable drop-in pivot. Only the `axum`/`tokio`/`ort` shell carries over; Mission 02 MVD scopes to **one** pipeline (`16 kHz` mono `YAMNet` ONNX `waveform` inference on pre-cached WAVs + `rustfft` UI spectrogram), with `MobileNetV3` deferred to Stretch. If pre-caching models/WAVs is disallowed, fallback is a pure-Rust `rustfft` spectral-energy demo (no AudioSet class claims).

---

## 2. Verified Toolchain & Canonical 5-Crate Workspace

**Verified Local Toolchain (Windows `x86_64-pc-windows-gnu`):** `rustc 1.100.1` | `cargo 1.100.1` | `Node.js v24.19.0` | `Python 3.10.6`

* **Backend & AI Core:** `axum =0.8.9` (REST + `/ws/stream`), `tokio =1.54.2`, `tower-http =0.7.1`, `rayon =1.12.0`, `ort =2.0.0-rc.15` (CPU ONNX Runtime; uses `onnxruntime.dll` alongside `.exe` on Windows, which also requires **Microsoft Visual C++ 2019+ Redistributable** per ONNX Runtime docs), `ndarray =0.17.2`, `rand =0.10.5`, `rand_xoshiro =0.8.2`, `rustfft =6.4.1` (Plan B & acoustic fog mode), `rusqlite =0.44.0` (`bundled` SQLite), `rust-embed =8.14.0` (embeds `ui/dist` into `.exe`).
* **Frontend:** React + Vite + TypeScript + HTML5 Canvas (zero external map tiles or CDN fonts; solo-dev fallback: single embedded `index.html` Canvas).
* **Canonical 5-Crate Layout** *(from [02-rust-architecture.md](file:///c:/Ooty%20Hacks/plan/02-rust-architecture.md) during Hour 1–2 scaffolding)*:
  1. `crates/core-types` — Domain structs, traits (`SensorStream`, `TerrainDataSource`), JSON/WS DTOs
  2. `crates/ai-engine` — `ort` ONNX session wrapper, feature prep, `rustfft` STFT helper
  3. `crates/sim-engine` — `rayon` Monte Carlo explicit heuristic CA, greedy wavefront visual fireline heuristic, optional Stretch wind/A\*/fog belief filter
  4. `crates/data-store` — Pre-baked Nilgiris `256×256` (`12.8×12.8 km` UTM Zone 43N) grid loader + `rusqlite` (`bundled`) persistence
  5. `crates/api-server` — `axum` REST/WS server + `rust-embed` static UI

---

## 3. Plan Index

| Document | Purpose | Link |
| :--- | :--- | :--- |
| **01 — Mission Strategy** | Proposed Mission 01 vs. 02 evaluation, AGNI-SHOLA concept, Hour-12 twist matrix, Plan B pivot | [01-mission-strategy.md](file:///c:/Ooty%20Hacks/plan/01-mission-strategy.md) |
| **02 — Rust Architecture** | 5-crate workspace, pinned crates, ONNX/CA loop, CRS/tiling, WS/REST contracts, offline bundle & sizes | [02-rust-architecture.md](file:///c:/Ooty%20Hacks/plan/02-rust-architecture.md) |
| **03 — 24h Execution Plan** | Verified pre-event setup, 1:30 PM-aligned 24h schedule, 1–4 person roles, 4-min pitch script, Ooty logistics | [03-24h-execution-plan.md](file:///c:/Ooty%20Hacks/plan/03-24h-execution-plan.md) |
| **04 — Competitive & Differentiation** | Sourced competitive landscape, Nilgiris ecology, math mechanisms, safety gates, bibliography | [04-competitive-analysis-and-differentiation.md](file:///c:/Ooty%20Hacks/plan/04-competitive-analysis-and-differentiation.md) |

---

## 4. Pre-Event Preparation (Before Leaving for Ooty)

> [!IMPORTANT]
> **Rule Confirmation Needed [Requires Organizer Confirmation]:** Official eligibility/code-originality rules (e.g., whether pre-written workspace stubs, pre-prepared tiles, or pre-cached models are permitted) are **not** detailed on the public event listing and must be confirmed at onboarding/kickoff. **All pre-event steps below are strictly conditional on organizer permission**—only verify local toolchains unconditionally, and wait for kickoff confirmation before using any pre-generated code stubs or assets if prohibited.

1. **Pre-Vendor Rust Crates `[Conditional on Rules]`:** Verify `rustc`/`cargo` and **Visual C++ 2019+ Redistributable** on the demo laptop. If permitted, create an empty workspace `Cargo.toml` + minimal `main.rs` stubs, run `cargo generate-lockfile`, `cargo fetch --locked`, `cargo vendor ./vendor`, configure `.cargo/config.toml`, and run `cargo check --offline` (with `onnxruntime.dll`).
2. **Pre-Download Open-Source Models & Datasets `[Conditional on Rules]`:** If permitted, cache a `<5 MB` (target) `.onnx` toy-pipeline model + SRTM 30 m / ESA WorldCover 10 m (2021) / OSM roads `256×256` (`12.8×12.8 km`, EPSG:32643) sub-tile for Mission 01, plus `YAMNet` `.onnx` + attributed `ESC-50` (`CC BY-NC`) / `ESC-10` (`CC BY`) sample WAVs for Plan B.
3. **Cache Frontend & Local Git Fallback:** Run `npm install` in `ui/` (generating `package-lock.json` and populating the npm cache), verify `npm ci --offline` + `npm run build` succeed with Wi-Fi off, and prepare a USB drive for offline Git/file sharing.
4. **Pack Ooty Logistics:** Power strip/extension board, chargers/power bank, packed dinner/snacks/thermos (**full meals are not provided**), and warm December layers (cold Ooty nights).
