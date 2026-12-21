# Ooty Hacks 2026 — 24-Hour Execution & Logistics Plan

**Event:** Ooty Hacks (*"The Summit Expedition"*, 19–20 Dec 2026, 24-hour offline Applied AI Hackathon) `[Event Logistics Require Organizer Confirmation]`  
**Venue `[Confirm at Onboarding]`:** Niligiri Mavatta Vokkaligara Sangam Girriappa Gowder Mandapam, Peytons Road, Ooty, Tamil Nadu  
**Schedule `[Confirm at Onboarding]`:** Onboarding 12:00 PM–1:00 PM (19 Dec) • Kickoff / Hour 0 at **1:30 PM (19 Dec)** • Planning Scenario (*"The Fog Descends"*, unconfirmed) at **~1:30 AM (20 Dec)** • 24h End at **1:30 PM (20 Dec)**  
**Stack:** Rust + Applied AI (Offline-First Edge Inference & Simulation Bundle)

> [!IMPORTANT]
> **Rule Confirmation Needed [Requires Organizer Confirmation]:** Official code-originality rules (e.g., whether pre-written workspace stubs, pre-prepared tiles, or pre-cached models are permitted) and pitch slot length are **not** detailed on the public listing and must be confirmed at onboarding/kickoff. **All pre-event code/asset steps below are strictly conditional on organizer permission.**

## 1. Pre-Hackathon Preparation Checklist `[Conditional on Organizer Rules]`

Run Step 1 unconditionally; run Steps 2–4 **only if permitted by organizer rules** (confirm at onboarding, 12:00 PM 19 Dec):

| Step | Action | Verified Ordered Procedure |
| :--- | :--- | :--- |
| **1. Rust Toolchain & VC++ Runtime** | **Verify target & runtime** | 1. Verify `rustc --version`, `cargo --version`, `rustc -vV` (`x86_64-pc-windows-gnu` requires `ort` `load-dynamic`), and **Microsoft Visual C++ 2019+ Redistributable** (required by `onnxruntime.dll` on Windows). |
| **2. Cargo Lockfile & Vendor Cache** | **`[Conditional]` Pin & vendor** | 1. Create workspace `Cargo.toml` + minimal `main.rs` stubs. 2. Run `cargo generate-lockfile` (`Cargo.lock`). 3. Run `cargo fetch --locked`, `cargo vendor ./vendor`, configure `.cargo/config.toml`, and run `cargo check --offline` + `cargo build --release --offline`. Place `onnxruntime.dll` next to `.exe`. |
| **3. Local Models & Datasets** | **`[Conditional]` Cache & attribute** | 1. Cache a `<5 MB` (target) `.onnx` toy-pipeline model + SRTM 30 m / ESA WorldCover 10 m / OSM roads `256×256` (`12.8×12.8 km`, EPSG:32643) sub-tile for Mission 01, plus `YAMNet` `.onnx` + attributed `ESC-50` (`CC BY-NC`) / `ESC-10` (`CC BY`) WAVs for Plan B. 2. Prepare a blank `DISCLOSURES.md` template. |
| **4. Frontend & Local Git** | **`[Conditional]` Lock & cache `ui/`** | 1. In `ui/`, run `npm install` to generate `package-lock.json` and populate `node_modules/` + npm cache. 2. Verify `npm ci --offline` and `npm run build` with Wi-Fi disabled. 3. Prepare a USB flash drive for offline Git backup. |
| **5. Team & Logistics Check** | **Align roles & gear** | 1. Confirm team registration (1–4 members) `[Requires Organizer Confirmation]`. 2. Lock team role split (Section 3) and freeze DTOs. 3. Pack cold-weather gear, power strip, and packed meals (Section 5). |

---

## 2. Hour-by-Hour 24-Hour Execution Schedule (19–20 Dec 2026)

> [!NOTE]
> **Scope Discipline (Committed MVD vs. Optional Stretch):** **Hours 0–12 target the Minimum Viable Demo (MVD)**: 1 terrain backdrop + 1 ONNX/fallback pass + 1 CA spread + the **visual fireline heuristic** + Canvas UI + integration/recovery buffer. *(Smallest committed target if core slips: drop the visual fireline heuristic at Hour 8.5–9.)* The **dual-objective fireline optimizer, A\* routing, $T_{10}$ egress gate, and Hour-12 twist modules remain Optional Stretch** gated behind Hour-12 MVD stability.

* **12:00 PM – 1:00 PM (19 Dec):** Venue check-in, verification, and onboarding at Niligiri Mavatta Vokkaligara Sangam Girriappa Gowder Mandapam. Confirm official rules, submission portal, and pitch format `[Unconfirmed — Check with Organizers]`.

### Phase 1: Hours 0–4 (1:30 PM – 5:30 PM, 19 Dec) — Mission Reveal & Walking Skeleton (MVD)
- **Hour 0–1 (1:30 PM – 2:30 PM | Mission Reveal & Scope Lock):**
  - Receive official mission assignment (*The Fireline* vs. *Echoes of the Wild* — both listed on the public page, with full problem statements, datasets, and evaluation criteria revealed at kickoff `[Unconfirmed Until Kickoff]`).
  - Lock MVD scope: 1 ONNX inference pipeline (outputting a demo-only propensity score) + 1 Rust uncalibrated heuristic CA loop + 1 Canvas dashboard.
  - Freeze API/WebSocket DTO schemas (`FogModeConfig`, `WsTickFrame`) and initialize the 24-hour Git repo + `DISCLOSURES.md`.
- **Hour 1–4 (2:30 PM – 5:30 PM | Team-Size-Specific Scaffold, Data Loader & Walking Skeleton):**
  - **Solo / 2-Person Teams:** Start directly with a **2-crate workspace (`sim-core` + `api-server`) and single embedded `index.html` Canvas** (skip 5-crate scaffolding and React/Vite).
  - **3–4 Person Teams:** Scaffold the 5 crates (`core-types`, `ai-engine`, `sim-engine`, `data-store`, `api-server`) + `ui/`.
  - Implement the loader for the `256×256` (`12.8×12.8 km`, EPSG:32643) Nilgiris-region backdrop (or Plan B `16 kHz` WAV loader), and wire a stub tick over `axum` `/ws/stream` to the Canvas UI.
  - **Exit Gate (Hour 4 / 5:30 PM):** End-to-end data flows from Rust backend → WebSocket → UI renders a live updating frame.

### Phase 2: Hours 4–9 (5:30 PM – 10:30 PM, 19 Dec) — Core AI + Simulation MVD & Early Cut Gate
- **Hour 4–6.5 (5:30 PM – 8:00 PM | Applied AI Integration):**
  - Load `toy_propensity_opset15.onnx` via `ort` (`load-dynamic` + `onnxruntime.dll`); run a **shape-and-finiteness smoke test** (`[65536, 8] -> [65536, 1]`, all finite `f32 ∈ [0, 1]`) — or verify `YAMNet` `waveform: [N]` (`0.975 s` windows, zero-padded if short) + `yamnet_class_map.csv` for Plan B.
  - Measure provisional CPU inference latency on the demo laptop.
- **Hour 6.5–9 (8:00 PM – 10:30 PM | Core Heuristic CA + Visual Fireline / Plan B MVD):**
  - *If Mission 01 (Fireline MVD):* Implement explicit **uncalibrated** Slope-Wind-Moisture CA (`W_global`, `m_f ∈ [0.05, 0.40]`, `128` `rayon` rollouts) + **greedy wavefront visual fireline heuristic** (`B_cut` budget). *(3–4 person teams also wire `rusqlite`; 1–2 person teams use in-memory ring buffer.)*
  - *If Mission 02 (Echoes of the Wild MVD):* Implement **one** pipeline (`16 kHz` mono `YAMNet` ONNX `waveform` + `rustfft` UI spectrogram + non-directional circular node alerts; or pure-Rust `rustfft` spectral-energy fallback if pre-caching is disallowed).
  - **Early Cut Gate (Hour 8.5–9):** If any piece slips, execute the Cut Order **now** (before Phase 3) to protect the smallest committed target: (1) cut the **visual fireline heuristic** if the core CA loop is behind; (2) fall back to single `index.html` Canvas; (3) drop `rusqlite` for in-memory state; (4) fall back to pure-Rust deterministic propensity formula (updating UI label to **"Pure-Rust Fallback Propensity — ONNX Bypassed"**).
  - **Exit Gate (Hour 9 / 10:30 PM):** Model scores drive Rust engine outputs on local test data.

### Phase 3: Hours 9–12 (10:30 PM, 19 Dec – 1:30 AM, 20 Dec) — UI Controls, Integration & Failure Recovery
- **Hour 9–11 (10:30 PM – 12:30 AM | Interactive Canvas UI & Provisional Telemetry):**
  - Connect MVD controls (click-to-ignite, wind/humidity sliders, 1-click curated scenarios, Nilgiris-region terrain backdrop).
  - Add a **Live Telemetry Strip** displaying **provisional** live readings (`rollouts/sec`, `inference ms`, `RAM MB` — formal benchmark recorded in Hour 18.5–20) and a prominent **"DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR FIRE RESPONSE"** banner.
- **Hour 11–12 (12:30 AM – 1:30 AM | Integration Buffer, Airplane-Mode Test & MVD Freeze):**
  - Dedicated **1-hour failure-recovery & debugging buffer** for WebSocket/ONNX/Canvas integration bugs.
  - Run an **Airplane-Mode Test** and tag Git `v0.5-pre-fog-mvp`.
  - **Exit Gate (Hour 12 / 1:30 AM):** A complete, demoable MVD is working *before* the Hour-12 surprise drops.

### Phase 4: Hours 12–17 (1:30 AM – 6:30 AM, 20 Dec) — Hour-12 Planning Scenario & Optional Stretch
- **Hour 12–13 (1:30 AM – 2:30 AM | Surprise Challenge Triage):**
  - Read the actual Hour-12 prompt `[Unconfirmed Until Hour 12]`.
  - **15-Minute Go/No-Go Rule:** Only integrate if it fits cleanly on a `feat/fog-twist` branch without breaking `v0.5-pre-fog-mvp`.
- **Hour 13–16 (2:30 AM – 5:30 AM | Twist Implementation + Optional Stretch + Night Fuel):**
  - Implement elevation-band fog occlusion + **Heuristic Occupancy Belief Filter** (and non-directional `2.0–7.5 kHz` `rustfft` crackle trigger / Stretch `W_local` / A\* if MVD was stable at Hour 12).
  - Staggered 20-minute warm drink/food/stretch breaks (Ooty nights are cold and full meals are not provided).
- **Hour 16–17 (5:30 AM – 6:30 AM | Merge or Revert Gate & Recovery Buffer):**
  - If `feat/fog-twist` passes integration tests cleanly, merge to `main`; otherwise revert to `v0.5-pre-fog-mvp` + minimal fog toggle.
  - **Exit Gate (Hour 17 / 6:30 AM):** Core MVD + Hour-12 twist running stably on `main`.

### Phase 5: Hours 17–20 (6:30 AM – 9:30 AM, 20 Dec) — Polish, Benchmarks & Disclosures
- **Hour 17–18.5 (6:30 AM – 8:00 AM | UX Polish & Failure-Mode Hardening):**
  - Add curated "One-Click Demo Scenarios" (*Normal Baseline*, *Critical Incident*, *Fog Mode*) so the live demo never depends on flaky live mic/cam input.
  - Eliminate panics/unwraps on malformed inputs.
- **Hour 18.5–20 (8:00 AM – 9:30 AM | Disclosures, Real Benchmarks & Packaging):**
  - Finalize `DISCLOSURES.md` (exact crate versions, model/dataset licenses including `ESC-50` `CC BY-NC` / `ESC-10` `CC BY`, and uncalibrated heuristic parameters).
  - Measure and record **actual** `--release` bundle size (`.exe` + `onnxruntime.dll` + `assets/`), cold-start time, inference latency, and rollout throughput on the demo laptop.
  - **Exit Gate (Hour 20 / 9:30 AM — HARD FEATURE FREEZE):** No new features after 9:30 AM. Only bug fixes, demo script, and backup recording.

### Phase 6: Hours 20–24 (9:30 AM – 1:30 PM, 20 Dec) — Demo Prep, Backup Recording & Submission
- **Hour 20–21 (9:30 AM – 10:30 AM | Backup Video & Clean Bundle Test):**
  - Package the `--release` bundle (`agni-shola.exe` + `onnxruntime.dll` + `assets/`) into a fresh folder and test it offline.
  - Record a 2-minute screen-capture backup video of the working app.
- **Hour 21–23 (10:30 AM – 12:30 PM | Pitch Deck & Timed Rehearsals):**
  - Build a 5-slide deck (Nilgiris Problem & Ecological Idea, Simulation & ONNX Model Design, Visual Fireline & Live Demo, Hour-12 Fog Scenario, Measured Benchmarks & Disclosures).
  - Run **at least 3 timed rehearsals** (target 3:30–4:00 min; confirm exact judging slot `[Requires Organizer Confirmation]`).
- **Hour 23–24 (12:30 PM – 1:30 PM | Final Submission & Setup):**
  - Submit repo/artifacts per organizer instructions before 1:30 PM, verify HDMI/USB-C adapter, and close background apps.

---

## 3. Team Role Splits (1 to 4 Members)

| Team Size | Role Breakdown | Ownership & Boundaries |
| :--- | :--- | :--- |
| **1 Person (Solo)** | **Full-Stack Rust Builder** | **2-Crate / Single-Binary MVD from Hour 1:** `sim-core` + `api-server` + `onnxruntime.dll` + embedded `index.html` Canvas (skip React/Vite & `rusqlite`). Pre-load 2 curated scenarios. |
| **2 Persons** | **Dev A:** Rust Core & AI • **Dev B:** API, UI & Pitch | **2-Crate MVD (`sim-core` + `api-server`) + `index.html` Canvas** from Hour 1. **Dev A** owns ONNX, CA/fireline, and benchmarks. **Dev B** owns `axum` WS/REST, Canvas UI, `DISCLOSURES.md`, and pitch. |
| **3 Persons** | **Dev A:** Rust Systems & Sim/Opt • **Dev B:** Applied AI & Data • **Dev C:** Frontend UX, API & Pitch | **Dev A** owns `rayon` simulation, state management, and `rusqlite`. **Dev B** owns `ort` inference, `256×256` EPSG:32643 data prep, and Hour-12 twist. **Dev C** owns `axum` streaming, Canvas UI, `DISCLOSURES.md`, and pitch rehearsal. |
| **4 Persons** | **Dev A:** Systems & Perf • **Dev B:** Applied AI / ML • **Dev C:** Frontend & Viz • **Dev D:** Domain, QA, Twist & Pitch | **Dev A** owns workspace, `rayon` engine, and `--release` bundle. **Dev B** owns `ort` inference and latency tuning. **Dev C** owns Canvas dashboard and demo scenarios. **Dev D** owns Nilgiris data curation, integration QA, Hour-12 triage, `DISCLOSURES.md`, and live demo. |

---

## 4. Demo & Pitch Script (Target: ~4 Minutes `[Confirm Slot Length]`)

1. **0:00 – 0:45 | The Hook & Nilgiris Context**
   - *"Remote forest ranges in the Nilgiris can experience intermittent connectivity, steep terrain, and dense winter fog. We built an offline-first Rust simulation prototype to explore how terrain, fuel mosaics, and fog-resilient sensing could be modeled locally on a laptop."*
   - Explicitly state that this is an **uncalibrated demo-only simulation prototype** (not validated local prediction, not calibrated fire physics, not operational firefighting guidance, and not yet validated with local forest responders).
2. **0:45 – 1:30 | The Idea & Model Design**
   - **Ecological & Terrain Model:** Our prototype uses **illustrative fuel classes** (*Shola*, *Grassland*, *Eucalyptus*, *Acacia*, *Lantana*) overlaid on a Nilgiris-region terrain backdrop, combining an 8-feature ONNX propensity pass, an uncalibrated Slope-Wind-Moisture cellular automaton, and a crew-time-budgeted visual fireline heuristic.
   - **Offline Edge Packaging:** Implemented in Rust with `ort` and `rayon` so the entire simulation and UI run locally in one offline bundle—no cloud APIs or internet needed. *(Clarify that local speed is an engineering capability, not proof of fire-model accuracy.)*
3. **1:30 – 3:15 | Live Demo + Hour-12 Planning Scenario Showcase**
   - Trigger **Scenario 1 (Baseline → Incident):** Click on the `12.8 × 12.8 km` Nilgiris-region terrain backdrop to ignite a simulated fire, adjust wind, and show the **Demo ONNX Propensity Score (Uncalibrated Pipeline)**, **illustrative** *Hectares Saved*, and the **live telemetry strip**. *(Explicitly state these are uncalibrated simulation metrics, not evidence of real hectares saved, containment, or response safety.)*
   - Trigger **Scenario 2 (Hour-12 Planning Scenario):** Toggle Fog Mode to show elevation-band occlusion, **Heuristic Occupancy Belief Filter**, and scout routing (if integrated cleanly in Phase 4).
   - *(Fallback rule: If the live app freezes for >5 seconds, switch immediately to the Hour-20 backup video.)*
4. **3:15 – 3:45 | Measured Benchmarks & Caveats**
   - Quote **only measured numbers** recorded during Hour 18.5–20 on the demo laptop (actual bundle size in MB, cold-start time, inference ms, rollouts/sec).
5. **3:45 – 4:00 | Disclosures & Close**
   - Credit open-source crates, pretrained models, datasets, and uncalibrated heuristic assumptions per `DISCLOSURES.md`.

---

## 5. Practical Ooty Logistics Checklist

Venue `[Confirm at Onboarding]`: **Niligiri Mavatta Vokkaligara Sangam Girriappa Gowder Mandapam**, Ooty. Mid-December nights in Ooty are cold (typically 5–10°C `[Planning Estimate]`), and full meals are not listed as provided `[Confirm with Organizers]`.

### Food & Hydration (Critical — Full Meals NOT Provided)
- [ ] Calorie-dense packed meals / wraps / sandwiches for Dinner (19 Dec evening) and Breakfast (20 Dec morning).
- [ ] High-protein snacks (nuts, energy bars, biscuits, bananas) for the overnight shift.
- [ ] Insulated thermos with hot water + instant coffee/tea/soup packets.
- [ ] Refillable water bottles + ORS/electrolyte sachets.
- [ ] Cash + UPI ready for a designated teammate to make a quick local food run if needed.

### Warm Clothing (Ooty December Weather)
- [ ] Heavy fleece or insulated jacket for overnight indoor/hall temperatures.
- [ ] Thermal inner layer, warm socks, and closed shoes.
- [ ] Beanie/cap and fingerless gloves for typing in cold air.

### Power, Connectivity & Hardware
- [ ] Surge-protected multi-outlet power strip / extension board.
- [ ] Laptop chargers + high-capacity USB-C PD power bank.
- [ ] Mobile hotspot as backup, plus a **USB flash drive** for offline Git/file transfers.
- [ ] HDMI / USB-C display adapter (tested beforehand), mouse, headphones, and notepad/pen.
