# AGNI-SHOLA

Offline-first Rust geospatial wildfire simulation & ecological mosaic prototype for **Ooty Hacks 2026**.

> **DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR OPERATIONAL FIREFIGHTING**
> All spread equations, propensity scores, metrics (`hectares_saved`, `containment_pct`), and acoustic triggers are uncalibrated hackathon simulation outputs.

## Architecture

| Crate | Role |
| :--- | :--- |
| `crates/core-types` | Shared domain types, constants (`64×64`, `100 m`, `10 min`), DTOs, and traits |
| `crates/ai-engine` | 8-feature `[4096, 8]` matrix builder, trained & validated L2-LogisticRegression propensity model (`AUROC 0.744`, `F1 0.8216`), optional `ort` ONNX inference, and `rustfft` crackle trigger (`59` complete frames per `0.975 s` window) |
| `crates/sim-engine` | `N = 128` parallel `rayon` Monte Carlo CA (`Xoshiro256PlusPlus`, identical CRN seeds for baseline vs optimised), Rothermel (1972) `10 min` spread, persistent unit-cut firelines (`B_cut = 40 min`), coordinated `HandCrew` / `FireEngine` / `AerialDrone` units with capacity & cooldowns, fog belief filter, and positive-cost A* routing |
| `crates/data-store` | Core dataset preprocessing pipeline (`ooty_doddabetta_elev.json`, `real_maps_meta.json`, `live_weather.json`, `historical_fires.json` -> `64×64` `nilgiris_subtile.bin` + `data_quality_report.json`), scenario JSON loader, and bundled `rusqlite` (WAL mode) persistence |
| `crates/api-server` | `axum` REST + `/ws/stream` server embedding `ui/dist/index.html` via `rust-embed` |

## Build & Run

```powershell
# Run unit tests across the workspace
cargo test --workspace

# Build release binary
cargo build --release

# Start the offline command-center server on http://127.0.0.1:8080
./target/release/api-server.exe
```

Open **http://127.0.0.1:8080** in any modern browser. No internet connection, CDN, or external map tiles are required.

### Optional Live ONNX Runtime

Place `onnxruntime.dll` next to `target/release/api-server.exe` (or set `ORT_DYLIB_PATH`) alongside `assets/models/toy_propensity_opset15.onnx`. If either is missing or fails validation, the server cleanly runs the pure-Rust fallback and labels the UI badge **"Pure-Rust Fallback Propensity — ONNX Bypassed"**.
