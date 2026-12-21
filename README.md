# AGNI-SHOLA

Offline-first Rust geospatial wildfire simulation & ecological mosaic prototype for **Ooty Hacks 2026**.

> **DEMO-ONLY UNCALIBRATED SIMULATION — NOT FOR OPERATIONAL FIREFIGHTING**
> All spread equations, propensity scores, metrics (`hectares_saved`, `containment_pct`), and acoustic triggers are uncalibrated hackathon simulation outputs.

## Architecture

| Crate | Role |
| :--- | :--- |
| `crates/core-types` | Shared domain types, constants (`256×256`, `50 m`), DTOs, and traits |
| `crates/ai-engine` | 8-feature `[65536, 8]` matrix builder, optional `ort` ONNX inference with explicit pure-Rust fallback, and `rustfft` crackle trigger (`59` complete frames per `0.975 s` window) |
| `crates/sim-engine` | `N = 128` parallel `rayon` Monte Carlo CA (`Xoshiro256PlusPlus`), greedy wavefront fireline (`B_cut = 40 min`), orographic wind, fixed-point `m_shola`, fog belief filter, and positive-cost A* scouts |
| `crates/data-store` | Deterministic `256×256` Nilgiris-region synthetic terrain backdrop, scenario JSON loader, and bundled `rusqlite` (WAL mode) persistence |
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
