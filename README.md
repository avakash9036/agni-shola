# AGNI-SHOLA

Offline-capable wildfire simulation and decision-support prototype for Ooty Hacks 2026 Mission 01, **The Fireline**, with a documented dataset pipeline for the **The Blackout** bonus mission.

> **Synthetic benchmark/demo only.** Outputs are not calibrated, do not establish safe operational decisions, and must not be used for real firefighting or life-safety decisions.

## Mission requirements and current scope

The supplied brief requires a 64 × 64 grid, 100 m cells, 10-minute simulation steps, offline core operation, data preprocessing, predictive modelling, simulation, multi-unit coordination, resource optimisation, interactive visualisation, and baseline-versus-optimised evaluation. The Blackout bonus additionally requires CAL01 development and blind evaluation on BLIND01/BLIND02 using only packets available at each checkpoint, with active, cumulative affected, and new-spread forecasts over 30 and 60 minutes.

This archive contains the general Fireline simulation UI and engine, plus PS1 dataset preprocessing and a CAL01 report at `GET /api/blackout/report`. The report filters packets by `available_step <= cutoff_step`, produces 30- and 60-minute cell probabilities, and reports CAL01 metrics against supplied truth. Blind predictions for BLIND01/BLIND02 are available from `GET /api/blackout/predictions.csv`; no blind scores are returned because blind truth is not supplied. The current forecast is a transparent heuristic baseline, not a trained, calibrated, or operational model.

## Data and model pipeline

Run the reproducible PS1 preprocessing and training script from the repository root with Node.js:

```powershell
node scripts/preprocess_ps1_datasets.mjs
```

The script reads `assets/datasets/ps1_blackout/core_reference/terrain.csv`, `weather.csv`, `resources.csv`, and `historical_transitions.csv`. It writes the 64 × 64 terrain grid, weather summary, resource JSON, data quality report, trained five-feature propensity weights, and validation metrics. The five features are fuel density, moisture, normalized slope, normalized wind toward target, and normalized distance.

The runtime report consumes `scenario_catalog.csv`, `checkpoints.csv`, `thermal_packets.csv`, and `weather_packets.csv`. It filters packets by arrival/availability step and does not use event time to admit packets. `sensor_sources.csv` is descriptive metadata. `calibration_truth.csv` is used for CAL01 metrics only; no blind labels are present in the supplied dataset. The CSV export is an offline prediction artifact, not an event submission confirmation.

The generated model metrics are from a deterministic random 80/20 row split. This split may place related scenario or time rows in both partitions, so metrics should be described as an internal synthetic benchmark, not evidence of generalization to unseen scenarios. The checked-in results include AUROC 0.8108, accuracy 0.8067, precision 0.9024, recall 0.0755, F1 0.1394, and Brier score 0.1329. At threshold 0.5, recall is low; do not present AUROC alone as proof of effective ignition detection.

The runtime `ai-engine` currently builds an eight-feature matrix and embeds a separate eight-feature weight set. The PS1 preprocessing script trains a five-feature model and writes separate artifacts. **The PS1-trained five-feature artifact is not currently wired into that runtime inference path.** Keep those model descriptions and scores separate until an explicitly matched model/schema is integrated.

## Build and run

### GitHub Codespaces

For a Codespace without Rust, install it in the terminal with:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
rustup component add rustfmt clippy
```

The repository also includes `.devcontainer/devcontainer.json` with Rust and Node.js for newly created or rebuilt Codespaces. Then run:

```bash
rustc --version
cargo --version
cargo fmt --all -- --check
cargo test --workspace
cargo build --release
```

The API server embeds `ui/dist`, which is included in this archive. From the repository root:

```powershell
cargo test --workspace
cargo build --release
./target/release/api-server.exe
```

Open `http://127.0.0.1:8080`. The core demo is designed to run offline. Optional ONNX Runtime requires the matching `onnxruntime.dll`; otherwise the engine uses its pure-Rust fallback. The fallback is not the PS1-trained model unless a matching integration is added and verified.

## Architecture

| Crate | Role |
| --- | --- |
| `core-types` | Shared grid, domain types, constants, and API DTOs |
| `ai-engine` | Eight-feature runtime propensity path and acoustic demo trigger |
| `sim-engine` | Cellular simulation, resource actions, fog and routing prototypes |
| `data-store` | Terrain/scenario loading and SQLite persistence |
| `api-server` | REST/WebSocket service and embedded UI |

See [DISCLOSURES.md](DISCLOSURES.md) for assumptions, data/model limitations, dependencies, and safety boundaries. The `plan/` directory is design history: proposed, stretch, or unconfirmed items there should not be read as implemented functionality unless they are also present in the runtime and verified.
