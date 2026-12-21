//! Local terrain backdrop generator, scenario loader, and `rusqlite` WAL persistence.
//!
//! DISCLAIMER: The generated `256x256` Nilgiris terrain backdrop and land-cover
//! sub-classes (`Shola`, `Lantana`, `Acacia`, `Eucalyptus`) are illustrative
//! synthetic data for offline hackathon simulation.

use core_types::{
    CoreError, FogModeConfig, FuelClass, GridCell, MetricsDto, PropensitySource, ScenarioMeta,
    TacticalDelta, TerrainDataSource, TerrainGrid, CELL_SIZE_M, GRID_H, GRID_W, NUM_CELLS,
    SUBTILE_CRS,
};
use rusqlite::{params, Connection};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Terrain data source loading `assets/datasets/nilgiris_subtile.bin` when present,
/// or deterministically synthesizing an illustrative `256x256` Nilgiris sub-tile.
pub struct NilgirisTerrainSource {
    subtile_path: PathBuf,
}

impl NilgirisTerrainSource {
    pub fn new(subtile_path: impl AsRef<Path>) -> Self {
        Self {
            subtile_path: subtile_path.as_ref().to_path_buf(),
        }
    }
}

impl Default for NilgirisTerrainSource {
    fn default() -> Self {
        Self::new("assets/datasets/nilgiris_subtile.bin")
    }
}

impl TerrainDataSource for NilgirisTerrainSource {
    fn load_terrain(&self) -> Result<TerrainGrid, CoreError> {
        if self.subtile_path.is_file() {
            if let Ok(bytes) = std::fs::read(&self.subtile_path) {
                if let Ok(grid) = serde_json::from_slice::<TerrainGrid>(&bytes) {
                    if grid.cells.len() == grid.width * grid.height && !grid.cells.is_empty() {
                        tracing::info!(
                            path = %self.subtile_path.display(),
                            "Loaded terrain sub-tile from disk"
                        );
                        return Ok(grid);
                    }
                }
            }
            tracing::warn!(
                path = %self.subtile_path.display(),
                "Sub-tile file exists but could not be parsed as TerrainGrid JSON; generating synthetic Nilgiris backdrop"
            );
        }
        Ok(generate_nilgiris_terrain())
    }
}

/// Deterministic `256x256` Western Ghats / Nilgiris illustrative terrain backdrop.
pub fn generate_nilgiris_terrain() -> TerrainGrid {
    let mut elev = vec![0.0f32; NUM_CELLS];
    let mut fuel = vec![FuelClass::Grassland; NUM_CELLS];

    // 1. Sculpt steep escarpment ridge + valley folds + rolling shola hollows.
    for y in 0..GRID_H {
        let ny = y as f32 / (GRID_H as f32 - 1.0); // 0..1
        for x in 0..GRID_W {
            let nx = x as f32 / (GRID_W as f32 - 1.0); // 0..1
            let i = y * GRID_W + x;

            // Main Western Ghats escarpment rising from east/south to west/north plateau
            let ridge = 1420.0 + 780.0 * (1.0 - ny) * (0.45 + 0.55 * (1.0 - nx));
            let peak_a = 310.0 * (-(((nx - 0.24).powi(2) + (ny - 0.22).powi(2)) / 0.045)).exp();
            let peak_b = 260.0 * (-(((nx - 0.72).powi(2) + (ny - 0.18).powi(2)) / 0.055)).exp();

            // Central Moyar-like gorge/valley fold curving diagonally
            let valley_center = 0.50 + 0.11 * (nx * 4.2 + 0.6).sin();
            let valley_depth = 320.0 * (-((ny - valley_center) / 0.09).powi(2)).exp();

            // Secondary sheltered hollows
            let waves = 85.0 * (nx * 10.5).sin() * (ny * 8.3).cos()
                + 45.0 * (nx * 21.0 + ny * 17.0).sin()
                + 28.0 * (ny * 29.0 - nx * 13.0).cos();

            let z = (ridge + peak_a + peak_b - valley_depth + waves).clamp(1150.0, 2480.0);
            elev[i] = z;
        }
    }

    // 2. Assign ecological mosaic base classes (Shola in moist valley folds, Grassland on plateau,
    //    Eucalyptus & Acacia plantations in patchy blocks).
    for y in 0..GRID_H {
        let ny = y as f32 / (GRID_H as f32 - 1.0);
        for x in 0..GRID_W {
            let nx = x as f32 / (GRID_W as f32 - 1.0);
            let i = y * GRID_W + x;
            let z = elev[i];

            let valley_center = 0.50 + 0.11 * (nx * 4.2 + 0.6).sin();
            let valley_dist = (ny - valley_center).abs();

            // Water: small reservoir in the lower-right basin
            let lake_d = ((nx - 0.78) * 1.15).powi(2) + ((ny - 0.74) * 1.65).powi(2);
            if lake_d < 0.0028 {
                fuel[i] = FuelClass::Water;
                elev[i] = elev[i].min(1310.0);
                continue;
            }
            // Stream channel along bottom of central valley
            if valley_dist < 0.011 && nx > 0.12 && nx < 0.88 {
                fuel[i] = FuelClass::Water;
                continue;
            }

            // Shola patches nestled in sheltered valley folds
            let shola_patch =
                ((nx * 9.0 + 0.4).sin() * (ny * 11.0 - 0.3).cos()) > 0.12;
            if (valley_dist < 0.085 && z > 1420.0 && shola_patch)
                || (((nx - 0.32).powi(2) + (ny - 0.36).powi(2)) < 0.006)
                || (((nx - 0.62).powi(2) + (ny - 0.44).powi(2)) < 0.007)
            {
                fuel[i] = FuelClass::Shola;
                continue;
            }

            // Eucalyptus plantation pockets
            let euc_a = ((nx - 0.42).powi(2) + (ny - 0.68).powi(2)) < 0.0095;
            let euc_b = ((nx - 0.22).powi(2) + (ny - 0.58).powi(2)) < 0.0055;
            if euc_a || euc_b {
                fuel[i] = FuelClass::Eucalyptus;
                continue;
            }

            // Acacia plantation pockets
            let aca_a = ((nx - 0.58).powi(2) + (ny - 0.24).powi(2)) < 0.0080;
            let aca_b = ((nx - 0.82).powi(2) + (ny - 0.38).powi(2)) < 0.0060;
            if aca_a || aca_b {
                fuel[i] = FuelClass::Acacia;
                continue;
            }

            // High-elevation open grassland vs lower-slope scrub
            fuel[i] = FuelClass::Grassland;
        }
    }

    // 3. Carve two winding mountain roads and seed Lantana buffers along lower segments.
    for x in 0..GRID_W {
        let nx = x as f32 / (GRID_W as f32 - 1.0);
        let ry1 = ((0.64 + 0.09 * (nx * 5.0 - 0.8).sin()) * (GRID_H as f32 - 1.0)).round() as isize;
        let ry2 = ((0.29 + 0.06 * (nx * 6.5 + 0.4).cos()) * (GRID_H as f32 - 1.0)).round() as isize;
        for ry in [ry1, ry2] {
            for dy in -1..=1 {
                let y = ry + dy;
                if y >= 0 && (y as usize) < GRID_H {
                    let i = (y as usize) * GRID_W + x;
                    if fuel[i] != FuelClass::Water {
                        fuel[i] = FuelClass::Road;
                    }
                }
            }
        }
    }
    // Connecting spur road
    for y in 74..170 {
        let ny = y as f32 / (GRID_H as f32 - 1.0);
        let rx = ((0.48 + 0.05 * (ny * 8.0).sin()) * (GRID_W as f32 - 1.0)).round() as isize;
        for dx in 0..=1 {
            let x = rx + dx;
            if x >= 0 && (x as usize) < GRID_W {
                let i = y * GRID_W + (x as usize);
                if fuel[i] != FuelClass::Water {
                    fuel[i] = FuelClass::Road;
                }
            }
        }
    }

    // 4. Compact settlements near road junctions.
    let settlements = [(118usize, 162usize, 5isize), (176, 78, 4), (62, 174, 4)];
    for (sx, sy, rad) in settlements {
        for dy in -rad..=rad {
            for dx in -rad..=rad {
                if dx * dx + dy * dy <= rad * rad {
                    let x = sx as isize + dx;
                    let y = sy as isize + dy;
                    if x >= 0 && y >= 0 && (x as usize) < GRID_W && (y as usize) < GRID_H {
                        let i = (y as usize) * GRID_W + (x as usize);
                        if fuel[i] != FuelClass::Water {
                            fuel[i] = FuelClass::Settlement;
                        }
                    }
                }
            }
        }
    }

    // 5. Compute fast BFS distance transforms to Road and Settlement.
    let dist_road_m = compute_distance_m(&fuel, |f| f == FuelClass::Road);
    let dist_settlement_m = compute_distance_m(&fuel, |f| f == FuelClass::Settlement);

    // 6. Seed invasive Lantana buffers near lower-elevation roads.
    for i in 0..NUM_CELLS {
        if fuel[i] == FuelClass::Grassland
            && dist_road_m[i] > CELL_SIZE_M * 0.5
            && dist_road_m[i] <= 260.0
            && elev[i] < 2080.0
        {
            fuel[i] = FuelClass::Lantana;
        }
    }
    // Additional Lantana invasion corridor on the southwest slope
    for y in 120..220 {
        for x in 20..105 {
            let i = y * GRID_W + x;
            let patch = ((x as f32 * 0.14).sin() + (y as f32 * 0.11).cos()) > 0.75;
            if fuel[i] == FuelClass::Grassland && patch {
                fuel[i] = FuelClass::Lantana;
            }
        }
    }

    // 7. Compute slope_rad, aspect_rad, lantana_adjacent, and corridor_priority.
    let mut cells = Vec::with_capacity(NUM_CELLS);
    for y in 0..GRID_H {
        for x in 0..GRID_W {
            let i = y * GRID_W + x;
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(GRID_W - 1);
            let yu = y.saturating_sub(1);
            let yd = (y + 1).min(GRID_H - 1);

            let dx_span = ((xr - xl).max(1) as f32) * CELL_SIZE_M;
            let dy_span = ((yd - yu).max(1) as f32) * CELL_SIZE_M;
            let dz_dx = (elev[y * GRID_W + xr] - elev[y * GRID_W + xl]) / dx_span;
            let dz_dy = (elev[yd * GRID_W + x] - elev[yu * GRID_W + x]) / dy_span;
            let grad_mag = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
            let slope_rad = grad_mag.atan().clamp(0.0, 1.45);
            let aspect_rad = if grad_mag > 1e-5 {
                dz_dy.atan2(dz_dx)
            } else {
                0.0
            };

            let mut lantana_adjacent = false;
            let mut priority_adj = false;
            for ny in yu..=yd {
                for nx in xl..=xr {
                    if nx == x && ny == y {
                        continue;
                    }
                    let nf = fuel[ny * GRID_W + nx];
                    if nf == FuelClass::Lantana {
                        lantana_adjacent = true;
                    }
                    if matches!(nf, FuelClass::Settlement | FuelClass::Shola) {
                        priority_adj = true;
                    }
                }
            }

            cells.push(GridCell {
                elevation_m: elev[i],
                slope_rad,
                aspect_rad,
                fuel_type: fuel[i],
                dist_road_m: dist_road_m[i],
                dist_settlement_m: dist_settlement_m[i],
                corridor_priority: if priority_adj { 1.0 } else { 0.4 },
                lantana_adjacent,
            });
        }
    }

    TerrainGrid {
        width: GRID_W,
        height: GRID_H,
        cell_size_m: CELL_SIZE_M,
        crs: SUBTILE_CRS.to_string(),
        cells,
    }
}

fn compute_distance_m(fuel: &[FuelClass], is_target: impl Fn(FuelClass) -> bool) -> Vec<f32> {
    let mut dist = vec![u32::MAX; NUM_CELLS];
    let mut queue = VecDeque::new();

    for (i, &f) in fuel.iter().enumerate() {
        if is_target(f) {
            dist[i] = 0;
            queue.push_back(i);
        }
    }

    while let Some(idx) = queue.pop_front() {
        let x = idx % GRID_W;
        let y = idx / GRID_W;
        let next_d = dist[idx].saturating_add(1);
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < GRID_W && (ny as usize) < GRID_H {
                let ni = (ny as usize) * GRID_W + (nx as usize);
                if next_d < dist[ni] {
                    dist[ni] = next_d;
                    queue.push_back(ni);
                }
            }
        }
    }

    dist.into_iter()
        .map(|d| {
            if d == u32::MAX {
                2000.0
            } else {
                (d as f32 * CELL_SIZE_M).min(10_000.0)
            }
        })
        .collect()
}

/// Loads all `*.json` scenarios from `dir`, falling back to built-in curated
/// scenarios if the directory is missing or empty.
pub fn load_scenarios(dir: impl AsRef<Path>) -> Vec<ScenarioMeta> {
    let dir = dir.as_ref();
    let mut scenarios = Vec::new();

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                match std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|raw| serde_json::from_str::<ScenarioMeta>(&raw).ok())
                {
                    Some(meta) => scenarios.push(meta),
                    None => tracing::warn!(path = %path.display(), "Skipping invalid scenario JSON"),
                }
            }
        }
    }

    if scenarios.is_empty() {
        scenarios = builtin_scenarios();
    } else {
        scenarios.sort_by(|a, b| a.id.cmp(&b.id));
    }
    scenarios
}

pub fn builtin_scenarios() -> Vec<ScenarioMeta> {
    vec![
        ScenarioMeta {
            id: "baseline".to_string(),
            name: "Baseline".to_string(),
            description: "Moderate SW breeze across the illustrative Nilgiris valley floor."
                .to_string(),
            wind_speed_kmh: 18.0,
            wind_dir_deg: 45.0,
            ambient_temp_c: 26.0,
            rel_humidity: 0.30,
            ignitions: vec![[92.0, 148.0, 0.90]],
            fog: FogModeConfig {
                enabled: false,
                visibility_dropout: 0.60,
                humidity_spike: 0.25,
                comms_blackout: false,
                z_fog_base_m: 1600.0,
                z_fog_top_m: 2100.0,
                acoustic_enabled: true,
            },
        },
        ScenarioMeta {
            id: "high_wind".to_string(),
            name: "High Wind Escarpment".to_string(),
            description:
                "Strong upslope wind driving rapid simulated spread toward Shola & settlement buffers."
                    .to_string(),
            wind_speed_kmh: 42.0,
            wind_dir_deg: 35.0,
            ambient_temp_c: 32.0,
            rel_humidity: 0.16,
            ignitions: vec![[76.0, 156.0, 0.95], [148.0, 168.0, 0.85]],
            fog: FogModeConfig {
                enabled: false,
                visibility_dropout: 0.60,
                humidity_spike: 0.25,
                comms_blackout: false,
                z_fog_base_m: 1600.0,
                z_fog_top_m: 2100.0,
                acoustic_enabled: true,
            },
        },
        ScenarioMeta {
            id: "fog_descends".to_string(),
            name: "The Fog Descends".to_string(),
            description:
                "Elevation-band fog occlusion (1600–2100 m), humidity spike, comms blackout, and non-directional acoustic triggers."
                    .to_string(),
            wind_speed_kmh: 24.0,
            wind_dir_deg: 55.0,
            ambient_temp_c: 19.0,
            rel_humidity: 0.42,
            ignitions: vec![[98.0, 140.0, 0.92]],
            fog: FogModeConfig {
                enabled: true,
                visibility_dropout: 0.65,
                humidity_spike: 0.25,
                comms_blackout: true,
                z_fog_base_m: 1600.0,
                z_fog_top_m: 2100.0,
                acoustic_enabled: true,
            },
        },
    ]
}

/// Thread-safe local SQLite persistence (WAL mode, statically bundled).
pub struct LocalStore {
    conn: Mutex<Connection>,
}

impl LocalStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(path).map_err(|e| CoreError::Storage(e.to_string()))?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Self, CoreError> {
        let conn = Connection::open_in_memory().map_err(|e| CoreError::Storage(e.to_string()))?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self, CoreError> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS sim_snapshots (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 tick INTEGER NOT NULL,
                 propensity_source TEXT NOT NULL,
                 ha_protected REAL NOT NULL,
                 ha_uncontrolled REAL NOT NULL,
                 ha_saved REAL NOT NULL,
                 containment_pct REAL NOT NULL,
                 created_at TEXT DEFAULT CURRENT_TIMESTAMP
             );
             CREATE TABLE IF NOT EXISTS alerts (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 tick INTEGER NOT NULL,
                 level TEXT NOT NULL,
                 msg TEXT NOT NULL,
                 created_at TEXT DEFAULT CURRENT_TIMESTAMP
             );
             CREATE TABLE IF NOT EXISTS tactical_deltas (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 sim_tick INTEGER NOT NULL,
                 lamport_ts INTEGER NOT NULL,
                 node_id INTEGER NOT NULL,
                 payload_json TEXT NOT NULL,
                 created_at TEXT DEFAULT CURRENT_TIMESTAMP
             );",
        )
        .map_err(|e| CoreError::Storage(e.to_string()))?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn record_snapshot(
        &self,
        tick: u64,
        source: PropensitySource,
        metrics: &MetricsDto,
    ) -> Result<(), CoreError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CoreError::Storage("database lock poisoned".to_string()))?;
        let source_str = match source {
            PropensitySource::OnnxPipeline => "onnx_pipeline",
            PropensitySource::PureRustFallback => "pure_rust_fallback",
        };
        conn.execute(
            "INSERT INTO sim_snapshots (tick, propensity_source, ha_protected, ha_uncontrolled, ha_saved, containment_pct)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                tick as i64,
                source_str,
                metrics.hectares_burned_protected,
                metrics.hectares_burned_uncontrolled,
                metrics.hectares_saved,
                metrics.containment_pct
            ],
        )
        .map_err(|e| CoreError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn record_alert(&self, tick: u64, level: &str, msg: &str) -> Result<(), CoreError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CoreError::Storage("database lock poisoned".to_string()))?;
        conn.execute(
            "INSERT INTO alerts (tick, level, msg) VALUES (?1, ?2, ?3)",
            params![tick as i64, level, msg],
        )
        .map_err(|e| CoreError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn append_deltas(&self, deltas: &[TacticalDelta]) -> Result<usize, CoreError> {
        if deltas.is_empty() {
            return Ok(0);
        }
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CoreError::Storage("database lock poisoned".to_string()))?;
        let tx = conn
            .transaction()
            .map_err(|e| CoreError::Storage(e.to_string()))?;
        let mut count = 0usize;
        for d in deltas {
            let json = serde_json::to_string(d)
                .map_err(|e| CoreError::Serialization(e.to_string()))?;
            tx.execute(
                "INSERT INTO tactical_deltas (sim_tick, lamport_ts, node_id, payload_json)
                 VALUES (?1, ?2, ?3, ?4)",
                params![d.sim_tick as i64, d.lamport_ts as i64, d.node_id as i64, json],
            )
            .map_err(|e| CoreError::Storage(e.to_string()))?;
            count += 1;
        }
        tx.commit().map_err(|e| CoreError::Storage(e.to_string()))?;
        Ok(count)
    }

    pub fn load_sorted_deltas(&self) -> Result<Vec<TacticalDelta>, CoreError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| CoreError::Storage("database lock poisoned".to_string()))?;
        let mut stmt = conn
            .prepare(
                "SELECT payload_json FROM tactical_deltas
                 ORDER BY sim_tick ASC, lamport_ts ASC, node_id ASC",
            )
            .map_err(|e| CoreError::Storage(e.to_string()))?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| CoreError::Storage(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows.flatten() {
            if let Ok(d) = serde_json::from_str::<TacticalDelta>(&row) {
                out.push(d);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::TacticalAction;

    #[test]
    fn terrain_has_expected_shape_and_classes() {
        let grid = generate_nilgiris_terrain();
        assert_eq!(grid.cells.len(), NUM_CELLS);
        assert!(grid.cells.iter().any(|c| c.fuel_type == FuelClass::Shola));
        assert!(grid.cells.iter().any(|c| c.fuel_type == FuelClass::Lantana));
        assert!(grid.cells.iter().any(|c| c.fuel_type == FuelClass::Water));
        assert!(grid.cells.iter().any(|c| c.fuel_type == FuelClass::Road));
        assert!(grid.cells.iter().any(|c| c.fuel_type == FuelClass::Settlement));
        assert!(grid.cells.iter().all(|c| c.elevation_m.is_finite() && c.slope_rad.is_finite()));
    }

    #[test]
    fn sqlite_wal_store_roundtrips_sorted_deltas() {
        let store = LocalStore::open_in_memory().expect("open in-memory db");
        let deltas = vec![
            TacticalDelta {
                sim_tick: 12,
                lamport_ts: 4,
                node_id: 2,
                action: TacticalAction::Ignite { x: 10, y: 20, intensity: 0.9 },
            },
            TacticalDelta {
                sim_tick: 5,
                lamport_ts: 1,
                node_id: 1,
                action: TacticalAction::SetFog { enabled: true },
            },
        ];
        assert_eq!(store.append_deltas(&deltas).expect("append"), 2);
        let sorted = store.load_sorted_deltas().expect("load");
        assert_eq!(sorted.len(), 2);
        assert_eq!(sorted[0].sim_tick, 5);
        assert_eq!(sorted[1].sim_tick, 12);
    }
}
