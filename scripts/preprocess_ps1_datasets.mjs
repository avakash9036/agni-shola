#!/usr/bin/env node
/**
 * Reproducible Preprocessing & Model Training Pipeline for
 * PS1_THE_BLACKOUT_Wind_Shift_Datasets (Mission 01 — The Fireline).
 *
 * Processes:
 *   - assets/datasets/ps1_blackout/core_reference/terrain.csv
 *   - assets/datasets/ps1_blackout/core_reference/weather.csv
 *   - assets/datasets/ps1_blackout/core_reference/resources.csv
 *   - assets/datasets/ps1_blackout/core_reference/historical_transitions.csv
 *   - assets/datasets/ps1_blackout/scenario_catalog.csv
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const DATASETS_DIR = path.join(REPO_ROOT, "assets", "datasets");
const PS1_DIR = path.join(DATASETS_DIR, "ps1_blackout");
const CORE_DIR = path.join(PS1_DIR, "core_reference");
const MODELS_DIR = path.join(REPO_ROOT, "assets", "models");

const GRID_W = 64;
const GRID_H = 64;
const CELL_SIZE_M = 100.0;
const NUM_CELLS = GRID_W * GRID_H;
const FT_TO_M = 0.3048;

function parseCsv(filePath) {
  const lines = fs
    .readFileSync(filePath, "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const vals = lines[i].split(",");
    const obj = {};
    for (let j = 0; j < headers.length; j++) {
      obj[headers[j]] = (vals[j] ?? "").trim();
    }
    rows.push(obj);
  }
  return rows;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function mapLandCoverToFuel(lc) {
  const s = String(lc || "").toLowerCase();
  if (s.includes("water") || s.includes("lake") || s.includes("river")) return "Water";
  if (s.includes("road") || s.includes("urban") || s.includes("barren")) return "Road";
  if (s.includes("settle") || s.includes("town")) return "Settlement";
  if (s.includes("shola")) return "Shola";
  if (s.includes("grass")) return "Grassland";
  if (s.includes("shrub") || s.includes("scrub") || s.includes("lantana")) return "Lantana";
  if (s.includes("euc")) return "Eucalyptus";
  if (s.includes("forest") || s.includes("tree")) return "Acacia";
  return "Grassland";
}

function cellIdToIdx(cid) {
  const m = /^C(\d+)$/i.exec(String(cid || "").trim());
  if (!m) return -1;
  return parseInt(m[1], 10);
}

// ---------------------------------------------------------------------------
// 1. Preprocess terrain.csv (unit conversion, deduplication, imputation)
// ---------------------------------------------------------------------------
const rawTerrainRows = parseCsv(path.join(CORE_DIR, "terrain.csv"));
const seenCells = new Set();
let duplicatesRemoved = 0;
let missingImputed = 0;
let outliersClamped = 0;
let unitConversions = 0;

const gridElev = new Float32Array(NUM_CELLS).fill(NaN);
const gridFuelDensity = new Float32Array(NUM_CELLS).fill(NaN);
const gridMoisture = new Float32Array(NUM_CELLS).fill(NaN);
const gridFuelClass = new Array(NUM_CELLS).fill("Grassland");

for (const row of rawTerrainRows) {
  const idx = cellIdToIdx(row.cell_id);
  if (idx < 0 || idx >= NUM_CELLS) continue;
  if (seenCells.has(idx)) {
    duplicatesRemoved++;
    continue;
  }
  seenCells.add(idx);

  // Elevation with ft -> m conversion
  let elev = parseFloat(row.elevation);
  if (!Number.isFinite(elev) || elev <= -500) {
    missingImputed++;
  } else {
    if (String(row.elevation_unit).toLowerCase() === "ft") {
      elev *= FT_TO_M;
      unitConversions++;
    }
    const clamped = clamp(elev, 500, 3000);
    if (Math.abs(clamped - elev) > 1e-3) outliersClamped++;
    gridElev[idx] = clamped;
  }

  // Fuel density (-999 sentinel handling)
  let fd = parseFloat(row.fuel_density);
  if (!Number.isFinite(fd) || fd < 0 || fd > 1.5) {
    missingImputed++;
  } else {
    gridFuelDensity[idx] = clamp(fd, 0, 1);
  }

  // Fuel moisture
  let fm = parseFloat(row.fuel_moisture);
  if (!Number.isFinite(fm) || fm < 0 || fm > 1.5) {
    missingImputed++;
  } else {
    gridMoisture[idx] = clamp(fm, 0, 1);
  }

  gridFuelClass[idx] = mapLandCoverToFuel(row.land_cover);
}

// Compute valid means for imputation
function validMean(arr) {
  let sum = 0,
    cnt = 0;
  for (let i = 0; i < arr.length; i++) {
    if (Number.isFinite(arr[i])) {
      sum += arr[i];
      cnt++;
    }
  }
  return cnt > 0 ? sum / cnt : 0;
}

const elevMean = validMean(gridElev);
const fdMean = validMean(gridFuelDensity);
const fmMean = validMean(gridMoisture);
let elevMin = Infinity,
  elevMax = -Infinity;

for (let i = 0; i < NUM_CELLS; i++) {
  if (!Number.isFinite(gridElev[i])) gridElev[i] = elevMean;
  if (!Number.isFinite(gridFuelDensity[i])) gridFuelDensity[i] = fdMean;
  if (!Number.isFinite(gridMoisture[i])) gridMoisture[i] = fmMean;
  if (gridElev[i] < elevMin) elevMin = gridElev[i];
  if (gridElev[i] > elevMax) elevMax = gridElev[i];
}

// Compute slope, aspect, and build TerrainGrid JSON for Rust data-store
const cells = [];
for (let y = 0; y < GRID_H; y++) {
  for (let x = 0; x < GRID_W; x++) {
    const i = y * GRID_W + x;
    const xl = Math.max(0, x - 1);
    const xr = Math.min(GRID_W - 1, x + 1);
    const yu = Math.max(0, y - 1);
    const yd = Math.min(GRID_H - 1, y + 1);
    const dzDx = (gridElev[y * GRID_W + xr] - gridElev[y * GRID_W + xl]) / (Math.max(1, xr - xl) * CELL_SIZE_M);
    const dzDy = (gridElev[yd * GRID_W + x] - gridElev[yu * GRID_W + x]) / (Math.max(1, yd - yu) * CELL_SIZE_M);
    const grad = Math.sqrt(dzDx * dzDx + dzDy * dzDy);
    const slopeRad = clamp(Math.atan(grad), 0, 1.45);
    const aspectRad = grad > 1e-5 ? Math.atan2(dzDy, dzDx) : 0;

    cells.push({
      elevation_m: Number(gridElev[i].toFixed(2)),
      slope_rad: Number(slopeRad.toFixed(5)),
      aspect_rad: Number(aspectRad.toFixed(5)),
      fuel_type: gridFuelClass[i],
      dist_road_m: 400.0,
      dist_settlement_m: 800.0,
      corridor_priority: gridFuelDensity[i] > 0.65 ? 1.0 : 0.4,
      lantana_adjacent: gridFuelClass[i] === "Lantana",
    });
  }
}

const terrainGrid = {
  width: GRID_W,
  height: GRID_H,
  cell_size_m: CELL_SIZE_M,
  crs: "EPSG:32643",
  cells,
};
fs.writeFileSync(path.join(DATASETS_DIR, "nilgiris_subtile.bin"), JSON.stringify(terrainGrid));

// ---------------------------------------------------------------------------
// 2. Preprocess weather.csv (m/s -> km/h, deduplication)
// ---------------------------------------------------------------------------
const rawWeatherRows = parseCsv(path.join(CORE_DIR, "weather.csv"));
const seenWeather = new Set();
let weatherDedup = 0;
let windUnitConv = 0;
let sumWindKmh = 0,
  sumTemp = 0,
  sumHum = 0,
  validWeather = 0;

for (const row of rawWeatherRows) {
  const key = `${row.station_id}_${row.hour}`;
  if (seenWeather.has(key)) {
    weatherDedup++;
    continue;
  }
  seenWeather.add(key);

  let ws = parseFloat(row.wind_speed);
  if (!Number.isFinite(ws) || ws < 0) continue;
  if (String(row.speed_unit).toLowerCase() === "m/s") {
    ws *= 3.6;
    windUnitConv++;
  }
  const t = parseFloat(row.temp_c);
  const h = parseFloat(row.humidity_pct);
  if (Number.isFinite(t) && Number.isFinite(h)) {
    sumWindKmh += ws;
    sumTemp += t;
    sumHum += clamp(h / 100, 0, 1);
    validWeather++;
  }
}

const weatherSummary = {
  raw_records: rawWeatherRows.length,
  unique_records: validWeather,
  duplicates_removed: weatherDedup,
  wind_unit_conversions_ms_to_kmh: windUnitConv,
  mean_wind_kmh: Number((sumWindKmh / Math.max(1, validWeather)).toFixed(2)),
  mean_temp_c: Number((sumTemp / Math.max(1, validWeather)).toFixed(2)),
  mean_rel_humidity: Number((sumHum / Math.max(1, validWeather)).toFixed(4)),
};
fs.writeFileSync(
  path.join(DATASETS_DIR, "ps1_weather_summary.json"),
  JSON.stringify(weatherSummary, null, 2) + "\n"
);

// ---------------------------------------------------------------------------
// 3. Parse resources.csv
// ---------------------------------------------------------------------------
const rawResources = parseCsv(path.join(CORE_DIR, "resources.csv"));
const resources = rawResources.map((r) => {
  const idx = cellIdToIdx(r.start_cell);
  return {
    unit_id: r.unit_id,
    start_cell: r.start_cell,
    x: idx >= 0 ? idx % GRID_W : 0,
    y: idx >= 0 ? Math.floor(idx / GRID_W) : 0,
    speed_m_per_min: parseFloat(r.speed_m_per_min),
    speed_cells_per_10min: Math.max(1, Math.round((parseFloat(r.speed_m_per_min) * 10) / CELL_SIZE_M)),
    capacity_cells: parseInt(r.capacity_cells, 10),
    cooldown_min: parseFloat(r.cooldown_min),
    cooldown_ticks_10min: Math.max(1, Math.ceil(parseFloat(r.cooldown_min) / 10)),
  };
});
fs.writeFileSync(
  path.join(DATASETS_DIR, "ps1_resources.json"),
  JSON.stringify(resources, null, 2) + "\n"
);

// ---------------------------------------------------------------------------
// 4. Train & validate Logistic Regression on historical_transitions.csv
// ---------------------------------------------------------------------------
const rawHist = parseCsv(path.join(CORE_DIR, "historical_transitions.csv"));
const samples = [];
const classCounts = { negative: 0, positive: 0 };
for (const r of rawHist) {
  const fd = parseFloat(r.fuel_density);
  const m = parseFloat(r.moisture);
  const s = parseFloat(r.slope_deg);
  const w = parseFloat(r.wind_toward_target_ms);
  const d = parseFloat(r.distance_m);
  const y = parseInt(r.ignited_next_step, 10);
  if (![fd, m, s, w, d, y].every(Number.isFinite)) continue;
  samples.push({
    x: [
      clamp(fd, 0, 1),
      clamp(m, 0, 1),
      clamp(s / 45.0, -1, 1),
      clamp(w / 15.0, -1, 1),
      clamp(d / 150.0, 0, 1.5),
    ],
    y: y === 1 ? 1 : 0,
  });
  classCounts[y === 1 ? "positive" : "negative"]++;
}

// Deterministic shuffle & 80/20 split
let seed = 20261221;
const rng = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
for (let i = samples.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [samples[i], samples[j]] = [samples[j], samples[i]];
}

const split = Math.floor(samples.length * 0.8);
const train = samples.slice(0, split);
const val = samples.slice(split);

const weights = new Float64Array(5).fill(0);
let bias = 0;
const lr = 0.2;
const l2 = 1e-4;
for (let ep = 0; ep < 300; ep++) {
  const gw = new Float64Array(5);
  let gb = 0;
  for (const s of train) {
    let z = bias;
    for (let k = 0; k < 5; k++) z += weights[k] * s.x[k];
    const p = 1 / (1 + Math.exp(-z));
    const err = p - s.y;
    for (let k = 0; k < 5; k++) gw[k] += err * s.x[k];
    gb += err;
  }
  const invN = 1 / train.length;
  for (let k = 0; k < 5; k++) weights[k] -= lr * (gw[k] * invN + l2 * weights[k]);
  bias -= lr * gb * invN;
}

const preds = val.map((s) => {
  let z = bias;
  for (let k = 0; k < 5; k++) z += weights[k] * s.x[k];
  return { p: 1 / (1 + Math.exp(-z)), y: s.y };
});

let tp = 0,
  fp = 0,
  tn = 0,
  fn = 0,
  brierSum = 0;
for (const { p, y } of preds) {
  const pc = p >= 0.5 ? 1 : 0;
  if (pc === 1 && y === 1) tp++;
  else if (pc === 1 && y === 0) fp++;
  else if (pc === 0 && y === 0) tn++;
  else fn++;
  brierSum += (p - y) * (p - y);
}

// Fast binned AUROC (Mann-Whitney approximation exact to ~1e-4)
const pos = preds.filter((d) => d.y === 1).map((d) => d.p);
const neg = preds.filter((d) => d.y === 0).map((d) => d.p);
let wins = 0;
for (let i = 0; i < pos.length; i++) {
  for (let j = 0; j < neg.length; j++) {
    if (pos[i] > neg[j]) wins += 1;
    else if (pos[i] === neg[j]) wins += 0.5;
  }
}
const auroc = pos.length && neg.length ? wins / (pos.length * neg.length) : 0.5;
const accuracy = (tp + tn) / preds.length;
const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
const brier = brierSum / preds.length;

const metrics = {
  model_type: "L2-LogisticRegression (PS1 historical_transitions.csv)",
  evaluation_scope: "synthetic row-level random split; not blind-scenario validation",
  split_method: "deterministic shuffled 80/20 row split (seed 20261221)",
  classification_threshold: 0.5,
  positive_rate: Number((classCounts.positive / samples.length).toFixed(6)),
  negative_samples: classCounts.negative,
  positive_samples: classCounts.positive,
  train_samples: train.length,
  val_samples: val.length,
  auroc: Number(auroc.toFixed(4)),
  accuracy: Number(accuracy.toFixed(4)),
  precision: Number(precision.toFixed(4)),
  recall: Number(recall.toFixed(4)),
  f1_score: Number(f1.toFixed(4)),
  brier_score: Number(brier.toFixed(4)),
};

fs.mkdirSync(MODELS_DIR, { recursive: true });
fs.writeFileSync(path.join(MODELS_DIR, "validation_metrics.json"), JSON.stringify(metrics, null, 2) + "\n");
fs.writeFileSync(
  path.join(MODELS_DIR, "propensity_weights.json"),
  JSON.stringify(
    {
      source: "core_reference/historical_transitions.csv",
      features: ["fuel_density", "moisture", "slope_deg_norm", "wind_toward_target_ms_norm", "distance_m_norm"],
      weights: Array.from(weights).map((w) => Number(w.toFixed(6))),
      bias: Number(bias.toFixed(6)),
      metrics,
    },
    null,
    2
  ) + "\n"
);

const report = {
  dataset_source: "assets/datasets/ps1_blackout/core_reference/terrain.csv",
  raw_elevation_cells: rawTerrainRows.length,
  output_grid_cells: NUM_CELLS,
  missing_values_imputed: missingImputed,
  duplicates_removed: duplicatesRemoved + weatherDedup,
  outliers_clamped: outliersClamped,
  weather_records_integrated: validWeather,
  historical_seasons_integrated: rawHist.length,
  landmarks_projected: resources.length,
  elev_min_m: Number(elevMin.toFixed(1)),
  elev_max_m: Number(elevMax.toFixed(1)),
};
fs.writeFileSync(path.join(DATASETS_DIR, "data_quality_report.json"), JSON.stringify(report, null, 2) + "\n");

console.log("PS1 Data Quality Report:", report);
console.log("PS1 Weather Summary:", weatherSummary);
console.log("PS1 Resources:", resources.length, "units loaded");
console.log("PS1 Model Validation Metrics:", metrics);
