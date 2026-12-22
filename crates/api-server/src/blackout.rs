//! Offline Blackout V2 forecaster (The Blackout bonus mission).
//!
//! Pipeline per (scenario, checkpoint):
//!   1. Admit only packets with `available_step <= cutoff` (event_step is measurement time and only ages evidence).
//!   2. Clean: blanks / -999 sentinels, duplicate packet ids, unit mix-ups, out-of-range artefacts,
//!      plus `quality_hint` and `temp_c` validation.
//!   3. Reconstruct the hidden state: quality- and multi-timescale recency-weighted evidence per cell,
//!      isotropic & upwind directional spatial pooling, source-disagreement detection, circular wind mean,
//!      plus terrain / wind / Rothermel-proxy / distance-from-ignition geometry.
//!   4. Two-stage L2-LogisticRegression + compact GBDT blend executed in 100% pure Rust (zero runtime Python).
//! Weights and trees come from `scripts/blackout_train.py` (CAL01 only, strict LOCO CV).
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

const G: usize = 64;
const N: usize = G * G;
const IGN: usize = 2015; // C2015, identical in all three scenarios
const FRACTION_LABEL_MAX: f64 = 1.5;
const THERMAL_MIN: f64 = -0.1;
const THERMAL_MAX: f64 = 1.1;
const WIND_MAX_MS: f64 = 40.0;
const TEMP_MIN_C: f64 = -10.0;
const TEMP_MAX_C: f64 = 60.0;
const CONFLICT_SPREAD: f64 = 0.25;

// ---------------------------------------------------------------- output types
#[derive(Debug, Clone, Serialize)]
pub struct BlackoutResult {
    pub disclaimer: &'static str,
    pub protocol: &'static str,
    pub model: String,
    pub out_of_sample_validation: serde_json::Value,
    pub scenarios: Vec<ScenarioResult>,
}
#[derive(Debug, Clone, Serialize)]
pub struct ScenarioResult {
    pub scenario_id: String,
    pub split: String,
    pub data_quality: DataQuality,
    pub checkpoints: Vec<CheckpointResult>,
}
#[derive(Debug, Clone, Serialize, Default)]
pub struct DataQuality {
    pub thermal_rows: usize,
    pub thermal_duplicates_removed: usize,
    pub thermal_missing_or_sentinel: usize,
    pub thermal_unit_relabelled: usize,
    pub thermal_out_of_range: usize,
    pub thermal_kept: usize,
    pub weather_rows: usize,
    pub weather_duplicates_removed: usize,
    pub weather_invalid_fields_masked: usize,
}
#[derive(Debug, Clone, Serialize)]
pub struct CheckpointResult {
    pub cutoff_step: u32,
    pub cutoff_minute: u32,
    pub usable_thermal_packets: usize,
    pub usable_weather_packets: usize,
    pub sources_reporting: usize,
    pub cells_with_evidence: usize,
    pub conflicting_cells: usize,
    pub wind_ms: f64,
    pub wind_from_deg: f64,
    pub humidity_pct: f64,
    pub temp_c: f64,
    pub metrics_are_in_sample: bool,
    pub now: Option<NowMetrics>,
    pub horizons: Vec<HorizonResult>,
    pub predictions: Vec<CellPrediction>,
}
#[derive(Debug, Clone, Serialize)]
pub struct CellPrediction {
    pub cell_id: String,
    pub active_probability: f64,
    pub cumulative_affected_probability: f64,
    pub cumulative_affected_30m_probability: f64,
    pub cumulative_affected_60m_probability: f64,
    pub new_spread_30m_probability: f64,
    pub new_spread_60m_probability: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct NowMetrics {
    pub active_burning: BinaryMetrics,
    pub affected_now: BinaryMetrics,
}
#[derive(Debug, Clone, Serialize)]
pub struct HorizonResult {
    pub horizon_min: u32,
    pub horizon_steps: u32,
    pub cumulative_affected: Option<BinaryMetrics>,
    pub new_spread: Option<BinaryMetrics>,
}
#[derive(Debug, Clone, Serialize, Default)]
pub struct BinaryMetrics {
    pub evaluated_cells: usize,
    pub threshold: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub accuracy: f64,
    pub brier: f64,
    pub positives: usize,
    pub predicted_positive: usize,
}

// ---------------------------------------------------------------- model files
#[derive(Deserialize)]
struct Lin {
    features: Vec<String>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>,
    intercept: f64,
}
#[derive(Deserialize)]
struct Tree {
    feature: Vec<i32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    value: Vec<f64>,
}
#[derive(Deserialize)]
struct Gbdt {
    features: Vec<String>,
    init_logit: f64,
    learning_rate: f64,
    trees: Vec<Tree>,
}
#[derive(Deserialize)]
struct BlendHead {
    alpha: f64,
    lr: Lin,
    gbdt: Gbdt,
}
#[derive(Deserialize)]
struct Stage1 {
    affected_now: BlendHead,
    active_now: BlendHead,
}
#[derive(Deserialize)]
struct Stage2 {
    new_30m: BlendHead,
    new_60m: BlendHead,
}
#[derive(Deserialize)]
struct Model {
    decay_fast: f64,
    decay_slow: f64,
    prior_w: f64,
    thresholds: HashMap<String, f64>,
    stage1: Stage1,
    stage2: Stage2,
}
#[derive(Deserialize)]
struct Static {
    burnable: Vec<u8>,
    fuel: Vec<f64>,
    moist: Vec<f64>,
    slope: Vec<f64>,
}

type Cols = HashMap<&'static str, Vec<f64>>;

#[inline]
fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Lin {
    fn predict(&self, cols: &Cols) -> Result<Vec<f64>, String> {
        let mut refs = Vec::with_capacity(self.features.len());
        for f in &self.features {
            refs.push(cols.get(f.as_str()).ok_or_else(|| format!("model feature '{f}' not computed"))?);
        }
        Ok((0..N)
            .map(|i| {
                let mut z = self.intercept;
                for (k, col) in refs.iter().enumerate() {
                    z += self.coef[k] * (col[i] - self.mean[k]) / self.scale[k];
                }
                sigmoid(z)
            })
            .collect())
    }
}

impl Gbdt {
    fn predict(&self, cols: &Cols) -> Result<Vec<f64>, String> {
        let mut refs = Vec::with_capacity(self.features.len());
        for f in &self.features {
            refs.push(cols.get(f.as_str()).ok_or_else(|| format!("gbdt feature '{f}' not computed"))?);
        }
        Ok((0..N)
            .map(|i| {
                let mut logit = self.init_logit;
                for tr in &self.trees {
                    let mut node = 0usize;
                    while tr.left[node] != -1 {
                        let feat = tr.feature[node] as usize;
                        // Match sklearn float32 split comparison semantics closely
                        if refs[feat][i] <= tr.threshold[node] {
                            node = tr.left[node] as usize;
                        } else {
                            node = tr.right[node] as usize;
                        }
                    }
                    logit += self.learning_rate * tr.value[node];
                }
                sigmoid(logit)
            })
            .collect())
    }
}

impl BlendHead {
    fn predict(&self, cols: &Cols) -> Result<Vec<f64>, String> {
        let pl = self.lr.predict(cols)?;
        let pg = self.gbdt.predict(cols)?;
        let a = self.alpha;
        Ok((0..N).map(|i| (a * pl[i] + (1.0 - a) * pg[i]).clamp(0.0, 1.0)).collect())
    }
}

// ---------------------------------------------------------------- tolerant CSV
struct Table {
    idx: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}
impl Table {
    fn load(path: &Path) -> Result<Table, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut lines = raw.lines();
        let head = lines.next().ok_or_else(|| format!("{}: empty CSV", path.display()))?;
        let idx = head
            .split(',')
            .enumerate()
            .map(|(i, h)| (h.trim().trim_matches('"').to_owned(), i))
            .collect();
        let rows = lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split(',').map(|f| f.trim().trim_matches('"').to_owned()).collect())
            .collect();
        Ok(Table { idx, rows })
    }
    fn col(&self, name: &str) -> Result<usize, String> {
        self.idx.get(name).copied().ok_or_else(|| format!("missing column '{name}'"))
    }
}
fn txt(r: &[String], i: usize) -> &str {
    r.get(i).map(String::as_str).unwrap_or("")
}
fn num(r: &[String], i: usize) -> Option<f64> {
    txt(r, i).parse::<f64>().ok().filter(|v| v.is_finite())
}
fn cell_no(s: &str) -> Option<usize> {
    s.strip_prefix('C')?.parse::<usize>().ok().filter(|c| *c < N)
}

// ---------------------------------------------------------------- cleaned packets
struct Thermal {
    source: String,
    event: i64,
    avail: i64,
    cell: usize,
    v: f64,
    qh: f64,
}
struct Weather {
    event: i64,
    avail: i64,
    wind_ms: Option<f64>,
    from_deg: Option<f64>,
    hum: Option<f64>,
    temp_c: Option<f64>,
}

fn clean_thermal(t: &Table, q: &mut HashMap<String, DataQuality>) -> Result<HashMap<String, Vec<Thermal>>, String> {
    let (s, id, src, ev, av, ce, tv, tu) = (
        t.col("scenario_id")?,
        t.col("packet_id")?,
        t.col("source_id")?,
        t.col("event_step")?,
        t.col("available_step")?,
        t.col("cell_id")?,
        t.col("thermal_value")?,
        t.col("thermal_unit")?,
    );
    let qh_col = t.idx.get("quality_hint").copied();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: HashMap<String, Vec<Thermal>> = HashMap::new();
    for r in &t.rows {
        let dq = q.entry(txt(r, s).to_owned()).or_default();
        dq.thermal_rows += 1;
        if !seen.insert(txt(r, id).to_owned()) {
            dq.thermal_duplicates_removed += 1;
            continue;
        }
        let (Some(cell), Some(event), Some(avail)) = (cell_no(txt(r, ce)), num(r, ev), num(r, av)) else {
            dq.thermal_missing_or_sentinel += 1;
            continue;
        };
        let Some(mut v) = num(r, tv).filter(|v| *v != -999.0) else {
            dq.thermal_missing_or_sentinel += 1;
            continue;
        };
        let pct = txt(r, tu).to_lowercase().contains("pct");
        let relabel = !pct && v > FRACTION_LABEL_MAX;
        if relabel {
            dq.thermal_unit_relabelled += 1;
        }
        if pct || relabel {
            v /= 100.0;
        }
        if !(THERMAL_MIN..=THERMAL_MAX).contains(&v) {
            dq.thermal_out_of_range += 1;
            continue;
        }
        let qh = qh_col.and_then(|ci| num(r, ci)).unwrap_or(0.75).clamp(0.05, 1.0);
        dq.thermal_kept += 1;
        out.entry(txt(r, s).to_owned()).or_default().push(Thermal {
            source: txt(r, src).to_owned(),
            event: event as i64,
            avail: avail as i64,
            cell,
            v: v.clamp(0.0, 1.0),
            qh,
        });
    }
    Ok(out)
}

fn clean_weather(t: &Table, q: &mut HashMap<String, DataQuality>) -> Result<HashMap<String, Vec<Weather>>, String> {
    let (s, id, ev, av, ws, un, wd, hm) = (
        t.col("scenario_id")?,
        t.col("packet_id")?,
        t.col("event_step")?,
        t.col("available_step")?,
        t.col("wind_speed")?,
        t.col("speed_unit")?,
        t.col("wind_from_deg")?,
        t.col("humidity_pct")?,
    );
    let tc_col = t.idx.get("temp_c").copied();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: HashMap<String, Vec<Weather>> = HashMap::new();
    for r in &t.rows {
        let dq = q.entry(txt(r, s).to_owned()).or_default();
        dq.weather_rows += 1;
        if !seen.insert(txt(r, id).to_owned()) {
            dq.weather_duplicates_removed += 1;
            continue;
        }
        let (Some(event), Some(avail)) = (num(r, ev), num(r, av)) else {
            continue;
        };
        let ok = |v: Option<f64>| v.filter(|x| *x != -999.0);
        let kmh = txt(r, un).eq_ignore_ascii_case("km/h");
        let wind = ok(num(r, ws)).map(|w| if kmh { w / 3.6 } else { w }).filter(|w| (0.0..=WIND_MAX_MS).contains(w));
        let dir = ok(num(r, wd)).filter(|d| (0.0..=360.0).contains(d));
        let hum = ok(num(r, hm)).filter(|h| (0.0..=100.0).contains(h));
        let temp_c = tc_col.and_then(|ci| ok(num(r, ci))).filter(|x| (TEMP_MIN_C..=TEMP_MAX_C).contains(x));
        dq.weather_invalid_fields_masked +=
            [wind.is_none(), dir.is_none(), hum.is_none(), tc_col.is_some() && temp_c.is_none()]
                .iter()
                .filter(|b| **b)
                .count();
        out.entry(txt(r, s).to_owned()).or_default().push(Weather {
            event: event as i64,
            avail: avail as i64,
            wind_ms: wind,
            from_deg: dir,
            hum,
            temp_c,
        });
    }
    Ok(out)
}

fn median(mut v: Vec<f64>, default: f64) -> f64 {
    if v.is_empty() {
        return default;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn circular_mean_deg(degs: &[f64], default: f64) -> f64 {
    if degs.is_empty() {
        return default;
    }
    let (mut s, mut c) = (0.0, 0.0);
    for &d in degs {
        let r = d.to_radians();
        s += r.sin();
        c += r.cos();
    }
    (s / degs.len() as f64).atan2(c / degs.len() as f64).to_degrees().rem_euclid(360.0)
}

/// Arrival-filtered weather: median speed/RH/temp + circular mean for wind_from_deg.
fn weather_state(w: &[Weather], cp: i64) -> (f64, f64, f64, f64) {
    let pick = |win: i64| -> Vec<&Weather> { w.iter().filter(|p| p.avail <= cp && p.event >= cp - win).collect() };
    let mut a = pick(3);
    if !a.iter().any(|p| p.wind_ms.is_some() || p.hum.is_some()) {
        a = pick(12);
    }
    let dirs: Vec<f64> = a.iter().filter_map(|p| p.from_deg).collect();
    (
        median(a.iter().filter_map(|p| p.wind_ms).collect(), 5.0),
        circular_mean_deg(&dirs, 90.0),
        median(a.iter().filter_map(|p| p.hum).collect(), 50.0),
        median(a.iter().filter_map(|p| p.temp_c).collect(), 25.0),
    )
}

// ---------------------------------------------------------------- spatial helpers
fn box_sum(a: &[f64], k: usize) -> Vec<f64> {
    let mut o = vec![0.0; N];
    for y in 0..G {
        for x in 0..G {
            let mut s = 0.0;
            for yy in y.saturating_sub(k)..=(y + k).min(G - 1) {
                for xx in x.saturating_sub(k)..=(x + k).min(G - 1) {
                    s += a[yy * G + xx];
                }
            }
            o[y * G + x] = s;
        }
    }
    o
}
fn box_max(a: &[f64], k: usize) -> Vec<f64> {
    let mut o = vec![0.0f64; N];
    for y in 0..G {
        for x in 0..G {
            let mut m = 0.0f64;
            for yy in y.saturating_sub(k)..=(y + k).min(G - 1) {
                for xx in x.saturating_sub(k)..=(x + k).min(G - 1) {
                    m = m.max(a[yy * G + xx]);
                }
            }
            o[y * G + x] = m;
        }
    }
    o
}
fn upwind_pool(a: &[f64], ux: f64, uy: f64, steps: &[f64]) -> Vec<f64> {
    let mut o = vec![0.0; N];
    let inv = 1.0 / steps.len() as f64;
    for y in 0..G {
        for x in 0..G {
            let mut sum = 0.0;
            for &s in steps {
                let sx = (x as f64 - ux * s).round().clamp(0.0, (G - 1) as f64) as usize;
                let sy = (y as f64 - uy * s).round().clamp(0.0, (G - 1) as f64) as usize;
                sum += a[sy * G + sx];
            }
            o[y * G + x] = sum * inv;
        }
    }
    o
}
fn front_distance(pa: &[f64], thr: f64) -> Vec<f64> {
    let front: Vec<(isize, isize)> = (0..N)
        .filter(|&i| pa[i] >= thr)
        .map(|i| ((i % G) as isize, (i / G) as isize))
        .collect();
    if front.is_empty() {
        return vec![30.0; N];
    }
    let mut out = vec![30.0; N];
    for y in 0..G {
        for x in 0..G {
            let mut best_sq = 900i32;
            let (xi, yi) = (x as isize, y as isize);
            for &(fx, fy) in &front {
                let dx = (xi - fx) as i32;
                let dy = (yi - fy) as i32;
                let d2 = dx * dx + dy * dy;
                if d2 < best_sq {
                    best_sq = d2;
                }
            }
            out[y * G + x] = (best_sq as f64).sqrt().min(30.0);
        }
    }
    out
}

struct Evidence {
    cols: Cols,
    ux: f64,
    uy: f64,
    cells_with_evidence: usize,
    conflicting_cells: usize,
    sources: usize,
    usable_packets: usize,
}

fn reconstruct(th: &[Thermal], cp: i64, wx: (f64, f64, f64, f64), st: &Static, m: &Model) -> Evidence {
    let (mut n_fast, mut s_fast) = (vec![0.0; N], vec![0.0; N]);
    let (mut n_slow, mut s_slow) = (vec![0.0; N], vec![0.0; N]);
    let (mut n_hist, mut s_hist) = (vec![0.0; N], vec![0.0; N]);
    let (mut m2, mut hmax, mut cnt_high) = (vec![0.0; N], vec![0.0f64; N], vec![0.0; N]);
    let mut seen_src: HashSet<&str> = HashSet::new();
    let mut usable = 0usize;

    for p in th.iter().filter(|p| p.avail <= cp) {
        usable += 1;
        seen_src.insert(&p.source);
        let q = p.qh;
        let age = (cp - p.event).max(0) as f64;
        let wf = q * (-age / m.decay_fast).exp();
        let ws = q * (-age / m.decay_slow).exp();
        n_fast[p.cell] += wf * p.v;
        s_fast[p.cell] += wf;
        n_slow[p.cell] += ws * p.v;
        s_slow[p.cell] += ws;
        n_hist[p.cell] += q * p.v;
        s_hist[p.cell] += q;
        m2[p.cell] += q * p.v * p.v;
        hmax[p.cell] = hmax[p.cell].max(p.v * (q / 0.6).min(1.0));
        if p.v > 0.5 {
            cnt_high[p.cell] += ws;
        }
    }

    let pw = m.prior_w;
    let rec: Vec<f64> = (0..N).map(|i| n_fast[i] / (s_fast[i] + pw)).collect();
    let rec_slow: Vec<f64> = (0..N).map(|i| n_slow[i] / (s_slow[i] + pw)).collect();
    let hist_mean: Vec<f64> = (0..N).map(|i| n_hist[i] / (s_hist[i] + pw)).collect();
    let trend: Vec<f64> = (0..N).map(|i| rec[i] - hist_mean[i]).collect();
    let spread: Vec<f64> = (0..N)
        .map(|i| {
            if s_hist[i] > 0.0 {
                let mu = n_hist[i] / (s_hist[i] + 1e-9);
                (m2[i] / (s_hist[i] + 1e-9) - mu * mu).max(0.0).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let nb = |a: &[f64], b: &[f64], k: usize| -> Vec<f64> {
        let (sa, sb) = (box_sum(a, k), box_sum(b, k));
        (0..N).map(|i| sa[i] / (sb[i] + pw)).collect()
    };
    let nb3_slow = nb(&n_slow, &s_slow, 1);

    let (wind, from_deg, hum, temp) = wx;
    let to = (from_deg + 180.0).to_radians();
    let (ux, uy) = (to.sin(), -to.cos());
    let up_rec = upwind_pool(&nb3_slow, ux, uy, &[1.0, 2.0, 3.0]);
    let up_hist = upwind_pool(&hist_mean, ux, uy, &[1.0, 2.0, 3.0, 4.0]);

    let (ix, iy) = ((IGN % G) as f64, (IGN / G) as f64);
    let (mut dist, mut dot, mut along, mut cross, mut ros_proxy) =
        (vec![0.0; N], vec![0.0; N], vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let (dx, dy) = ((i % G) as f64 - ix, (i / G) as f64 - iy);
        dist[i] = dx.hypot(dy);
        dot[i] = dist[i] / (cp.max(1) as f64);
        along[i] = dx * ux + dy * uy;
        cross[i] = (-dx * uy + dy * ux).abs();
        ros_proxy[i] = st.fuel[i] * (1.0 + 0.15 * wind) / (st.moist[i] + 0.08);
    }

    let mut cols: Cols = HashMap::new();
    cols.insert("rec", rec);
    cols.insert("rec_slow", rec_slow);
    cols.insert("sw", s_fast.clone());
    cols.insert("sw_slow", s_slow);
    cols.insert("hist_mean", hist_mean);
    cols.insert("hist_max", hmax.clone());
    cols.insert("trend", trend);
    cols.insert("spread", spread.clone());
    cols.insert("cnt_high", cnt_high);
    cols.insert("nb3", nb(&n_fast, &s_fast, 1));
    cols.insert("nb5", nb(&n_fast, &s_fast, 2));
    cols.insert("nb7", nb(&n_fast, &s_fast, 3));
    cols.insert("nb3_slow", nb3_slow);
    cols.insert("nbh5", nb(&n_hist, &s_hist, 2));
    cols.insert("nbh7", nb(&n_hist, &s_hist, 3));
    cols.insert("nbmax3", box_max(&hmax, 1));
    cols.insert("nbmax7", box_max(&hmax, 3));
    cols.insert("up_rec", up_rec);
    cols.insert("up_hist", up_hist);
    cols.insert("dist", dist);
    cols.insert("dist_over_t", dot);
    cols.insert("along", along);
    cols.insert("cross", cross);
    cols.insert("cp", vec![cp as f64; N]);
    cols.insert("fuel", st.fuel.clone());
    cols.insert("moist", st.moist.clone());
    cols.insert("slope", st.slope.clone());
    cols.insert("wind", vec![wind; N]);
    cols.insert("hum", vec![hum / 100.0; N]);
    cols.insert("temp", vec![temp; N]);
    cols.insert("ros_proxy", ros_proxy);

    let cells_with_evidence = (0..N).filter(|&i| s_hist[i] > 0.0).count();
    let conflicting_cells = (0..N).filter(|&i| spread[i] > CONFLICT_SPREAD).count();
    Evidence {
        cols,
        ux,
        uy,
        cells_with_evidence,
        conflicting_cells,
        sources: seen_src.len(),
        usable_packets: usable,
    }
}

// ---------------------------------------------------------------- scoring
fn score(rows: &[(f64, bool)], thr: f64) -> BinaryMetrics {
    let (mut tp, mut fp, mut tn, mut fn_) = (0usize, 0usize, 0usize, 0usize);
    let mut brier = 0.0;
    for (p, y) in rows {
        brier += (p - if *y { 1.0 } else { 0.0 }).powi(2);
        match (*p >= thr, *y) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
    }
    let n = rows.len().max(1) as f64;
    let pr = tp as f64 / (tp + fp).max(1) as f64;
    let re = tp as f64 / (tp + fn_).max(1) as f64;
    BinaryMetrics {
        evaluated_cells: rows.len(),
        threshold: thr,
        precision: pr,
        recall: re,
        f1: if pr + re > 0.0 { 2.0 * pr * re / (pr + re) } else { 0.0 },
        accuracy: (tp + tn) as f64 / n,
        brier: brier / n,
        positives: tp + fn_,
        predicted_positive: tp + fp,
    }
}

#[derive(Clone, Copy)]
struct Truth {
    burning: bool,
    affected: bool,
    new3: bool,
    new6: bool,
    burnable: bool,
}

fn read_json<T: for<'de> Deserialize<'de>>(p: &Path) -> Result<T, String> {
    let raw = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", p.display()))
}

// ---------------------------------------------------------------- entry point
pub fn evaluate(dir: &Path) -> Result<BlackoutResult, String> {
    let models = dir.join("../../models");
    let model: Model = read_json(&models.join("blackout_model.json"))?;
    let st: Static = read_json(&models.join("blackout_static.json"))?;
    if st.burnable.len() != N || st.fuel.len() != N || st.moist.len() != N || st.slope.len() != N {
        return Err("blackout_static.json must hold 4096 cells".into());
    }
    let cv: serde_json::Value = read_json(&models.join("blackout_cv_metrics.json")).unwrap_or(serde_json::Value::Null);

    let catalog = Table::load(&dir.join("scenario_catalog.csv"))?;
    let cps = Table::load(&dir.join("checkpoints.csv"))?;
    let mut quality: HashMap<String, DataQuality> = HashMap::new();
    let thermal = clean_thermal(&Table::load(&dir.join("thermal_packets.csv"))?, &mut quality)?;
    let weather = clean_weather(&Table::load(&dir.join("weather_packets.csv"))?, &mut quality)?;

    let mut truth: HashMap<(u32, usize), Truth> = HashMap::new();
    if let Ok(t) = Table::load(&dir.join("calibration_truth.csv")) {
        let (cs, ce, bn, af, n3, n6, bu) = (
            t.col("cutoff_step")?,
            t.col("cell_id")?,
            t.col("burning_now")?,
            t.col("affected_now")?,
            t.col("new_affected_3")?,
            t.col("new_affected_6")?,
            t.col("burnable")?,
        );
        let flag = |r: &[String], i: usize| num(r, i).map(|v| v >= 0.5).unwrap_or(false);
        for r in &t.rows {
            if let (Some(step), Some(cell)) = (num(r, cs), cell_no(txt(r, ce))) {
                truth.insert(
                    (step as u32, cell),
                    Truth {
                        burning: flag(r, bn),
                        affected: flag(r, af),
                        new3: flag(r, n3),
                        new6: flag(r, n6),
                        burnable: flag(r, bu),
                    },
                );
            }
        }
    }
    let thr = |k: &str| *model.thresholds.get(k).unwrap_or(&0.5);
    let (c_scn, c_split) = (catalog.col("scenario_id")?, catalog.col("split")?);
    let (p_scn, p_step, p_min, p_h1, p_h2) = (
        cps.col("scenario_id")?,
        cps.col("cutoff_step")?,
        cps.col("cutoff_minute")?,
        cps.col("forecast_horizon_steps_1")?,
        cps.col("forecast_horizon_steps_2")?,
    );
    let empty_t: Vec<Thermal> = Vec::new();
    let empty_w: Vec<Weather> = Vec::new();

    let mut scenarios = Vec::new();
    for row in &catalog.rows {
        let (id, split) = (txt(row, c_scn).to_owned(), txt(row, c_split).to_owned());
        let th = thermal.get(&id).unwrap_or(&empty_t);
        let wx = weather.get(&id).unwrap_or(&empty_w);
        let mut checkpoints = Vec::new();
        for cp in cps.rows.iter().filter(|r| txt(r, p_scn) == id) {
            let cutoff = num(cp, p_step).ok_or("bad cutoff_step")? as u32;
            let (h1, h2) = (num(cp, p_h1).unwrap_or(3.0) as u32, num(cp, p_h2).unwrap_or(6.0) as u32);
            let wstate = weather_state(wx, cutoff as i64);
            let ev = reconstruct(th, cutoff as i64, wstate, &st, &model);

            // Stage 1: L2-LogReg + compact GBDT blend
            let mut pa = model.stage1.affected_now.predict(&ev.cols)?;
            let mut pb = model.stage1.active_now.predict(&ev.cols)?;
            for i in 0..N {
                if st.burnable[i] == 0 {
                    pa[i] = 0.0;
                    pb[i] = 0.0;
                }
            }

            // Stage 2: front-aware & wind-directional spread features
            let (ga3, ga7, gb3, gb7) = (box_sum(&pa, 1), box_sum(&pa, 3), box_sum(&pb, 1), box_sum(&pb, 3));
            let pa_up = upwind_pool(&pa, ev.ux, ev.uy, &[1.0, 2.0, 3.0]);
            let pb_up = upwind_pool(&pb, ev.ux, ev.uy, &[1.0, 2.0, 3.0]);
            let dtf = front_distance(&pa, 0.45);
            let ent_pa: Vec<f64> = (0..N)
                .map(|i| {
                    let p = pa[i].clamp(1e-4, 1.0 - 1e-4);
                    -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
                })
                .collect();

            let mut cols = ev.cols;
            cols.insert("pa", pa.clone());
            cols.insert("pb", pb.clone());
            cols.insert("pa3", ga3.iter().map(|v| v / 9.0).collect());
            cols.insert("pa7", ga7.iter().map(|v| v / 49.0).collect());
            cols.insert("pb3", gb3.iter().map(|v| v / 9.0).collect());
            cols.insert("pb7", gb7.iter().map(|v| v / 49.0).collect());
            cols.insert("pa_up", pa_up.clone());
            cols.insert("pb_up", pb_up);
            cols.insert("edge", (0..N).map(|i| ga3[i] / 9.0 * (1.0 - pa[i])).collect());
            cols.insert("edge_up", (0..N).map(|i| pa_up[i] * (1.0 - pa[i])).collect());
            cols.insert("dist_front", dtf);
            cols.insert("ent_pa", ent_pa);

            let mut n30 = model.stage2.new_30m.predict(&cols)?;
            let mut n60 = model.stage2.new_60m.predict(&cols)?;
            for i in 0..N {
                if st.burnable[i] == 0 {
                    n30[i] = 0.0;
                    n60[i] = 0.0;
                }
                n60[i] = n60[i].max(n30[i]);
            }

            let predictions: Vec<CellPrediction> = (0..N)
                .map(|i| CellPrediction {
                    cell_id: format!("C{i:04}"),
                    active_probability: pb[i],
                    cumulative_affected_probability: pa[i],
                    cumulative_affected_30m_probability: (pa[i] + n30[i]).min(1.0),
                    cumulative_affected_60m_probability: (pa[i] + n60[i]).min(1.0),
                    new_spread_30m_probability: n30[i],
                    new_spread_60m_probability: n60[i],
                })
                .collect();

            let (mut now, mut horizons) = (None, Vec::new());
            if split == "calibration" {
                let rows = |f: &dyn Fn(&CellPrediction, &Truth) -> (f64, bool)| -> Vec<(f64, bool)> {
                    (0..N)
                        .filter_map(|i| truth.get(&(cutoff, i)).filter(|t| t.burnable).map(|t| f(&predictions[i], t)))
                        .collect()
                };
                now = Some(NowMetrics {
                    active_burning: score(&rows(&|p, t| (p.active_probability, t.burning)), thr("active_now")),
                    affected_now: score(&rows(&|p, t| (p.cumulative_affected_probability, t.affected)), thr("affected_now")),
                });
                for (mins, steps) in [(30u32, h1), (60u32, h2)] {
                    let is30 = mins == 30;
                    horizons.push(HorizonResult {
                        horizon_min: mins,
                        horizon_steps: steps,
                        cumulative_affected: Some(score(
                            &rows(&|p, t| {
                                if is30 {
                                    (p.cumulative_affected_30m_probability, t.affected || t.new3)
                                } else {
                                    (p.cumulative_affected_60m_probability, t.affected || t.new6)
                                }
                            }),
                            thr("affected_now"),
                        )),
                        new_spread: Some(score(
                            &rows(&|p, t| {
                                if is30 {
                                    (p.new_spread_30m_probability, t.new3)
                                } else {
                                    (p.new_spread_60m_probability, t.new6)
                                }
                            }),
                            thr(if is30 { "new_30m" } else { "new_60m" }),
                        )),
                    });
                }
            } else {
                for (mins, steps) in [(30u32, h1), (60u32, h2)] {
                    horizons.push(HorizonResult {
                        horizon_min: mins,
                        horizon_steps: steps,
                        cumulative_affected: None,
                        new_spread: None,
                    });
                }
            }
            checkpoints.push(CheckpointResult {
                cutoff_step: cutoff,
                cutoff_minute: num(cp, p_min).unwrap_or(cutoff as f64 * 10.0) as u32,
                usable_thermal_packets: ev.usable_packets,
                usable_weather_packets: wx.iter().filter(|p| p.avail <= cutoff as i64).count(),
                sources_reporting: ev.sources,
                cells_with_evidence: ev.cells_with_evidence,
                conflicting_cells: ev.conflicting_cells,
                wind_ms: wstate.0,
                wind_from_deg: wstate.1,
                humidity_pct: wstate.2,
                temp_c: wstate.3,
                metrics_are_in_sample: split == "calibration",
                now,
                horizons,
                predictions,
            });
        }
        scenarios.push(ScenarioResult {
            scenario_id: id.clone(),
            split,
            data_quality: quality.get(&id).cloned().unwrap_or_default(),
            checkpoints,
        });
    }
    Ok(BlackoutResult {
        disclaimer: "Synthetic benchmark only; not for operational firefighting.",
        protocol: "Packets are admitted only if available_step <= cutoff_step; event_step only ages evidence. Weights/trees are fitted on CAL01 only (zero global source-weight leakage), so CAL01 metrics in this report are IN-SAMPLE: use out_of_sample_validation (strict LOCO CV) for honest numbers. BLIND01/BLIND02 have no labels, so no blind scores exist.",
        model: "two-stage L2-LogisticRegression + compact GBDT blend with quality_hint weighting, circular wind mean, upwind directional pooling, and front-distance geometry (scripts/blackout_train.py)".into(),
        out_of_sample_validation: cv,
        scenarios,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/datasets/ps1_blackout")
    }

    #[test]
    fn dirty_csv_does_not_abort_and_counts_are_reported() {
        let r = evaluate(&dataset()).expect("evaluate must survive blanks, -999 and duplicates");
        assert_eq!(r.scenarios.len(), 3);
        for s in &r.scenarios {
            assert!(s.data_quality.thermal_missing_or_sentinel > 0);
            assert!(s.data_quality.thermal_duplicates_removed > 0);
            assert_eq!(s.checkpoints.len(), 5);
        }
    }

    #[test]
    fn probabilities_are_valid_and_horizons_monotone() {
        let r = evaluate(&dataset()).unwrap();
        let mut blind_rows = 0usize;
        for s in &r.scenarios {
            for c in &s.checkpoints {
                assert_eq!(c.predictions.len(), N);
                if s.split == "blind" {
                    blind_rows += c.predictions.len();
                }
                for p in &c.predictions {
                    for v in [
                        p.active_probability,
                        p.cumulative_affected_probability,
                        p.cumulative_affected_30m_probability,
                        p.cumulative_affected_60m_probability,
                        p.new_spread_30m_probability,
                        p.new_spread_60m_probability,
                    ] {
                        assert!((0.0..=1.0).contains(&v) && v.is_finite());
                    }
                    assert!(p.new_spread_60m_probability >= p.new_spread_30m_probability);
                    assert!(p.cumulative_affected_60m_probability >= p.cumulative_affected_30m_probability - 1e-12);
                }
            }
        }
        assert_eq!(blind_rows, 2 * 5 * N, "BLIND01 + BLIND02 must produce 40,960 rows");
    }

    #[test]
    fn late_arriving_packets_cannot_leak_into_a_checkpoint() {
        let m: Model = read_json(&dataset().join("../../models/blackout_model.json")).unwrap();
        let st: Static = read_json(&dataset().join("../../models/blackout_static.json")).unwrap();
        let mk = |avail| Thermal { source: "DRONE_A".into(), event: 10, avail, cell: 2015, v: 1.0, qh: 0.9 };
        let wx = (5.0, 90.0, 50.0, 25.0);
        let none = reconstruct(&[mk(40)], 30, wx, &st, &m);
        let some = reconstruct(&[mk(30)], 30, wx, &st, &m);
        assert_eq!(none.usable_packets, 0);
        assert_eq!(none.cells_with_evidence, 0);
        assert_eq!(some.usable_packets, 1);
    }

    #[test]
    fn circular_wind_mean_handles_north_wraparound() {
        let m = circular_mean_deg(&[355.0, 5.0], 90.0);
        assert!(m < 1.0 || m > 359.0, "expected ~0 deg, got {m}");
    }
}
