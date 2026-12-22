"""Shared cleaning + physics-informed feature code for the Blackout V2 model (training side).

Everything here is deliberately explicit so the Rust runtime
(crates/api-server/src/blackout.rs) reproduces every feature identically.
Only packets with available_step <= cutoff are ever admitted.
"""
import numpy as np
import pandas as pd

GRID = 64
IGN = 2015  # C2015, identical across all three scenarios
DECAY_FAST = 2.0
DECAY_SLOW = 6.0
PRIOR_W = 0.3
FT_TO_M = 0.3048
THERMAL_OK = (-0.1, 1.1)
WIND_MAX_MS = 40.0
TEMP_OK = (-10.0, 60.0)

FEATURES = [
    "rec", "rec_slow", "sw", "sw_slow",
    "hist_mean", "hist_max", "trend", "spread", "cnt_high",
    "nb3", "nb5", "nb7", "nb3_slow", "nbh5", "nbh7", "nbmax3", "nbmax7",
    "up_rec", "up_hist",
    "dist", "dist_over_t", "along", "cross", "cp",
    "fuel", "moist", "slope", "wind", "hum", "temp", "ros_proxy",
]

STAGE2_EXTRA = [
    "pa", "pb", "pa3", "pa7", "pb3", "pb7",
    "pa_up", "pb_up", "edge", "edge_up", "dist_front", "ent_pa",
]

F2 = FEATURES + STAGE2_EXTRA


def load_terrain(d):
    t = pd.read_csv(d + "core_reference/terrain.csv").drop_duplicates("cell_id")
    t["elev_m"] = np.where(t.elevation_unit == "ft", t.elevation * FT_TO_M, t.elevation)
    t["fuel_density"] = t.fuel_density.where(t.fuel_density >= 0)
    for c in ("fuel_density", "fuel_moisture"):
        t[c] = t[c].fillna(t.groupby("land_cover")[c].transform("median"))
    t["idx"] = t.cell_id.str[1:].astype(int)
    t = t.set_index("idx").sort_index()
    assert len(t) == GRID * GRID
    elev = t.elev_m.values.reshape(GRID, GRID)
    gy, gx = np.gradient(elev, 100.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).ravel()
    return pd.DataFrame({
        "burnable": (t.land_cover != "rock").astype(int).values,
        "fuel": t.fuel_density.values,
        "moist": t.fuel_moisture.values,
        "slope": slope,
        "elev": t.elev_m.values,
    })


def clean_thermal(df):
    df = df.drop_duplicates("packet_id").copy()
    v = pd.to_numeric(df.thermal_value, errors="coerce")
    v = v.where(v != -999)
    unit_pct = df.thermal_unit.astype(str).str.lower().str.contains("pct")
    unit_pct = unit_pct | ((~unit_pct) & (v > 1.5))
    v = np.where(unit_pct, v / 100.0, v)
    df["v"] = v
    df = df[df.v.notna() & df.v.between(*THERMAL_OK)].copy()
    df["v"] = df.v.clip(0.0, 1.0)
    qh = pd.to_numeric(df.quality_hint, errors="coerce") if "quality_hint" in df.columns else 0.75
    df["qh"] = pd.Series(qh, index=df.index).fillna(0.75).clip(0.05, 1.0)
    df["cell"] = df.cell_id.str[1:].astype(int)
    return df


def clean_weather(df):
    df = df.drop_duplicates("packet_id").copy()
    for c in ("wind_speed", "wind_from_deg", "temp_c", "humidity_pct"):
        if c in df.columns:
            val = pd.to_numeric(df[c], errors="coerce")
            df[c] = val.where(val != -999)
    ms = np.where(df.speed_unit.astype(str).str.lower() == "km/h", df.wind_speed / 3.6, df.wind_speed)
    df["wind_ms"] = ms
    df.loc[~df.wind_ms.between(0, WIND_MAX_MS), "wind_ms"] = np.nan
    df.loc[~df.wind_from_deg.between(0, 360), "wind_from_deg"] = np.nan
    df.loc[~df.humidity_pct.between(0, 100), "humidity_pct"] = np.nan
    if "temp_c" in df.columns:
        df.loc[~df.temp_c.between(*TEMP_OK), "temp_c"] = np.nan
    else:
        df["temp_c"] = np.nan
    return df


def box(a, k):
    p = np.pad(a, k)
    out = np.zeros_like(a, dtype=np.float64)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out += p[dy:dy + GRID, dx:dx + GRID]
    return out


def box_max(a, k):
    p = np.pad(a, k)
    out = np.zeros_like(a, dtype=np.float64)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out = np.maximum(out, p[dy:dy + GRID, dx:dx + GRID])
    return out


def upwind_pool(arr2d, ux, uy, steps=(1.0, 2.0, 3.0)):
    ys, xs = np.mgrid[0:GRID, 0:GRID]
    out = np.zeros_like(arr2d, dtype=np.float64)
    for s in steps:
        sx = np.clip(np.round(xs - ux * s).astype(int), 0, GRID - 1)
        sy = np.clip(np.round(ys - uy * s).astype(int), 0, GRID - 1)
        out += arr2d[sy, sx]
    return out / len(steps)


def front_distance(Ga, thr=0.45):
    """Exact Euclidean distance (cells, capped at 30.0) to nearest cell with Ga >= thr."""
    from scipy.ndimage import distance_transform_edt
    front = Ga >= thr
    if not front.any():
        return np.full((GRID, GRID), 30.0, dtype=np.float64)
    return np.minimum(distance_transform_edt(~front), 30.0)


def weather_state(w, cp):
    """Arrival-filtered weather: median speed/RH/temp + circular mean for wind_from_deg."""
    for win in (3, 12):
        a = w[(w.available_step <= cp) & (w.event_step >= cp - win)]
        if a.wind_ms.notna().any() or a.humidity_pct.notna().any():
            break

    def med(col, default):
        x = a[col].dropna()
        return float(x.median()) if len(x) else default

    ws = med("wind_ms", 5.0)
    hum = med("humidity_pct", 50.0)
    temp = med("temp_c", 25.0)
    degs = a.wind_from_deg.dropna().values
    if len(degs):
        rads = np.radians(degs)
        fd = float(np.degrees(np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads)))) % 360.0)
    else:
        fd = 90.0
    return ws, fd, hum, temp


def features_at(cp, th, wx, static):
    """Leak-free Stage-1 feature table using quality_hint × multi-timescale recency."""
    a = th[th.available_step <= cp]
    n = GRID * GRID
    age = (cp - a.event_step.values).clip(min=0)
    q = a.qh.values
    cell = a.cell.values
    v = a.v.values

    w_fast = q * np.exp(-age / DECAY_FAST)
    w_slow = q * np.exp(-age / DECAY_SLOW)
    n_fast = np.bincount(cell, w_fast * v, n)
    s_fast = np.bincount(cell, w_fast, n)
    n_slow = np.bincount(cell, w_slow * v, n)
    s_slow = np.bincount(cell, w_slow, n)
    n_hist = np.bincount(cell, q * v, n)
    s_hist = np.bincount(cell, q, n)

    rec = n_fast / (s_fast + PRIOR_W)
    rec_slow = n_slow / (s_slow + PRIOR_W)
    hist_mean = n_hist / (s_hist + PRIOR_W)
    trend = rec - hist_mean

    hmax = np.zeros(n, dtype=np.float64)
    np.maximum.at(hmax, cell, v * np.minimum(1.0, q / 0.6))
    m2 = np.bincount(cell, q * v * v, n)
    spread = np.sqrt(np.maximum(m2 / (s_hist + 1e-9) - (n_hist / (s_hist + 1e-9)) ** 2, 0.0)) * (s_hist > 0)
    cnt_high = np.bincount(cell, (v > 0.5).astype(np.float64) * w_slow, n)

    G = lambda x: x.reshape(GRID, GRID)
    nb3 = box(G(n_fast), 1) / (box(G(s_fast), 1) + PRIOR_W)
    nb5 = box(G(n_fast), 2) / (box(G(s_fast), 2) + PRIOR_W)
    nb7 = box(G(n_fast), 3) / (box(G(s_fast), 3) + PRIOR_W)
    nb3_slow = box(G(n_slow), 1) / (box(G(s_slow), 1) + PRIOR_W)
    nbh5 = box(G(n_hist), 2) / (box(G(s_hist), 2) + PRIOR_W)
    nbh7 = box(G(n_hist), 3) / (box(G(s_hist), 3) + PRIOR_W)
    nbmax3 = box_max(G(hmax), 1)
    nbmax7 = box_max(G(hmax), 3)

    ws, fd, hum, temp = wx
    to = np.radians(fd + 180.0)
    ux, uy = np.sin(to), -np.cos(to)
    up_rec = upwind_pool(nb3_slow, ux, uy, (1.0, 2.0, 3.0))
    up_hist = upwind_pool(G(hist_mean), ux, uy, (1.0, 2.0, 3.0, 4.0))

    ys, xs = np.divmod(np.arange(n), GRID)
    dx = xs - IGN % GRID
    dy = ys - IGN // GRID
    dist = np.hypot(dx, dy)
    along = dx * ux + dy * uy
    cross = np.abs(-dx * uy + dy * ux)
    fuel = static.fuel.values
    moist = static.moist.values
    slope = static.slope.values
    ros_proxy = fuel * (1.0 + 0.15 * ws) / (moist + 0.08)

    f = pd.DataFrame({
        "rec": rec, "rec_slow": rec_slow, "sw": s_fast, "sw_slow": s_slow,
        "hist_mean": hist_mean, "hist_max": hmax, "trend": trend, "spread": spread,
        "cnt_high": cnt_high,
        "nb3": nb3.ravel(), "nb5": nb5.ravel(), "nb7": nb7.ravel(),
        "nb3_slow": nb3_slow.ravel(), "nbh5": nbh5.ravel(), "nbh7": nbh7.ravel(),
        "nbmax3": nbmax3.ravel(), "nbmax7": nbmax7.ravel(),
        "up_rec": up_rec.ravel(), "up_hist": up_hist.ravel(),
        "dist": dist, "dist_over_t": dist / max(cp, 1),
        "along": along, "cross": cross, "cp": float(cp),
        "fuel": fuel, "moist": moist, "slope": slope,
        "wind": ws, "hum": hum / 100.0, "temp": temp, "ros_proxy": ros_proxy,
    })
    return f[FEATURES], (ux, uy)


def export_gbdt(clf, feat_names):
    """Export a binary sklearn GradientBoostingClassifier to a compact pure-JSON representation."""
    init_p = float(clf.init_.class_prior_[1])
    init_p = float(np.clip(init_p, 1e-6, 1.0 - 1e-6))
    init_logit = float(np.log(init_p / (1.0 - init_p)))
    trees = []
    for est in clf.estimators_[:, 0]:
        tr = est.tree_
        trees.append({
            "feature": [int(x) for x in tr.feature.tolist()],
            "threshold": [round(float(x), 7) for x in tr.threshold.tolist()],
            "left": [int(x) for x in tr.children_left.tolist()],
            "right": [int(x) for x in tr.children_right.tolist()],
            "value": [round(float(x), 7) for x in tr.value[:, 0, 0].tolist()],
        })
    return {
        "features": list(feat_names),
        "init_logit": round(init_logit, 8),
        "learning_rate": float(clf.learning_rate),
        "trees": trees,
    }
