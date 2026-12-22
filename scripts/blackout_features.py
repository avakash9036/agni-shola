"""Shared cleaning + feature code for the Blackout model (training side).

Everything here is deliberately simple so the Rust runtime
(crates/api-server/src/blackout.rs) can reproduce it exactly.
Only packets with available_step <= cutoff are ever used.
"""
import numpy as np
import pandas as pd

GRID = 64
IGN = 2015  # C2015, same for all three scenarios
DECAY_TAU = 2.0       # steps; evidence half-life ~1.4 steps
PRIOR_W = 0.3         # shrinkage toward "no fire" for sparse cells
FT_TO_M = 0.3048
THERMAL_OK = (-0.1, 1.1)   # after unit normalisation; outside = sensor artefact
WIND_MAX_MS = 40.0

FEATURES = [
    "rec", "sw", "hist_mean", "hist_max", "spread",
    "nb3", "nb7", "nbh7", "nbmax7",
    "dist", "dist_over_t", "along", "cross", "cp",
    "fuel", "moist", "slope", "wind", "hum",
]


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
        "fuel": t.fuel_density.values, "moist": t.fuel_moisture.values,
        "slope": slope, "elev": t.elev_m.values,
    })


def clean_thermal(df):
    df = df.drop_duplicates("packet_id").copy()
    v = df.thermal_value.where(df.thermal_value != -999)
    unit_pct = df.thermal_unit.str.lower().str.contains("pct")
    # fraction-labelled values that are clearly percentages (>1.5) are re-labelled
    unit_pct = unit_pct | ((~unit_pct) & (v > 1.5))
    v = np.where(unit_pct, v / 100.0, v)
    df["v"] = v
    df = df[df.v.notna() & df.v.between(*THERMAL_OK)].copy()
    df["v"] = df.v.clip(0, 1)
    df["cell"] = df.cell_id.str[1:].astype(int)
    return df


def clean_weather(df):
    df = df.drop_duplicates("packet_id").copy()
    for c in ("wind_speed", "wind_from_deg", "temp_c", "humidity_pct"):
        df[c] = df[c].where(df[c] != -999)
    ms = np.where(df.speed_unit.str.lower() == "km/h", df.wind_speed / 3.6, df.wind_speed)
    df["wind_ms"] = ms
    df.loc[~df.wind_ms.between(0, WIND_MAX_MS), "wind_ms"] = np.nan
    df.loc[~df.wind_from_deg.between(0, 360), "wind_from_deg"] = np.nan
    df.loc[~df.humidity_pct.between(0, 100), "humidity_pct"] = np.nan
    return df


def box(a, k):
    """Sum over (2k+1)^2 window, zero padded."""
    p = np.pad(a, k)
    out = np.zeros_like(a)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out += p[dy:dy + GRID, dx:dx + GRID]
    return out


def box_max(a, k):
    p = np.pad(a, k)
    out = np.zeros_like(a)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out = np.maximum(out, p[dy:dy + GRID, dx:dx + GRID])
    return out


def source_weights(thermal_by_scn, truth):
    """Reliability weight per source from CAL01: (AUC-0.5)*2 on affected_now, floor 0.05."""
    from sklearn.metrics import roc_auc_score
    t = thermal_by_scn
    rows = []
    for cp in sorted(truth.cutoff_step.unique()):
        a = t[(t.available_step <= cp) & (t.event_step >= cp - 3)]
        x = truth[truth.cutoff_step == cp].set_index("cell")
        rows.append(a.assign(aff=a.cell.map(x.affected_now)))
    a = pd.concat(rows)
    w = {}
    for s, g in a.groupby("source_id"):
        w[s] = max(0.05, 2 * (roc_auc_score(g.aff, g.v) - 0.5))
    m = max(w.values())
    return {k: round(v / m, 4) for k, v in w.items()}


def weather_state(w, cp):
    """Median of valid readings in the last 3 steps (widen to 12 if empty)."""
    for win in (3, 12):
        a = w[(w.available_step <= cp) & (w.event_step >= cp - win)]
        if a.wind_ms.notna().any() or a.humidity_pct.notna().any():
            break
    def med(c, default):
        x = a[c].dropna()
        return float(x.median()) if len(x) else default
    return med("wind_ms", 5.0), med("wind_from_deg", 90.0), med("humidity_pct", 50.0)


def features_at(cp, th, wx, static, rel):
    a = th[th.available_step <= cp]
    n = GRID * GRID
    age = (cp - a.event_step.values).clip(min=0)
    r = a.source_id.map(rel).fillna(0.3).values
    w = r * np.exp(-age / DECAY_TAU)
    cell = a.cell.values
    v = a.v.values
    num = np.bincount(cell, w * v, n)
    sw = np.bincount(cell, w, n)
    rec = num / (sw + PRIOR_W)
    hn = np.bincount(cell, r * v, n)
    hw = np.bincount(cell, r, n)
    hist_mean = hn / (hw + PRIOR_W)
    hmax = np.zeros(n)
    np.maximum.at(hmax, cell, v * np.minimum(1.0, r / 0.5))
    m2 = np.bincount(cell, r * v * v, n)
    spread = np.sqrt(np.maximum(m2 / (hw + 1e-9) - (hn / (hw + 1e-9)) ** 2, 0)) * (hw > 0)
    G = lambda x: x.reshape(GRID, GRID)
    nb3 = box(G(num), 1) / (box(G(sw), 1) + PRIOR_W)
    nb7 = box(G(num), 3) / (box(G(sw), 3) + PRIOR_W)
    nbh7 = box(G(hn), 3) / (box(G(hw), 3) + PRIOR_W)
    nbmax7 = box_max(G(hmax), 3)
    wind, from_deg, hum = wx
    ys, xs = np.divmod(np.arange(n), GRID)
    dx = xs - IGN % GRID
    dy = ys - IGN // GRID
    dist = np.hypot(dx, dy)
    # wind blows TOWARD from_deg+180; compass: 0=N (up = -y), 90=E (+x)
    to = np.radians(from_deg + 180.0)
    ux, uy = np.sin(to), -np.cos(to)
    along = dx * ux + dy * uy
    cross = np.abs(-dx * uy + dy * ux)
    f = pd.DataFrame({
        "rec": rec, "sw": sw, "hist_mean": hist_mean, "hist_max": hmax, "spread": spread,
        "nb3": nb3.ravel(), "nb7": nb7.ravel(), "nbh7": nbh7.ravel(), "nbmax7": nbmax7.ravel(),
        "dist": dist, "dist_over_t": dist / max(cp, 1), "along": along, "cross": cross,
        "cp": float(cp), "fuel": static.fuel.values, "moist": static.moist.values,
        "slope": static.slope.values, "wind": wind, "hum": hum / 100.0,
    })
    return f[FEATURES]
