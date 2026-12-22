"""Train the Blackout V2 forecaster (L2-LogReg + compact GBDT blend) on CAL01
and export exact pure-JSON weights/trees for the offline Rust runtime.

Usage (repo root):  python scripts/blackout_train.py
Writes:
  - assets/models/blackout_model.json
  - assets/models/blackout_static.json
  - assets/models/blackout_cv_metrics.json

Validation = strict leave-one-checkpoint-out on CAL01 (zero label leakage:
no global source_weights fitted across held-out checkpoints).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from blackout_features import (
    DECAY_FAST,
    DECAY_SLOW,
    F2,
    FEATURES,
    GRID,
    PRIOR_W,
    box,
    clean_thermal,
    clean_weather,
    export_gbdt,
    features_at,
    front_distance,
    load_terrain,
    upwind_pool,
    weather_state,
)

D = "assets/datasets/ps1_blackout/"
CPS = [18, 30, 42, 54, 66]

BLEND_ALPHA = {
    "affected_now": 0.50,
    "active_now": 0.40,
    "new_30m": 0.50,
    "new_60m": 0.50,
}

make_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=2000))
make_gb = lambda: GradientBoostingClassifier(
    n_estimators=45,
    max_depth=3,
    learning_rate=0.10,
    max_features="sqrt",
    random_state=42,
)


def dump_lr(m, feats):
    sc, lr = m[0], m[1]
    return {
        "features": list(feats),
        "mean": [round(float(x), 8) for x in sc.mean_.tolist()],
        "scale": [round(float(x), 8) for x in sc.scale_.tolist()],
        "coef": [round(float(x), 8) for x in lr.coef_[0].tolist()],
        "intercept": round(float(lr.intercept_[0]), 8),
    }


def add_stage2(df, pa, pb, ux, uy):
    Ga = np.zeros((GRID, GRID), dtype=np.float64)
    Gb = np.zeros((GRID, GRID), dtype=np.float64)
    idx = df.index.values
    Ga.ravel()[idx] = pa
    Gb.ravel()[idx] = pb
    pa3 = box(Ga, 1) / 9.0
    pa7 = box(Ga, 3) / 49.0
    pb3 = box(Gb, 1) / 9.0
    pb7 = box(Gb, 3) / 49.0
    pa_up = upwind_pool(Ga, ux, uy, (1.0, 2.0, 3.0))
    pb_up = upwind_pool(Gb, ux, uy, (1.0, 2.0, 3.0))
    dtf = front_distance(Ga, 0.45)
    r, k = np.divmod(idx, GRID)
    out = df.copy()
    out["pa"] = pa
    out["pb"] = pb
    out["pa3"] = pa3[r, k]
    out["pa7"] = pa7[r, k]
    out["pb3"] = pb3[r, k]
    out["pb7"] = pb7[r, k]
    out["pa_up"] = pa_up[r, k]
    out["pb_up"] = pb_up[r, k]
    out["edge"] = out["pa3"] * (1.0 - pa)
    out["edge_up"] = out["pa_up"] * (1.0 - pa)
    out["dist_front"] = dtf[r, k]
    pa_c = np.clip(pa, 1e-4, 1.0 - 1e-4)
    out["ent_pa"] = -(pa_c * np.log2(pa_c) + (1.0 - pa_c) * np.log2(1.0 - pa_c))
    return out


def fit_blend(df, feats, col, alpha):
    lr = make_lr().fit(df[feats], df[col])
    gb = make_gb().fit(df[feats], df[col])
    return lr, gb, alpha


def pred_blend(model_tuple, df, feats):
    lr, gb, alpha = model_tuple
    return alpha * lr.predict_proba(df[feats])[:, 1] + (1.0 - alpha) * gb.predict_proba(df[feats])[:, 1]


def best_thr(y, p):
    best = (0.0, 0.5)
    for t in np.linspace(0.05, 0.90, 86):
        pr = p >= t
        tp = int((pr & (y == 1)).sum())
        P = tp / max(int(pr.sum()), 1)
        R = tp / max(int(y.sum()), 1)
        f1 = 2.0 * P * R / max(P + R, 1e-9)
        if f1 > best[0]:
            best = (float(f1), float(t))
    return best


def main():
    st = load_terrain(D)
    th = clean_thermal(pd.read_csv(D + "thermal_packets.csv"))
    wx = clean_weather(pd.read_csv(D + "weather_packets.csv"))
    tr = pd.read_csv(D + "calibration_truth.csv")
    tr["cell"] = tr.cell_id.str[1:].astype(int)
    c = th[th.scenario_id == "CAL01"]
    w = wx[wx.scenario_id == "CAL01"]
    burn_idx = np.where(st.burnable.values == 1)[0]

    rows = []
    wind_uv = {}
    for cp in CPS:
        f, uv = features_at(cp, c, weather_state(w, cp), st)
        wind_uv[cp] = uv
        x = tr[tr.cutoff_step == cp].set_index("cell").sort_index()
        for h in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
            f[h] = x[h].values
        f["cpk"] = cp
        rows.append(f.iloc[burn_idx])
    A = pd.concat(rows)

    def build_oof_stage2(d):
        parts = []
        for k in sorted(d.cpk.unique()):
            t_in, t_val = d[d.cpk != k], d[d.cpk == k]
            la = make_lr().fit(t_in[FEATURES], t_in["affected_now"])
            lb = make_lr().fit(t_in[FEATURES], t_in["burning_now"])
            ux, uy = wind_uv[int(k)]
            parts.append(add_stage2(t_val, la.predict_proba(t_val[FEATURES])[:, 1], lb.predict_proba(t_val[FEATURES])[:, 1], ux, uy))
        return pd.concat(parts)

    # Strict leave-one-checkpoint-out CV
    heads = {
        "active_now": ("burning_now", 1),
        "affected_now": ("affected_now", 1),
        "new_30m": ("new_affected_3", 2),
        "new_60m": ("new_affected_6", 2),
    }
    oof = {k: [] for k in heads}
    for cp in CPS:
        trn, te = A[A.cpk != cp], A[A.cpk == cp]
        ma = fit_blend(trn, FEATURES, "affected_now", BLEND_ALPHA["affected_now"])
        mb = fit_blend(trn, FEATURES, "burning_now", BLEND_ALPHA["active_now"])
        pa_te = pred_blend(ma, te, FEATURES)
        pb_te = pred_blend(mb, te, FEATURES)
        oof["affected_now"].append(pd.DataFrame({"y": te["affected_now"].values, "p": pa_te, "cp": cp}))
        oof["active_now"].append(pd.DataFrame({"y": te["burning_now"].values, "p": pb_te, "cp": cp}))
        ux, uy = wind_uv[cp]
        te2 = add_stage2(te, pa_te, pb_te, ux, uy)
        trn2 = build_oof_stage2(trn)
        for name in ("new_30m", "new_60m"):
            col = heads[name][0]
            mh = fit_blend(trn2, F2, col, BLEND_ALPHA[name])
            oof[name].append(pd.DataFrame({"y": te[col].values, "p": pred_blend(mh, te2, F2), "cp": cp}))

    cv, thr = {}, {}
    for name in heads:
        d = pd.concat(oof[name])
        f1, t = best_thr(d.y.values, d.p.values)
        thr[name] = round(float(t), 2)
        pr = d.p >= t
        tp = int((pr & (d.y == 1)).sum())
        cv[name] = {
            "auroc": round(float(roc_auc_score(d.y, d.p)), 4),
            "avg_precision": round(float(average_precision_score(d.y, d.p)), 4),
            "brier": round(float(brier_score_loss(d.y, d.p)), 4),
            "threshold": thr[name],
            "precision": round(tp / max(int(pr.sum()), 1), 4),
            "recall": round(tp / max(int(d.y.sum()), 1), 4),
            "f1": round(float(f1), 4),
            "positives": int(d.y.sum()),
            "f1_per_checkpoint": {int(k): round(best_thr(g.y.values, g.p.values)[0], 3) for k, g in d.groupby("cp")},
        }
        print(f"{name:13s} AUROC={cv[name]['auroc']:.4f} AP={cv[name]['avg_precision']:.4f} Brier={cv[name]['brier']:.4f} F1={cv[name]['f1']:.4f} thr={thr[name]}")

    # Final fit on all CAL01 checkpoints for deployment export
    fa = fit_blend(A, FEATURES, "affected_now", BLEND_ALPHA["affected_now"])
    fb = fit_blend(A, FEATURES, "burning_now", BLEND_ALPHA["active_now"])
    A2 = build_oof_stage2(A)
    f3 = fit_blend(A2, F2, "new_affected_3", BLEND_ALPHA["new_30m"])
    f6 = fit_blend(A2, F2, "new_affected_6", BLEND_ALPHA["new_60m"])

    def pack_head(tup, feats):
        lr, gb, alpha = tup
        return {"alpha": alpha, "lr": dump_lr(lr, feats), "gbdt": export_gbdt(gb, feats)}

    model = {
        "version": 2,
        "model_family": "L2-LogisticRegression + GBDT (depth=3, n=45, sqrt) blend",
        "decay_fast": DECAY_FAST,
        "decay_slow": DECAY_SLOW,
        "prior_w": PRIOR_W,
        "thresholds": thr,
        "stage1": {
            "affected_now": pack_head(fa, FEATURES),
            "active_now": pack_head(fb, FEATURES),
        },
        "stage2": {
            "new_30m": pack_head(f3, F2),
            "new_60m": pack_head(f6, F2),
        },
    }
    os.makedirs("assets/models", exist_ok=True)
    with open("assets/models/blackout_model.json", "w", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    with open("assets/models/blackout_static.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "burnable": st.burnable.tolist(),
                "fuel": st.fuel.round(5).tolist(),
                "moist": st.moist.round(5).tolist(),
                "slope": st.slope.round(5).tolist(),
            },
            fh,
            separators=(",", ":"),
        )
    with open("assets/models/blackout_cv_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol": "strict leave-one-checkpoint-out on CAL01 (train on 4 cutoffs, test on held-out 5th; zero global source-weight leakage); thresholds chosen on pooled OOF predictions",
                "model_family": model["model_family"],
                "caveat": "Same scenario, different times. Not evidence of generalisation to BLIND01/BLIND02, whose labels are not supplied.",
                "heads": cv,
            },
            fh,
            indent=1,
        )
    print("EXPORTED assets/models/blackout_model.json", os.path.getsize("assets/models/blackout_model.json"), "bytes")


if __name__ == "__main__":
    main()
