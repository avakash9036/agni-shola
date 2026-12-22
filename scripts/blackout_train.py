"""Train the Blackout forecaster on CAL01 and export weights for the Rust runtime.

Usage (repo root):  python3 scripts/blackout_train.py
Writes: assets/models/blackout_model.json, blackout_static.json, blackout_cv_metrics.json
Validation = leave-one-checkpoint-out on CAL01 (train on 4 cutoffs, test on the 5th).
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from blackout_features import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

D = "assets/datasets/ps1_blackout/"
CPS = [18, 30, 42, 54, 66]
F2 = FEATURES + ["pa", "pb", "pa3", "pa7", "pb3", "pb7", "edge"]
LOGIT = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))

st = load_terrain(D)
th = clean_thermal(pd.read_csv(D + "thermal_packets.csv"))
wx = clean_weather(pd.read_csv(D + "weather_packets.csv"))
tr = pd.read_csv(D + "calibration_truth.csv"); tr["cell"] = tr.cell_id.str[1:].astype(int)
c = th[th.scenario_id == "CAL01"]; w = wx[wx.scenario_id == "CAL01"]
rel = source_weights(c, tr)
burn_idx = np.where(st.burnable.values == 1)[0]

def stage2_frame(df, pa, pb):
    g = np.zeros(4096); h = np.zeros(4096); g[df.index.values] = pa; h[df.index.values] = pb
    Ga, Gb = g.reshape(64, 64), h.reshape(64, 64)
    r, k = np.divmod(df.index.values, 64)
    e = df.copy(); e["pa"] = pa; e["pb"] = pb
    e["pa3"] = (box(Ga, 1) / 9)[r, k]; e["pa7"] = (box(Ga, 3) / 49)[r, k]
    e["pb3"] = (box(Gb, 1) / 9)[r, k]; e["pb7"] = (box(Gb, 3) / 49)[r, k]
    e["edge"] = e.pa3 * (1 - e.pa)
    return e

rows = []
for cp in CPS:
    f = features_at(cp, c, weather_state(w, cp), st, rel)
    x = tr[tr.cutoff_step == cp].set_index("cell").sort_index()
    for h in ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]:
        f[h] = x[h].values
    f["cpk"] = cp
    rows.append(f.iloc[burn_idx])           # index = cell number
A = pd.concat(rows)

def fit_stage1(d):
    return {h: LOGIT().fit(d[FEATURES], d[h]) for h in ["affected_now", "burning_now"]}
def apply1(ms, d):
    return stage2_frame(d, ms["affected_now"].predict_proba(d[FEATURES])[:, 1],
                        ms["burning_now"].predict_proba(d[FEATURES])[:, 1])
def oof_stage2(d):  # out-of-fold stage-1 outputs so stage 2 never sees in-sample probabilities
    return pd.concat([apply1(fit_stage1(d[d.cpk != k]), d[d.cpk == k]) for k in sorted(d.cpk.unique())])

def best_thr(y, p):
    best = (0, 0.5)
    for t in np.linspace(0.05, 0.95, 91):
        pr = p >= t; tp = (pr & (y == 1)).sum()
        P = tp / max(pr.sum(), 1); R = tp / max(y.sum(), 1)
        best = max(best, (2 * P * R / max(P + R, 1e-9), t))
    return best

# ---- leave-one-checkpoint-out CV (honest out-of-sample numbers)
heads = {"active_now": ("burning_now", 1), "affected_now": ("affected_now", 1),
         "new_30m": ("new_affected_3", 2), "new_60m": ("new_affected_6", 2)}
oof = {k: [] for k in heads}
for cp in CPS:
    trn, te = A[A.cpk != cp], A[A.cpk == cp]
    m1 = fit_stage1(trn); te2 = apply1(m1, te); trn2 = oof_stage2(trn)
    for name, (col, stg) in heads.items():
        feats = FEATURES if stg == 1 else F2
        src_tr, src_te = (trn, te) if stg == 1 else (trn2, te2)
        m = LOGIT().fit(src_tr[feats], src_tr[col])
        oof[name].append(pd.DataFrame({"y": te[col].values, "p": m.predict_proba(src_te[feats])[:, 1], "cp": cp}))
cv, thr = {}, {}
for name in heads:
    d = pd.concat(oof[name]); f1, t = best_thr(d.y.values, d.p.values); thr[name] = round(float(t), 2)
    pr = d.p >= t; tp = int((pr & (d.y == 1)).sum())
    cv[name] = {"auroc": round(roc_auc_score(d.y, d.p), 4), "avg_precision": round(average_precision_score(d.y, d.p), 4),
                "brier": round(brier_score_loss(d.y, d.p), 4), "threshold": thr[name],
                "precision": round(tp / max(int(pr.sum()), 1), 4), "recall": round(tp / max(int(d.y.sum()), 1), 4),
                "f1": round(float(f1), 4), "positives": int(d.y.sum()),
                "f1_per_checkpoint": {int(k): round(best_thr(g.y.values, g.p.values)[0], 3) for k, g in d.groupby("cp")}}
    print(name, cv[name]["auroc"], cv[name]["f1"], cv[name]["f1_per_checkpoint"])

# ---- final fit on all CAL01 checkpoints and export
final1 = fit_stage1(A); A2 = oof_stage2(A)
def dump(m, feats):
    sc, lr = m[0], m[1]
    return {"features": feats, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
model = {"source_weights": rel, "decay_tau": DECAY_TAU, "prior_w": PRIOR_W, "thresholds": thr,
         "stage1": {"affected_now": dump(final1["affected_now"], FEATURES), "active_now": dump(final1["burning_now"], FEATURES)},
         "stage2": {k: dump(LOGIT().fit(A2[F2], A2[heads[k][0]]), F2) for k in ("new_30m", "new_60m")}}
os.makedirs("assets/models", exist_ok=True)
json.dump(model, open("assets/models/blackout_model.json", "w"), indent=1)
json.dump({"burnable": st.burnable.tolist(), "fuel": st.fuel.round(5).tolist(), "moist": st.moist.round(5).tolist(),
           "slope": st.slope.round(5).tolist()}, open("assets/models/blackout_static.json", "w"))
json.dump({"protocol": "leave-one-checkpoint-out on CAL01 (train on 4 cutoffs, test on the held-out 5th); thresholds chosen on pooled out-of-fold predictions",
           "caveat": "Same scenario, different times. Not evidence of generalisation to BLIND01/BLIND02, whose labels are not supplied.",
           "heads": cv}, open("assets/models/blackout_cv_metrics.json", "w"), indent=1)
print("rel", rel, "thr", thr)
