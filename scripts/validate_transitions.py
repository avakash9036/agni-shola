"""Scenario-grouped validation of the PS1 ignition model (fixes the leaky random row split).
Writes assets/models/transition_grouped_cv.json.  Run from repo root."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
d = pd.read_csv("assets/datasets/ps1_blackout/core_reference/historical_transitions.csv").drop_duplicates()
F = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
d["moisture"] = d.moisture.fillna(d.moisture.median())
X, y, g = d[F].values, d.ignited_next_step.values, d.scenario_id.values
p = np.zeros(len(d))
for tr, te in GroupKFold(5).split(X, y, g):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
best = max(((2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1)), t) for t in np.linspace(.05, .8, 76))
def at(t): 
    pr = p >= t; tp = (pr & (y == 1)).sum(); return {"threshold": round(float(t), 2), "precision": round(tp / max(pr.sum(), 1), 4), "recall": round(tp / y.sum(), 4), "f1": round(2 * tp / max(pr.sum() + y.sum(), 1), 4)}
out = {"split": "GroupKFold(5) by scenario_id (no scenario appears in both train and test)", "rows": int(len(d)), "positive_rate": round(float(y.mean()), 4),
       "auroc": round(roc_auc_score(y, p), 4), "brier": round(brier_score_loss(y, p), 4), "at_0.5": at(0.5), "at_best_f1": at(best[1])}
json.dump(out, open("assets/models/transition_grouped_cv.json", "w"), indent=1); print(json.dumps(out, indent=1))
