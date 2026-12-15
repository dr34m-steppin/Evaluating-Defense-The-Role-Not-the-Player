"""Retest residual reliability: team-held-out fitting, minimal (situation-only) context."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from defcredit.load import load_events, load_appearances
from defcredit.value import engagements_with_value
from defcredit.evaluate import split_half

d = Path("data/skillcorner"); ev = load_events(d); apps = load_appearances(d)
eng = engagements_with_value(ev)
eng["won"] = eng.handover.astype(float)
eng["credit_w"] = eng.credit_raw.clip(eng.credit_raw.quantile(.02), eng.credit_raw.quantile(.98))
SETS = {
  "full": (["x_start","y_start","target_epv_start","xloss_player_possession_start","minute_start","n_engagers"],
           ["event_subtype","third_start","channel_start","team_in_possession_phase_type","team_out_of_possession_phase_type","game_state","player_in_possession_position"]),
  "situation": (["x_start","y_start","target_epv_start","xloss_player_possession_start"],
                ["team_in_possession_phase_type","player_in_possession_position"]),
}
def design(num, cat):
    X = eng[num + cat].copy()
    for c in cat: X[c] = pd.Categorical(X[c], categories=sorted(X[c].dropna().unique()))
    return X
rows = []
for sname, (num, cat) in SETS.items():
    X = design(num, cat)
    for gname, groups in [("match", eng.match_id), ("team", eng.team_id)]:
        for tname, clf in [("won", True), ("credit_w", False)]:
            y = eng[tname].to_numpy(); p = np.zeros(len(y))
            for g in groups.unique():
                t = (groups == g).to_numpy()
                M = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
                m = M(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, categorical_features="from_dtype", random_state=0).fit(X[~t], y[~t])
                p[t] = m.predict_proba(X[t])[:, 1] if clf else m.predict(X[t])
            col = f"{tname}_{sname}_{gname}"; eng[col] = (y - p) / eng.n_engagers
            s = split_half(eng, apps, col)
            r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
            rows.append({"target": tname, "context": sname, "held_out": gname, "R2": round(r2, 3),
                         "rel_per90": round(s["per90"]["r_full"], 3), "rel_per_eng": round(s["per_engagement"]["r_full"], 3)})
print(pd.DataFrame(rows).to_string(index=False))
