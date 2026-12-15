"""Which defensive outcomes keep player-level signal after removing context?"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from defcredit.load import load_events, load_appearances
from defcredit.value import engagements_with_value
from defcredit.model import _design, CATEGORICAL
from defcredit.evaluate import split_half

ev = load_events(__import__("pathlib").Path("data/skillcorner")); apps = load_appearances(__import__("pathlib").Path("data/skillcorner"))
eng = engagements_with_value(ev)
for c in ["stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession","beaten_by_movement"]:
    eng[c] = eng[c].astype(float)
eng["good"] = ((eng.stop_possession_danger + eng.reduce_possession_danger + eng.force_backward) > 0).astype(float)
eng["beaten"] = ((eng.beaten_by_possession + eng.beaten_by_movement) > 0).astype(float)
eng["won"] = eng.handover.astype(float)
eng["credit_w"] = eng.credit_raw.clip(eng.credit_raw.quantile(.02), eng.credit_raw.quantile(.98))
X = _design(eng)
for c in CATEGORICAL: X[c] = X[c].cat.set_categories(sorted(X[c].dropna().unique()))

def resid(y, clf):
    p = np.zeros(len(y))
    for mid in eng.match_id.unique():
        t = (eng.match_id == mid).to_numpy()
        m = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, categorical_features="from_dtype", random_state=0)
        m.fit(X[~t], y[~t]); p[t] = m.predict_proba(X[t])[:, 1] if clf else m.predict(X[t])
    return y - p

rows = []
for name, clf in [("won", True), ("good", True), ("beaten", True), ("credit_w", False)]:
    y = eng[name].to_numpy()
    eng[name + "_res"] = resid(y, clf)
    for col in [name, name + "_res"]:
        for mm in [90, 150]:
            s = split_half(eng, apps, col, min_minutes=mm)
            rows.append({"target": col, "min_min_half": mm, **{f"{k}_rfull": round(v["r_full"], 3) for k, v in s.items()}, "n": s["per_engagement"]["n_players"]})
print(pd.DataFrame(rows).to_string(index=False))
# how many engagements does a rated player have per half?
pm = eng.groupby(["player_id","match_id"]).size().groupby("player_id").agg(["sum","count"])
print("\nengagements per player: median", pm["sum"].median(), "| p75", pm["sum"].quantile(.75), "| matches median", pm["count"].median(), "max", pm["count"].max())
