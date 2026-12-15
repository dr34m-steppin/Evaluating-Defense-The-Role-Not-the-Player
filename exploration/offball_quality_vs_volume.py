"""Is the off-ball execution signal per-option quality, or volume x a biased residual?"""
import sys
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
from defcredit.load import load_appearances
from defcredit.decompose import icc1, per90_icc

apps = load_appearances(Path("data/skillcorner"))
po = pd.read_csv("outputs/offball_credit.csv")
team = apps.drop_duplicates(["player_id", "match_id"]).set_index(["player_id", "match_id"]).team_id
po["defending_team_id"] = team.reindex(pd.MultiIndex.from_frame(po[["marker_id", "match_id"]])).to_numpy()
print("mean residual overall:", po.denied_above_expected.mean())
print("mean residual by match (sd across matches):", po.groupby("match_id").denied_above_expected.mean().std())

def quality_icc(d, min_n=20):
    q = d.groupby(["marker_id", "match_id"]).denied_above_expected.agg(["mean", "size"]).reset_index()
    q = q[q["size"] >= min_n]
    return icc1(q["mean"], q.marker_id), len(q)

def centred(d):  # remove match-level residual bias so volume cannot carry it
    return d.assign(denied_above_expected=d.denied_above_expected - d.groupby("match_id").denied_above_expected.transform("mean"))

rng = np.random.default_rng(0)
groups = list(po.groupby(["match_id", "defending_team_id"]).indices.values())
ids = po.marker_id.to_numpy()
def shuffled(d):
    s = ids.copy()
    for ix in groups: s[ix] = rng.permutation(ids[ix])
    return d.assign(marker_id=s)

for name, d in [("raw residual", po), ("match-centred residual", centred(po))]:
    obs_q, n = quality_icc(d); obs_v = per90_icc(d, "marker_id", "denied_above_expected", apps)
    sims = [(quality_icc(shuffled(d))[0], per90_icc(shuffled(d), "marker_id", "denied_above_expected", apps)) for _ in range(300)]
    sims = np.array(sims)
    for i, (lab, o) in enumerate([("per-option quality", obs_q), ("per-90 total", obs_v)]):
        print(f"{name:24s} {lab:18s} ICC={o:+.3f}  placebo mean={sims[:,i].mean():+.3f} p95={np.percentile(sims[:,i],95):+.3f}  p={(np.sum(sims[:,i]>=o)+1)/(len(sims)+1):.3f}")
