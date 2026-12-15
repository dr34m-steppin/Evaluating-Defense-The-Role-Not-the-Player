"""Is off-ball execution the player, or position / team system / chance?"""
import sys
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
from defcredit.load import load_appearances
from defcredit.decompose import icc1
from defcredit.offball import per_match_offball

apps = load_appearances(Path("data/skillcorner"))
po = pd.read_pickle(sys.argv[1])
team_of = apps.drop_duplicates(["player_id","match_id"]).set_index(["player_id","match_id"]).team_id

def icc_exec(p, col="offball_execution_p90", demean=None):
    pm = per_match_offball(p, apps)
    pm["team_id"] = [team_of.get((a, b)) for a, b in zip(pm.player_id, pm.match_id)]
    v = pm[col]
    if demean == "position":
        v = v - pm.groupby("position_group")[col].transform("mean")
    elif demean == "team":       # relative to teammates in the same match
        v = v - pm.groupby(["match_id", "team_id"])[col].transform("mean")
    elif demean == "both":
        v = v - pm.groupby("position_group")[col].transform("mean")
        v = v - v.groupby([pm.match_id, pm.team_id]).transform("mean")
    return icc1(v, pm.player_id)

print("observed:")
for dm in [None, "position", "team", "both"]:
    print(f"  demean={dm!s:9s} ICC={icc_exec(po, demean=dm):+.3f}")
# per-option mean (quality, not volume)
q = po.groupby(["marker_id","match_id"]).denied_above_expected.agg(["mean","size"]).reset_index()
q = q[q["size"] >= 20]
print(f"  per-option mean execution (>=20 options/match) ICC={icc1(q['mean'], q.marker_id):+.3f}")
print(f"  off-ball ROLE demean=both ICC={icc_exec(po, 'offball_role_p90', 'both'):+.3f}")

rng = np.random.default_rng(0)
groups = [ix.to_numpy() for _, ix in po.groupby(["match_id","defending_team_id"]).groups.items()]
mk = po.marker_id.to_numpy(); res = {None: [], "both": []}
for _ in range(100):
    s = mk.copy()
    for ix in groups: s[ix] = rng.permutation(mk[ix])
    p2 = po.assign(marker_id=s)
    for dm in res: res[dm].append(icc_exec(p2, demean=dm))
for dm, v in res.items():
    print(f"placebo (shuffle marker within match+team) demean={dm!s:5s} mean={np.mean(v):+.3f} p95={np.percentile(v,95):+.3f}")
