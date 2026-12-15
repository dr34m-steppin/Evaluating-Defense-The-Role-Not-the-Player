"""Off-ball execution relative to position group: observed vs placebo, per-90 and per-option."""
import sys
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
from defcredit.load import load_appearances
from defcredit.decompose import icc1
from defcredit.offball import per_match_offball

apps = load_appearances(Path("data/skillcorner"))
po = pd.read_pickle(sys.argv[1])
pos_of = apps.drop_duplicates(["player_id","match_id"]).set_index(["player_id","match_id"]).position_group

def stats(p):
    pm = per_match_offball(p, apps)
    v = pm.offball_execution_p90 - pm.groupby("position_group").offball_execution_p90.transform("mean")
    a = icc1(v, pm.player_id)
    q = p.groupby(["marker_id","match_id"]).denied_above_expected.agg(["mean","size"]).reset_index()
    q = q[q["size"] >= 20]
    q["pg"] = [pos_of.get((x, y)) for x, y in zip(q.marker_id, q.match_id)]
    q = q.dropna(subset=["pg"])
    b = icc1(q["mean"] - q.groupby("pg")["mean"].transform("mean"), q.marker_id)
    return a, b

obs = stats(po)
print(f"observed  per90 vs position ICC={obs[0]:+.3f} | per-option mean vs position ICC={obs[1]:+.3f}")
rng = np.random.default_rng(1)
groups = [ix.to_numpy() for _, ix in po.groupby(["match_id","defending_team_id"]).groups.items()]
mk = po.marker_id.to_numpy(); P = []
for _ in range(200):
    s = mk.copy()
    for ix in groups: s[ix] = rng.permutation(mk[ix])
    P.append(stats(po.assign(marker_id=s)))
P = np.array(P)
for i, name in enumerate(["per90", "per-option"]):
    print(f"placebo   {name:10s} mean={P[:,i].mean():+.3f} p95={np.percentile(P[:,i],95):+.3f}  share >= observed: {(P[:,i] >= obs[i]).mean():.3f}")
