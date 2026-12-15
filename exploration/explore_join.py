import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
ev = pd.read_pickle(sys.argv[1])
pp = ev[ev.event_type == "player_possession"].copy()
obe = ev[ev.event_type == "on_ball_engagement"].copy()
print(pp.event_id.head(3).tolist(), obe.associated_player_possession_event_id.head(3).tolist(), pp.event_id.dtype, obe.associated_player_possession_event_id.dtype)
pp["k"] = pp.event_id.astype(str)
obe["k"] = obe.associated_player_possession_event_id.astype(str).str.replace(r"\.0$", "", regex=True)
j = obe.drop(columns=[c for c in obe.columns if "epv" in c or c in ("end_type","lead_to_shot")]).merge(pp[["match_id","k","possession_epv_for_start","possession_epv_for_end","possession_epv_delta_for","end_type","lead_to_shot"]].rename(columns={"end_type":"end_type_pp"}), on=["match_id","k"], how="left", suffixes=("","_pp"))
print("engagements with EPV via linked possession:", j.possession_epv_delta_for.notna().mean().round(3))
print("\nattacker possession EPV delta (x1000) by engagement subtype:")
g = j.groupby("event_subtype").agg(n=("possession_epv_delta_for","count"), mean_x1000=("possession_epv_delta_for", lambda s: 1000*s.mean()),
    loss_rate=("end_type_pp", lambda s: (s=="possession_loss").mean()))
print(g.round(3).to_string())
base = pp.assign(eng=pd.MultiIndex.from_frame(pp[["match_id","k"]]).isin(pd.MultiIndex.from_frame(obe[["match_id","k"]])))
print("\nposs engaged vs not: ", base.groupby("eng").agg(n=("k","size"), dEPVx1000=("possession_epv_delta_for", lambda s:1000*s.mean()), loss=("end_type", lambda s:(s=="possession_loss").mean())).round(3).to_string())
for f in ["stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession"]:
    print(f"\n{f}:"); print(j.groupby(f).agg(n=("possession_epv_delta_for","count"), dEPVx1000=("possession_epv_delta_for", lambda s:1000*s.mean())).round(3).to_string())
# per-defender sum of EPV delta conceded on engaged possessions
pl = j.groupby(["player_id","player_name"]).agg(n=("k","size"), matches=("match_id","nunique"), dEPV=("possession_epv_delta_for","sum")).reset_index()
pl = pl[pl.n>=100].assign(dEPV_per_eng_x1000=lambda d: 1000*d.dEPV/d.n).sort_values("dEPV_per_eng_x1000")
print("\nplayers >=100 engagements:", len(pl)); print(pl.head(8).round(3).to_string(index=False)); print(pl.tail(5).round(3).to_string(index=False))
# split-half reliability: odd vs even matches per player
j["half"] = j.groupby("player_id").match_id.rank(method="dense").mod(2)
sh = j.groupby(["player_id","half"]).possession_epv_delta_for.mean().unstack().dropna()
nn = j.groupby("player_id").size(); sh = sh[nn.reindex(sh.index)>=60]
print("\nsplit-half (by match) corr of per-engagement EPV conceded, n players =", len(sh), ":", round(sh.corr().iloc[0,1],3))
print("\nEPV delta (x1000) & end EPV by possession end_type:")
print(pp.groupby("end_type").agg(n=("k","size"), dEPV=("possession_epv_delta_for", lambda s:1000*s.mean()), start=("possession_epv_for_start","mean"), end=("possession_epv_for_end","mean"), against_end=("possession_epv_against_end","mean")).round(4).to_string())
print("\nstop_possession_danger rows: start EPV vs others")
print(j.groupby("stop_possession_danger").agg(startEPV=("possession_epv_for_start","mean"), loss=("end_type_pp", lambda s:(s=="possession_loss").mean())).round(4).to_string())
