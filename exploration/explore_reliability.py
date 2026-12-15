import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
ev = pd.read_pickle(sys.argv[1])
pp = ev[ev.event_type == "player_possession"].copy().sort_values(["match_id","frame_start"])
# next possession by the other team, within the match
pp["next_team"] = pp.groupby("match_id").team_id.shift(-1)
pp["next_epv_start"] = pp.groupby("match_id").possession_epv_for_start.shift(-1)
lost = pp.end_type.isin(["possession_loss","clearance"]) & (pp.next_team != pp.team_id)
# attacker value at end: own end EPV if retained, else minus opponent's EPV at their next possession start
pp["end_value"] = np.where(lost, -pp.next_epv_start, pp.possession_epv_for_end)
pp["swing"] = pp.end_value - pp.possession_epv_for_start          # attacker-perspective; defender wants negative
print("swing (x1000) by end_type:"); print(pp.groupby("end_type").swing.agg(lambda s: 1000*s.mean()).round(2).to_string())
obe = ev[ev.event_type == "on_ball_engagement"].copy()
j = obe[["match_id","player_id","player_name","player_position","event_subtype","associated_player_possession_event_id",
        "stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession","beaten_by_movement"]].merge(
    pp[["match_id","event_id","swing","possession_epv_for_start","end_type"]].rename(columns={"event_id":"associated_player_possession_event_id"}),
    on=["match_id","associated_player_possession_event_id"], how="left")
j["forced_loss"] = j.end_type.eq("possession_loss")
j["neg_swing"] = -j.swing   # defender credit
for c in ["stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession","beaten_by_movement"]:
    j[c] = j[c].astype(float)
print("\nengagement swing coverage:", j.swing.notna().mean().round(3))
print("credit (x1000) by subtype:"); print(j.groupby("event_subtype").neg_swing.agg(["count", lambda s:1000*s.mean()]).round(2).to_string())
# split-half by alternating matches within player
j["half"] = j.groupby("player_id").match_id.rank(method="dense").mod(2)
tot = j.groupby("player_id").size()
metrics = ["neg_swing","forced_loss","stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession","beaten_by_movement"]
print("\nsplit-half reliability (player mean per engagement, players with >=80 engagements & >=2 matches):")
for minn in [80]:
    for m in metrics:
        sh = j.groupby(["player_id","half"])[m].mean().unstack().dropna()
        sh = sh[tot.reindex(sh.index) >= minn]
        r = sh.corr().iloc[0,1]; sb = 2*r/(1+r) if r>-1 else np.nan
        print(f"  {m:26s} n={len(sh):3d}  r={r:+.3f}  spearman-brown full={sb:+.3f}")
# per-90 volume metric: total credit per match
pm = j.groupby(["player_id","match_id"]).neg_swing.sum().reset_index()
pm["half"] = pm.groupby("player_id").match_id.rank(method="dense").mod(2)
sh = pm.groupby(["player_id","half"]).neg_swing.mean().unstack().dropna()
sh = sh[tot.reindex(sh.index) >= 80]
print(f"  {'credit per match (volume)':26s} n={len(sh):3d}  r={sh.corr().iloc[0,1]:+.3f}")
print("\nposition mix of engagements:"); print(j.player_position.value_counts().head(12).to_string())
j.to_pickle(sys.argv[2])
