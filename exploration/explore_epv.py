import sys
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
ev = pd.read_pickle(sys.argv[1])
pp = ev[ev.event_type == "player_possession"]
obe = ev[ev.event_type == "on_ball_engagement"]
epv_cols = [c for c in ev.columns if "epv" in c]
print("== EPV non-null share by event type ==")
print(ev.groupby("event_type")[epv_cols].apply(lambda g: g.notna().mean()).T.round(3).to_string())
print("\n== player_possession EPV summary ==")
print(pp[["possession_epv_for_start","possession_epv_for_end","possession_epv_delta_for","possession_epv_delta_against","possession_epv_total"]].describe().round(4).to_string())
print("\npossession end_type:\n", pp.end_type.value_counts().to_string())
print("\n== engagement outcome flags (share True) ==")
flags = ["stop_possession_danger","reduce_possession_danger","force_backward","beaten_by_possession","beaten_by_movement"]
for f in flags:
    print(f, obe[f].value_counts(dropna=False).to_dict())
print("\nengagement linked to possession:", obe.associated_player_possession_event_id.notna().mean().round(3))
# join engagement -> possession EPV
key = pp.set_index(["match_id","event_id"])[["possession_epv_for_start","possession_epv_for_end","possession_epv_delta_for","end_type"]]
j = obe.join(key, on=["match_id","associated_player_possession_event_id"], rsuffix="_pp")
print("engagements with EPV via linked possession:", j.possession_epv_delta_for.notna().mean().round(3))
print("\nmean possession EPV delta (attacker) by engagement subtype:")
print(j.groupby("event_subtype").possession_epv_delta_for.agg(["count","mean","median"]).round(4).to_string())
for f in ["stop_possession_danger","beaten_by_possession"]:
    print(f"\nmean EPV delta by {f}:"); print(j.groupby(f).possession_epv_delta_for.agg(["count","mean"]).round(4).to_string())
print("\n== player sample sizes ==")
mj = obe.groupby("player_id").match_id.nunique()
n = obe.groupby("player_id").size()
print("defenders w/ engagements:", n.size, "| >=50 engagements:", (n>=50).sum(), "| >=100:", (n>=100).sum(), "| matches/player median:", mj.median())
print("teams:", ev.team_shortname.nunique(), ev.team_shortname.value_counts().index.tolist())
print("\ngoals (lead_to_goal possessions):", pp.lead_to_goal.sum() if pp.lead_to_goal.dtype!=object else pp.lead_to_goal.value_counts().to_dict())
print("frame range check, engagement frame_start present:", obe.frame_start.notna().mean())
print("fully_extrapolated share (engagements):", obe.fully_extrapolated.value_counts(normalize=True).round(3).to_dict())
