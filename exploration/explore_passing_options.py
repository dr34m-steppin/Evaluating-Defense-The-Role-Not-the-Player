"""What do passing_option events contain, and do their coordinates match tracking?"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
from defcredit.load import load_events
ev = load_events(Path("data/skillcorner"))
po = ev[ev.event_type == "passing_option"]
nn = po.notna().mean()
print("passing_option rows:", len(po))
print("non-null >= 50%:", sorted(nn[nn >= .5].index.tolist()))
for c in ["xthreat","xpass_completion","passing_option_score","dangerous","difficult_pass_target","targeted","received","n_simultaneous_passing_options"]:
    print(c, round(nn.get(c, 0), 3), po[c].describe().round(3).to_dict() if po[c].dtype != object and po[c].dtype != bool else po[c].value_counts().to_dict())
print("frame span (frame_end-frame_start) median:", (po.frame_end - po.frame_start).median())
print("options per possession:", po.groupby(["match_id","associated_player_possession_event_id"]).size().describe().round(2).to_dict())
# coordinate check against tracking (clone, one match)
mid = 1925299
p1 = po[po.match_id == mid]
need = set(p1.frame_start)
pos = {}
with open(f"data/opendata/data/matches/{mid}/{mid}_tracking_extrapolated.jsonl") as f:
    for line in f:
        fr = json.loads(line)
        if fr["frame"] in need:
            pos[fr["frame"]] = {p["player_id"]: (p["x"], p["y"]) for p in fr["player_data"]}
d = []
for f, pid, x, y in zip(p1.frame_start, p1.player_id, p1.x_start, p1.y_start):
    t = pos.get(f, {}).get(pid)
    if t: d.append((t[0]-x, t[1]-y))
d = np.array(d); print(f"\noption player tracking vs event coords, n={len(d)}: median |dx| {np.median(abs(d[:,0])):.2f} m, |dy| {np.median(abs(d[:,1])):.2f} m; flipped-sign |dx| {np.median(abs(d[:,0]+2*p1.x_start.iloc[:len(d)].to_numpy())):.2f}")
