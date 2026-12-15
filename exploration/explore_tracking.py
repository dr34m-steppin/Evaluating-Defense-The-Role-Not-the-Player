import sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
path, evpkl, mid = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = time.time(); frames = []
with open(path) as f:
    for line in f: frames.append(json.loads(line))
print(f"parsed {len(frames)} frames in {time.time()-t:.1f}s")
print("keys:", list(frames[0].keys()))
live = [fr for fr in frames if fr.get("player_data")]
print("frames with player_data:", len(live), f"({len(live)/len(frames):.0%})")
nplayers = np.array([len(fr["player_data"]) for fr in live])
det = np.array([np.mean([p["is_detected"] for p in fr["player_data"]]) for fr in live])
ball = [fr["ball_data"] for fr in live]
ball_xy = np.mean([b is not None and b.get("x") is not None for b in ball])
ball_det = np.mean([bool(b and b.get("is_detected")) for b in ball])
print(f"players/frame median {np.median(nplayers):.0f}; share of player positions actually detected (not extrapolated): {det.mean():.0%}")
print(f"ball xy present: {ball_xy:.0%}; ball detected: {ball_det:.0%}")
print("sample ball:", ball[len(ball)//2], "| sample player:", live[len(live)//2]["player_data"][0], "| possession:", live[len(live)//2]["possession"])
fset = {fr["frame"] for fr in live}
ev = pd.read_pickle(evpkl); e = ev[ev.match_id == mid]
for et in e.event_type.unique():
    s = e[e.event_type == et].frame_start
    print(f"{et:20s} frame_start found in tracking: {s.isin(fset).mean():.1%}")
# defender detection at engagement frames
fr_by = {fr["frame"]: fr for fr in live}
obe = e[e.event_type == "on_ball_engagement"]
d = [next((p["is_detected"] for p in fr_by[f]["player_data"] if p["player_id"] == pid), None) for f, pid in zip(obe.frame_start, obe.player_id) if f in fr_by]
d = pd.Series(d); print(f"engaging defender present in frame: {d.notna().mean():.1%}; detected (on camera): {d.dropna().astype(bool).mean():.1%}")
