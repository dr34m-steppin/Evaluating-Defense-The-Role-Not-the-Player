import sys, glob, os
import pandas as pd
root = sys.argv[1]
files = sorted(glob.glob(os.path.join(root, "data", "matches", "*", "*_dynamic_events.csv")))
dfs = []
for f in files:
    d = pd.read_csv(f, low_memory=False)
    d["match_id"] = int(os.path.basename(f).split("_")[0])
    dfs.append(d)
ev = pd.concat(dfs, ignore_index=True)
print("matches:", len(files), "rows:", len(ev), "cols:", ev.shape[1])
print(list(ev.columns))
print("\nevent_type counts:\n", ev["event_type"].value_counts(dropna=False))
if "event_subtype" in ev:
    print("\nevent_subtype by type:\n", ev.groupby("event_type")["event_subtype"].value_counts().to_string())
print("\nrows per match:\n", ev.groupby("match_id").size().describe())
ev.to_pickle(sys.argv[2])
