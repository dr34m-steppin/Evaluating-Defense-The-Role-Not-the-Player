"""Off-ball marking: role vs execution reliability, plus combined on+off-ball execution."""
import sys, json, time
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
from pathlib import Path
import pandas as pd
pd.set_option("display.width", 220)
from defcredit.load import load_events, load_appearances
from defcredit.value import engagements_with_value
from defcredit.model import fit_expected
from defcredit.decompose import per_match_metrics, reliability_table
from defcredit.offball import assign_markers, fit_expected_denial, per_match_offball, option_level_execution

d = Path(sys.argv[1]); t0 = time.time()
ev = load_events(d); apps = load_appearances(d)
po = assign_markers(ev, d); print(f"options with marker: {len(po)}  [{time.time()-t0:.0f}s]")
print("marker distance:", po.marker_distance.describe().round(2).to_dict())
print("marker detected:", round(po.marker_detected.mean(), 3), "| option player detected:", round(po.option_detected.mean(), 3))
print("denied:", po.denied.describe().round(4).to_dict())
po = fit_expected_denial(po); print("expected denial R2 (out of match):", round(po.attrs["r2_out_of_match"], 3))
pm_off = per_match_offball(po, apps)
eng = fit_expected(engagements_with_value(ev))
pm_on = per_match_metrics(eng, apps)
pm = pm_on.merge(pm_off.drop(columns="position_group"), on=["player_id", "match_id"])
pm["total_execution_p90"] = pm.execution_p90 + pm.offball_execution_p90
M = {"offball_options_marked_p90": "Off-ball: options marked per 90",
     "offball_denied_p90": "Off-ball: value denied per 90 (raw)",
     "offball_role_p90": "Off-ball role", "offball_execution_p90": "Off-ball execution",
     "execution_p90": "On-ball execution", "total_execution_p90": "On + off-ball execution"}
t = reliability_table(pm, n_boot=300, metrics=M)
print(t.round(3).to_string(index=False))
print(json.dumps(option_level_execution(po, n_boot=200), indent=1))
# robustness: only options where both marker and option player are on camera
pd_ = po[po.marker_detected & po.option_detected]
t2 = reliability_table(per_match_offball(pd_, apps), n_boot=200, metrics={"offball_execution_p90": "Off-ball execution (both on camera)"})
print(t2.round(3).to_string(index=False))
po.to_pickle(Path(sys.argv[2]))
