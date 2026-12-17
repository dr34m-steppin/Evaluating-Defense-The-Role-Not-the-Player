"""Reproduce all results: python run.py  (after python download_data.py --with-tracking)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from defcredit.audit import apply_placebo
from defcredit.decompose import (action_level_icc, icc_placebo, per_match_metrics,
                                 reliability_table, role_explained_by_position)
from defcredit.evaluate import bootstrap_p90, player_ratings, split_half
from defcredit.figure import reliability_curves
from defcredit.load import load_appearances, load_events, position_group_of
from defcredit.model import fit_expected, model_r2
from defcredit.offball import assign_markers, fit_expected_denial, per_match_offball
from defcredit.value import engagements_with_value

METRICS = {
    "balls_won_p90": "Balls won per 90 (box-score style)",
    "raw_value_p90": "On-ball: value removed per 90",
    "role_value_p90": "On-ball role",
    "execution_per_engagement": "On-ball execution (per engagement)",
    "offball_denied_p90": "Off-ball: value denied per 90",
    "offball_role_p90": "Off-ball role",
    "offball_execution_per_option": "Off-ball execution (per option)",
}


def markdown_table(t) -> str:
    def m(x):
        return "never" if not np.isfinite(x) else ("< 1" if x < 1 else f"{x:.0f}" if x >= 10 else f"{x:.1f}")
    lines = ["| Metric | Reliability, 1 match (95% CI) | Shuffled-placebo baseline (p) | Matches to reach 0.7 |",
             "|---|---|---|---|"]
    for _, r in t.iterrows():
        base = "" if np.isnan(r.placebo_p) else f"{r.placebo_mean:.2f} (p = {r.placebo_p:.2f})"
        lines.append(f"| {r.label} | {r.icc_one_match:.2f} ({r.icc_lo:.2f} to {r.icc_hi:.2f}) | {base} | "
                     f"{m(r.matches_for_target)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/skillcorner")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--min-minutes", type=float, default=180.0, help="minutes needed to be rated")
    ap.add_argument("--n-boot", type=int, default=2000, help="match bootstrap draws for player intervals")
    ap.add_argument("--n-boot-icc", type=int, default=1000, help="player bootstrap draws for ICC intervals")
    ap.add_argument("--n-placebo", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:4.0f}s] {msg}", flush=True)

    ev = load_events(data)
    apps = load_appearances(data)

    # on-ball: engagements credited with the turnover-aware value swing
    eng = engagements_with_value(ev)
    eng["defender_position_group"] = position_group_of(apps, eng.player_id, eng.match_id)
    eng = fit_expected(eng, seed=args.seed)
    log(f"on-ball: {len(eng)} engagements, expected model R2 {model_r2(eng)['r2_out_of_match']:.3f}")

    # off-ball: markers credited with passing-option value denied (needs tracking)
    po = assign_markers(ev, data)
    po["marker_position_group"] = position_group_of(apps, po.marker_id, po.match_id)
    po = fit_expected_denial(po, seed=args.seed)
    log(f"off-ball: {len(po)} passing options with a marker, expected model R2 {po.attrs['r2_out_of_match']:.3f}")

    # role vs execution reliability
    pm = per_match_metrics(eng, apps).merge(
        per_match_offball(po, apps).drop(columns="position_group"), on=["player_id", "match_id"])
    table = reliability_table(pm, n_boot=args.n_boot_icc, seed=args.seed, metrics=METRICS)
    log("reliability table done")

    # execution = per-action quality: how many actions a player gets is set by role, so totals are not used
    placebo = {
        "execution_per_engagement": icc_placebo(eng, "player_id", "team_id", "credit_above_expected", apps,
                                                n=args.n_placebo, seed=args.seed, stat="mean", min_actions=10),
        "offball_execution_per_option": icc_placebo(po, "marker_id", "defending_team_id", "denied_above_expected",
                                                    apps, n=args.n_placebo, seed=args.seed, stat="mean",
                                                    min_actions=20),
    }
    # secondary check: per-90 totals (quality x volume)
    placebo_totals = {
        "on_ball_execution_p90": icc_placebo(eng, "player_id", "team_id", "credit_above_expected", apps,
                                             n=args.n_placebo, seed=args.seed, stat="per90"),
        "off_ball_execution_p90": icc_placebo(po, "marker_id", "defending_team_id", "denied_above_expected", apps,
                                              n=args.n_placebo, seed=args.seed, stat="per90"),
    }
    # robustness: off-ball model without the marker's position (does apparent skill come from position?)
    po_nopos = fit_expected_denial(po, seed=args.seed, include_position=False)
    robustness = {"off_ball_execution_per_option_without_position": icc_placebo(
        po_nopos, "marker_id", "defending_team_id", "denied_above_expected", apps,
        n=args.n_placebo, seed=args.seed, stat="mean", min_actions=20)}
    log("placebos done")
    table = apply_placebo(table, placebo)

    summary = {
        "on_ball_model": model_r2(eng),
        "off_ball_model": {"r2_out_of_match": po.attrs["r2_out_of_match"], "n_options": int(len(po)),
                           "marker_on_camera_share": float(po.marker_detected.mean()),
                           "median_marker_distance_m": float(po.marker_distance.median())},
        "n_player_matches": table.attrs["n_player_matches"],
        "n_players_with_2plus_matches": table.attrs["n_players_2plus"],
        "median_matches_per_player": float(apps.groupby("player_id").match_id.nunique().median()),
        "on_ball_role_variance_explained_by_position_group": role_explained_by_position(pm),
        "placebo": placebo,
        "placebo_per90_totals": placebo_totals,
        "robustness": robustness,
        "execution_single_action_level": {
            "on_ball_engagements": action_level_icc(eng.credit_above_expected, eng.player_id, eng.match_id,
                                                    n_boot=args.n_boot_icc, seed=args.seed),
            "off_ball_options": action_level_icc(po.denied_above_expected, po.marker_id, po.match_id,
                                                 n_boot=args.n_boot_icc, seed=args.seed),
        },
        "on_ball_split_half": split_half(eng, apps, "credit_above_expected"),
    }

    table.to_csv(out / "reliability_table.csv", index=False)
    (out / "reliability_table.md").write_text(markdown_table(table), encoding="utf-8")
    reliability_curves(table, out / "fig_reliability.png", median_matches=summary["median_matches_per_player"])

    # player-level outputs (descriptive; see README on why execution should not be used to rank players)
    r = player_ratings(eng, apps).merge(bootstrap_p90(eng, apps, n=args.n_boot, seed=args.seed), on="player_id", how="left")
    off = po.groupby("marker_id").agg(offball_options=("denied", "size"), offball_denied=("denied", "sum"),
                                      offball_role=("denied_expected", "sum"),
                                      offball_execution=("denied_above_expected", "sum"))
    r = r.merge(off, left_on="player_id", right_index=True, how="left")
    for c in ["offball_denied", "offball_role", "offball_execution"]:
        r[c + "_p90"] = r[c] / r.minutes * 90
    r["rated"] = r.minutes >= args.min_minutes
    r.sort_values("minutes", ascending=False).to_csv(out / "player_ratings.csv", index=False)
    eng[["match_id", "event_id", "player_id", "event_subtype", "credit_raw", "credit_expected",
         "credit_above_expected", "n_engagers", "handover"]].to_csv(out / "engagement_credit.csv", index=False)
    po[["match_id", "event_id", "player_id", "marker_id", "marker_distance", "marker_detected", "xthreat",
        "xpass_completion", "denied", "denied_expected", "denied_above_expected"]].to_csv(
        out / "offball_credit.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print((out / "reliability_table.md").read_text(encoding="utf-8"))
    print(json.dumps({k: summary[k] for k in ["placebo", "placebo_per90_totals", "robustness", "execution_single_action_level",
                                              "on_ball_role_variance_explained_by_position_group"]}, indent=1))
    log(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()
