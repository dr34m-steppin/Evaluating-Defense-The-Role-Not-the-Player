"""Turnover-aware possession value swing.

SkillCorner's possession_epv_delta_for measures the attacking team's expected possession
value (EPV) from the start to the end of a player possession. It does not go negative
when the ball is lost: a possession ending in a turnover still shows a small positive
delta on average. That makes it blind to the main thing a defender is trying to do.

We redefine the value at the end of a possession:
  * shot                          -> EPV at the end of the possession (as provided)
  * ball goes to the opponent     -> minus the opponent's EPV at the start of their next possession
  * otherwise (team keeps the ball) -> EPV at the end of the possession (as provided)

swing = end value - EPV at the start of the possession (attacking team's perspective).
A defender wants the swing to be as negative as possible.
"""
import numpy as np
import pandas as pd


def possession_swing(ev: pd.DataFrame) -> pd.DataFrame:
    pp = ev[ev.event_type == "player_possession"].sort_values(["match_id", "period", "frame_start"]).copy()
    g = pp.groupby(["match_id", "period"])
    pp["next_team_id"] = g.team_id.shift(-1)
    pp["next_epv_start"] = g.possession_epv_for_start.shift(-1)

    is_shot = pp.end_type.eq("shot")
    handover = ~is_shot & pp.next_team_id.notna() & pp.next_team_id.ne(pp.team_id)
    pp["handover"] = handover
    pp["end_value"] = np.where(handover, -pp.next_epv_start, pp.possession_epv_for_end)
    pp["swing"] = pp.end_value - pp.possession_epv_for_start
    return pp[["match_id", "event_id", "team_id", "end_type", "handover",
               "possession_epv_for_start", "end_value", "swing"]]


def engagements_with_value(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per on-ball engagement, with the swing of the possession it targeted."""
    pos = possession_swing(ev).rename(columns={
        "event_id": "associated_player_possession_event_id",
        "team_id": "attacking_team_id",
        "possession_epv_for_start": "target_epv_start",
        "end_type": "target_end_type",
    })
    obe = ev[ev.event_type == "on_ball_engagement"]
    obe = obe.drop(columns=[c for c in obe.columns if "epv" in c or c in ("end_type", "handover")])
    obe = obe.merge(pos, on=["match_id", "associated_player_possession_event_id"], how="inner")
    obe = obe[obe.swing.notna()].copy()
    obe["credit_raw"] = -obe.swing  # defender's perspective: positive = attacking value removed
    obe["n_engagers"] = obe.groupby(["match_id", "associated_player_possession_event_id"]).event_id.transform("size")
    return obe.reset_index(drop=True)
