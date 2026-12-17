"""Off-ball defending: credit markers for passing options they make hard to use.

For every passing option SkillCorner detects, it gives
    xthreat           - the threat gained if a pass to this option were completed
    xpass_completion  - the probability such a pass is completed, given everyone's positions
The value an option carries that is unlikely to arrive is
    denied = xthreat * (1 - xpass_completion)
and we credit it to the marker: the defending outfield player nearest the option player at the
moment SkillCorner rates the option (its peak frame), taken from tracking.

As on the ball, a model of the situation that never sees any defender's position gives the
expected denial (role); what the marker achieves beyond it is execution.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .load import match_ids

NUMERIC = ["x_start", "y_start", "player_in_possession_x_start", "player_in_possession_y_start",
           "distance_to_player_in_possession_start", "xthreat", "minute_start"]
CATEGORICAL = ["team_in_possession_phase_type", "team_out_of_possession_phase_type", "player_position",
               "player_in_possession_position", "location_to_player_in_possession_start", "game_state",
               "marker_position_group"]  # role includes the position a player is asked to play


def _rosters(data_dir: Path, mid: int) -> dict:
    m = json.loads((data_dir / "matches" / str(mid) / f"{mid}_match.json").read_text(encoding="utf-8"))
    return {p["id"]: (p["team_id"], (p.get("player_role") or {}).get("acronym")) for p in m["players"]}


def _positions(path: Path, frames: set) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            fr = json.loads(line)
            if fr["frame"] in frames and fr.get("player_data"):
                out[fr["frame"]] = fr["player_data"]
    return out


def assign_markers(ev: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    po = ev[ev.event_type == "passing_option"].dropna(subset=["xthreat", "xpass_completion"]).copy()
    po["frame"] = po.peak_passing_option_frame.fillna(po.frame_start).astype(int)
    rows = []
    for mid in match_ids(data_dir):
        track = data_dir / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
        if not track.exists():
            raise FileNotFoundError(f"{track} missing: run `python download_data.py --with-tracking`")
        roster = _rosters(data_dir, mid)
        p = po[po.match_id == mid]
        frames = _positions(track, set(p.frame))
        for idx, f, pid, team in zip(p.index, p.frame, p.player_id, p.team_id):
            pdata = frames.get(f)
            if pdata is None:
                continue
            me = next((q for q in pdata if q["player_id"] == pid), None)
            if me is None:
                continue
            best, best_d = None, np.inf
            for q in pdata:
                t, pos = roster.get(q["player_id"], (None, None))
                if t is None or t == team or pos == "GK":
                    continue
                d = np.hypot(q["x"] - me["x"], q["y"] - me["y"])
                if d < best_d:
                    best, best_d = q, d
            if best is not None:
                rows.append((idx, best["player_id"], best_d, bool(best["is_detected"]), bool(me["is_detected"])))
    m = pd.DataFrame(rows, columns=["idx", "marker_id", "marker_distance", "marker_detected", "option_detected"]).set_index("idx")
    po = po.join(m, how="inner")
    po["denied"] = po.xthreat * (1 - po.xpass_completion)
    po["defending_team_id"] = po.marker_id.map(
        {pid: t for mid in match_ids(data_dir) for pid, (t, _) in _rosters(data_dir, mid).items()})
    return po.reset_index(drop=True)


def fit_expected_denial(po: pd.DataFrame, seed: int = 0, include_position: bool = True) -> pd.DataFrame:
    """Expected denial from the situation (and, by default, the marker's position group).

    include_position=False drops the marker's position from the model: the robustness check showing
    how much apparent off-ball "skill" is really the position a player is asked to play.
    """
    cats = CATEGORICAL if include_position else [c for c in CATEGORICAL if c != "marker_position_group"]
    X = po[NUMERIC + cats].copy()
    for c in cats:
        X[c] = pd.Categorical(X[c], categories=sorted(X[c].dropna().unique()))
    y = po.denied.to_numpy()
    pred = np.full(len(po), np.nan)
    for mid in po.match_id.unique():
        test = (po.match_id == mid).to_numpy()
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0,
                                          categorical_features="from_dtype", random_state=seed)
        m.fit(X[~test], y[~test])
        pred[test] = m.predict(X[test])
    out = po.copy()
    out["denied_expected"] = pred
    out["denied_above_expected"] = out.denied - out.denied_expected
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    out.attrs["r2_out_of_match"] = float(r2)
    return out


def per_match_offball(po: pd.DataFrame, apps: pd.DataFrame, min_minutes: float = 45.0,
                      min_options: int = 20) -> pd.DataFrame:
    """Per-90 off-ball metrics, plus execution per option marked (quality), for each player-match."""
    g = po.groupby(["marker_id", "match_id"]).agg(
        options_marked=("denied", "size"), denied=("denied", "sum"),
        role=("denied_expected", "sum"), execution=("denied_above_expected", "sum"),
        quality=("denied_above_expected", "mean")).reset_index()
    g.loc[g.options_marked < min_options, "quality"] = np.nan
    g = apps.merge(g.rename(columns={"marker_id": "player_id"}), on=["player_id", "match_id"], how="left") \
            .fillna({"options_marked": 0, "denied": 0.0, "role": 0.0, "execution": 0.0})
    g = g[g.minutes >= min_minutes]
    f = 90.0 / g.minutes
    return pd.DataFrame({
        "player_id": g.player_id, "match_id": g.match_id, "position_group": g.position_group,
        "offball_options_marked_p90": g.options_marked * f,
        "offball_denied_p90": g.denied * f,
        "offball_role_p90": g.role * f,
        "offball_execution_p90": g.execution * f,
        "offball_execution_per_option": g.quality,
    })
