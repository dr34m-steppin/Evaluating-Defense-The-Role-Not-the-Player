"""Load SkillCorner dynamic events and match sheets."""
import json
from pathlib import Path

import pandas as pd


def match_ids(data_dir: Path) -> list[int]:
    matches = json.loads((data_dir / "matches.json").read_text(encoding="utf-8"))
    ids = [m["id"] for m in matches]
    return [i for i in ids if (data_dir / "matches" / str(i) / f"{i}_dynamic_events.csv").exists()]


def load_events(data_dir: Path) -> pd.DataFrame:
    frames = []
    for mid in match_ids(data_dir):
        d = pd.read_csv(data_dir / "matches" / str(mid) / f"{mid}_dynamic_events.csv", low_memory=False)
        d["match_id"] = mid
        frames.append(d)
    ev = pd.concat(frames, ignore_index=True)
    ev["event_id"] = ev["event_id"].astype(str)  # unique within a match only
    return ev


def position_group_of(apps: pd.DataFrame, player_ids: pd.Series, match_ids_: pd.Series) -> pd.Series:
    """Position group each player was listed in for that match."""
    lookup = apps.drop_duplicates(["player_id", "match_id"]).set_index(["player_id", "match_id"]).position_group
    idx = pd.MultiIndex.from_arrays([player_ids.to_numpy(), match_ids_.to_numpy()])
    return pd.Series(lookup.reindex(idx).to_numpy(), index=player_ids.index)


def load_appearances(data_dir: Path) -> pd.DataFrame:
    """One row per player per match: minutes, goals, position group."""
    rows = []
    for mid in match_ids(data_dir):
        m = json.loads((data_dir / "matches" / str(mid) / f"{mid}_match.json").read_text(encoding="utf-8"))
        for p in m["players"]:
            total = (p.get("playing_time") or {}).get("total") or {}
            minutes = total.get("minutes_played") or 0.0
            if minutes <= 0:
                continue
            role = p.get("player_role") or {}
            rows.append({
                "match_id": mid,
                "player_id": p["id"],
                "player_name": p["short_name"],
                "team_id": p["team_id"],
                "position": role.get("acronym"),
                "position_group": role.get("position_group"),
                "minutes": float(minutes),
                "goals": int(p.get("goal") or 0),
            })
    return pd.DataFrame(rows)
