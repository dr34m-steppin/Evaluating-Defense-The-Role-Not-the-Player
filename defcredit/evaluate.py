"""Player ratings, reliability, placebo and match-level bootstrap."""
import numpy as np
import pandas as pd

CREDIT = "credit_above_expected"


def player_match_table(eng: pd.DataFrame, apps: pd.DataFrame, col: str = CREDIT) -> pd.DataFrame:
    """Credit, engagements and balls won per player per match, joined to minutes played."""
    pm = eng.groupby(["player_id", "match_id"]).agg(
        credit=(col, "sum"), engagements=(col, "size"), balls_won=("handover", "sum")).reset_index()
    pm = apps.merge(pm, on=["player_id", "match_id"], how="left").fillna(
        {"credit": 0.0, "engagements": 0, "balls_won": 0})
    return pm


def player_ratings(eng: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    pm = player_match_table(eng, apps)
    pos = apps.groupby(["player_id", "position_group"]).minutes.sum().reset_index() \
              .sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id").position_group
    main_pos = apps.groupby(["player_id", "position"]).minutes.sum().reset_index() \
                   .sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id").position
    raw = eng.assign(raw_split=eng.credit_raw / eng.n_engagers).groupby("player_id").raw_split.sum()
    r = pm.groupby(["player_id"]).agg(
        player_name=("player_name", "first"), team_id=("team_id", "last"), matches=("match_id", "nunique"),
        minutes=("minutes", "sum"), engagements=("engagements", "sum"), balls_won=("balls_won", "sum"),
        goals=("goals", "sum"), credit=("credit", "sum")).reset_index()
    r["position_group"] = r.player_id.map(pos)
    r["position"] = r.player_id.map(main_pos)
    r["raw_credit"] = r.player_id.map(raw).fillna(0.0)
    p90 = 90.0 / r.minutes
    r["credit_p90"] = r.credit * p90
    r["raw_credit_p90"] = r.raw_credit * p90
    r["engagements_p90"] = r.engagements * p90
    r["balls_won_p90"] = r.balls_won * p90
    r["goals_p90"] = r.goals * p90
    r["credit_per_engagement"] = r.credit / r.engagements.replace(0, np.nan)
    return r


def split_half(eng: pd.DataFrame, apps: pd.DataFrame, col: str = CREDIT, min_minutes: float = 90.0) -> dict:
    """Odd vs even matches within each player; Spearman-Brown corrected to the full sample."""
    pm = player_match_table(eng, apps, col)
    pm["half"] = pm.groupby("player_id").match_id.rank(method="dense").mod(2).astype(int)
    h = pm.groupby(["player_id", "half"]).agg(credit=("credit", "sum"), minutes=("minutes", "sum"),
                                              engagements=("engagements", "sum"))
    h = h[h.minutes >= min_minutes]
    out = {}
    for name, val in {"per90": h.credit / h.minutes * 90,
                      "per_engagement": h.credit / h.engagements.replace(0, np.nan)}.items():
        w = val.unstack().dropna()
        r = float(np.corrcoef(w[0], w[1])[0, 1]) if len(w) > 2 else np.nan
        out[name] = {"n_players": int(len(w)), "r_half": r, "r_full": float(2 * r / (1 + r))}
    return out


def placebo(eng: pd.DataFrame, apps: pd.DataFrame, n: int = 200, seed: int = 0) -> dict:
    """Shuffle which defender made each engagement, within match and team, and re-measure reliability.

    If the ratings reflect individual defenders, reliability should collapse towards zero.
    """
    rng = np.random.default_rng(seed)
    res = {"per90": [], "per_engagement": []}
    groups = [idx.to_numpy() for _, idx in eng.groupby(["match_id", "team_id"]).groups.items()]
    pid = eng.player_id.to_numpy()
    for _ in range(n):
        shuffled = pid.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(pid[idx])
        s = split_half(eng.assign(player_id=shuffled), apps)
        for k in res:
            res[k].append(s[k]["r_full"])
    return {k: {"mean": float(np.nanmean(v)), "p95": float(np.nanpercentile(v, 95))} for k, v in res.items()}


def bootstrap_p90(eng: pd.DataFrame, apps: pd.DataFrame, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Resample whole matches with replacement; 95% interval for each player's credit per 90."""
    pm = player_match_table(eng, apps)
    matches = np.sort(pm.match_id.unique())
    C = pm.pivot_table(index="player_id", columns="match_id", values="credit", aggfunc="sum", fill_value=0)[matches]
    M = pm.pivot_table(index="player_id", columns="match_id", values="minutes", aggfunc="sum", fill_value=0)[matches]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(matches), np.full(len(matches), 1 / len(matches)), size=n)  # n x matches
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (C.to_numpy() @ W.T) / (M.to_numpy() @ W.T) * 90  # players x n
    return pd.DataFrame({"player_id": C.index,
                         "credit_p90_lo": np.nanpercentile(boot, 2.5, axis=1),
                         "credit_p90_hi": np.nanpercentile(boot, 97.5, axis=1)})
