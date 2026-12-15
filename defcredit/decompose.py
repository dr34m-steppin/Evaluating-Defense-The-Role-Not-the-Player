"""Role vs execution: how much of a defender's value is the job, and how much is the player?

Each engagement's credit (value removed from the opponent, split between co-engaging defenders)
is split into
    role       = expected credit given the situation (where, EPV at stake, loss risk, phase, ...)
    execution  = credit above that expectation
so that raw = role + execution.

Reliability is measured with the one-way intraclass correlation (ICC(1)) across a player's
matches: the share of match-to-match variance that is stable between players. The
Spearman-Brown formula then projects reliability for k matches, and the number of matches
needed to reach a target reliability. Intervals come from resampling players.
"""
import numpy as np
import pandas as pd

from .evaluate import player_match_table


def icc_codes(v: np.ndarray, codes: np.ndarray) -> float:
    """One-way random-effects ICC(1) for unbalanced groups; `codes` are integer group labels.

    Groups with fewer than two observations are dropped.
    """
    ok = ~np.isnan(v)
    v, codes = v[ok], codes[ok]
    _, codes = np.unique(codes, return_inverse=True)
    n = np.bincount(codes)
    keep = n[codes] >= 2
    v, codes = v[keep], codes[keep]
    _, codes = np.unique(codes, return_inverse=True)
    n = np.bincount(codes).astype(float)
    k, N = len(n), len(v)
    if k < 3:
        return np.nan
    means = np.bincount(codes, weights=v) / n
    grand = v.mean()
    msb = np.sum(n * (means - grand) ** 2) / (k - 1)
    msw = np.sum((v - means[codes]) ** 2) / (N - k)
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    sb2 = (msb - msw) / n0
    return float(sb2 / (sb2 + msw))


def icc1(values: pd.Series, groups: pd.Series) -> float:
    """One-way random-effects ICC for unbalanced groups (groups with >= 2 observations)."""
    _, codes = np.unique(groups.to_numpy(), return_inverse=True)
    return icc_codes(values.to_numpy(dtype=float), codes)


def _player_bootstrap(groups: np.ndarray, n_boot: int, seed: int):
    """Yield (row index, new group code) arrays for player-level resampling with replacement."""
    rng = np.random.default_rng(seed)
    _, codes = np.unique(groups, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes))]
    k = len(starts) - 1
    for _ in range(n_boot):
        pick = rng.integers(0, k, size=k)
        lens = starts[pick + 1] - starts[pick]
        rows = np.concatenate([order[starts[p]:starts[p + 1]] for p in pick])
        yield rows, np.repeat(np.arange(k), lens)


def spearman_brown(rho: float, k: np.ndarray) -> np.ndarray:
    rho = max(rho, 0.0)
    return k * rho / (1 + (k - 1) * rho)


def units_needed(rho: float, target: float = 0.7) -> float:
    if not rho > 0:
        return np.inf
    return target * (1 - rho) / ((1 - target) * rho)


def per_match_metrics(eng: pd.DataFrame, apps: pd.DataFrame, min_minutes: float = 45.0,
                      min_engagements: int = 10) -> pd.DataFrame:
    """Per-90 metrics, plus execution per engagement (quality), for each player-match."""
    quality = eng.groupby(["player_id", "match_id"]).credit_above_expected.agg(["mean", "size"])
    quality = quality[quality["size"] >= min_engagements]["mean"].rename("execution_per_engagement")
    e = eng.assign(raw=eng.credit_raw / eng.n_engagers, role=eng.credit_expected / eng.n_engagers)
    pm = player_match_table(e, apps, "raw").rename(columns={"credit": "raw"})
    for col in ["role", "credit_above_expected"]:
        pm = pm.merge(player_match_table(e, apps, col)[["player_id", "match_id", "credit"]]
                      .rename(columns={"credit": col}), on=["player_id", "match_id"])
    pm = pm[pm.minutes >= min_minutes].copy()
    f = 90.0 / pm.minutes
    out = pd.DataFrame({
        "player_id": pm.player_id, "match_id": pm.match_id, "position_group": pm.position_group,
        "balls_won_p90": pm.balls_won * f,
        "engagements_p90": pm.engagements * f,
        "raw_value_p90": pm.raw * f,
        "role_value_p90": pm.role * f,
        "execution_p90": pm.credit_above_expected * f,
    })
    return out.join(quality, on=["player_id", "match_id"])


METRICS = {
    "balls_won_p90": "Balls won per 90 (box-score style)",
    "engagements_p90": "Engagements per 90",
    "raw_value_p90": "Value removed per 90 (raw)",
    "role_value_p90": "Role: expected value per 90",
    "execution_p90": "Execution: value above expected per 90",
}


def per90_icc(df: pd.DataFrame, id_col: str, value_col: str, apps: pd.DataFrame,
              min_minutes: float = 45.0) -> float:
    """Single-match ICC of a per-90 sum of `value_col` per player, over appearances with enough minutes."""
    s = df.groupby([id_col, "match_id"])[value_col].sum().rename("v").reset_index() \
          .rename(columns={id_col: "player_id"})
    a = apps[apps.minutes >= min_minutes].merge(s, on=["player_id", "match_id"], how="left").fillna({"v": 0.0})
    return icc1(a.v / a.minutes * 90, a.player_id)


def mean_icc(df: pd.DataFrame, id_col: str, value_col: str, apps: pd.DataFrame = None,
             min_actions: int = 10, min_minutes: float = 45.0) -> float:
    """Single-match ICC of a player's *average* per action (quality), over player-matches with enough actions.

    Unlike a per-90 total, this does not depend on how many actions a player gets, which is set by role.
    With `apps`, uses the same appearances as the reliability table (at least `min_minutes` played).
    """
    q = df.groupby([id_col, "match_id"])[value_col].agg(["mean", "size"]).reset_index()
    q = q[q["size"] >= min_actions]
    if apps is not None:
        ok = apps.loc[apps.minutes >= min_minutes, ["player_id", "match_id"]].rename(columns={"player_id": id_col})
        q = q.merge(ok, on=[id_col, "match_id"])
    return icc1(q["mean"], q[id_col])


def icc_placebo(df: pd.DataFrame, id_col: str, team_col: str, value_col: str, apps: pd.DataFrame,
                n: int = 200, seed: int = 0, stat: str = "mean", min_actions: int = 10) -> dict:
    """Shuffle which defender is credited, within match and team, and recompute the single-match ICC.

    Each player keeps their number of credited actions in each match; only *which* actions they are
    is randomised. Execution that reflects the player should beat this distribution.
    stat="mean" tests per-action quality, stat="per90" tests the per-90 total.
    """
    if stat == "mean":
        def statistic(d, i, v, a):
            return mean_icc(d, i, v, a, min_actions)
    else:
        statistic = per90_icc
    observed = statistic(df, id_col, value_col, apps)
    rng = np.random.default_rng(seed)
    d = df.reset_index(drop=True)
    groups = list(d.groupby(["match_id", team_col]).indices.values())
    ids = d[id_col].to_numpy()
    sims = []
    for _ in range(n):
        s = ids.copy()
        for ix in groups:
            s[ix] = rng.permutation(ids[ix])
        sims.append(statistic(d.assign(**{id_col: s}), id_col, value_col, apps))
    sims = np.array(sims)
    return {"observed_icc": float(observed), "placebo_mean": float(np.nanmean(sims)),
            "placebo_p95": float(np.nanpercentile(sims, 95)),
            "p_value": float((np.sum(sims >= observed) + 1) / (len(sims) + 1))}


def reliability_table(pmm: pd.DataFrame, n_boot: int = 1000, seed: int = 0, target: float = 0.7,
                      metrics: dict | None = None) -> pd.DataFrame:
    """Single-match ICC per metric with 95% intervals from resampling players."""
    metrics = metrics or METRICS
    vals = {m: pmm[m].to_numpy(dtype=float) for m in metrics}
    boots = {m: [] for m in metrics}
    for rows, codes in _player_bootstrap(pmm.player_id.to_numpy(), n_boot, seed):
        for m in metrics:
            boots[m].append(icc_codes(vals[m][rows], codes))
    out = []
    for m, label in metrics.items():
        rho = icc1(pmm[m], pmm.player_id)
        lo, hi = np.nanpercentile(boots[m], [2.5, 97.5])
        out.append({
            "metric": m, "label": label, "icc_one_match": rho, "icc_lo": lo, "icc_hi": hi,
            "matches_for_target": units_needed(rho, target),
            "matches_for_target_best_case": units_needed(hi, target),  # using the upper ICC bound
        })
    out = pd.DataFrame(out)
    out.attrs["n_player_matches"] = int(len(pmm))
    out.attrs["n_players_2plus"] = int((pmm.groupby("player_id").size() >= 2).sum())
    return out


def action_level_icc(values: pd.Series, players: pd.Series, matches: pd.Series, n_boot: int = 1000,
                     seed: int = 0, target: float = 0.7) -> dict:
    """ICC of execution on single actions (engagements or marked options).

    Many more observations than the per-match ICC, but actions in the same match share an opponent
    and a game, which inflates it: treat it as an optimistic bound.
    """
    v = values.to_numpy(dtype=float)
    rho = icc1(values, players)
    boots = [icc_codes(v[rows], codes) for rows, codes in _player_bootstrap(players.to_numpy(), n_boot, seed)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    per_match = pd.DataFrame({"p": players, "m": matches}).groupby(["p", "m"]).size().median()
    return {"icc_one_action": float(rho), "icc_lo": float(lo), "icc_hi": float(hi),
            "actions_for_target": units_needed(rho, target),
            "median_actions_per_player_match": float(per_match),
            "matches_for_target": units_needed(rho, target) / per_match,
            "matches_for_target_best_case": units_needed(hi, target) / per_match}


def role_explained_by_position(pmm: pd.DataFrame) -> float:
    """Share of player-match variance in role value explained by position group alone."""
    v = pmm.role_value_p90
    fitted = pmm.groupby("position_group").role_value_p90.transform("mean")
    return float(1 - ((v - fitted) ** 2).sum() / ((v - v.mean()) ** 2).sum())
