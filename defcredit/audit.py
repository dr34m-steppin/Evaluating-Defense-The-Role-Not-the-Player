"""Audit any per-action defensive metric: is it the role, or the player?

    from defcredit.audit import audit_metric
    result = audit_metric(actions, apps, value="won_ball",
                          numeric=["x_start", "y_start"], categorical=["event_subtype"])
    print(result.report())

`actions` has one row per defensive action, with at least `player_id`, `team_id` (the defending
team), `match_id`, the metric column and the context columns. `apps` has one row per player per
match with `player_id`, `match_id` and `minutes` (see defcredit.load.load_appearances).

The audit
  1. fits an expected model of the metric from context and the player's position group only,
     leave-one-match-out, so it never sees who the player is (role = expected value);
  2. takes execution = actual minus expected, averaged per action (the number of actions a
     player gets is set by role, so totals are not used for execution);
  3. measures single-match reliability (ICC) of the raw per-90 metric, role per 90 and execution
     per action, with 95% intervals from resampling players;
  4. runs a shuffled-label placebo for execution (who made each action is shuffled within a
     match and team) and counts only reliability above that baseline;
  5. reports how many matches each needs to reach a target reliability.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .decompose import icc_placebo, reliability_table, units_needed


@dataclass
class AuditResult:
    metric: str
    table: pd.DataFrame
    placebo: dict
    r2_out_of_match: float
    actions: pd.DataFrame = field(repr=False)
    target: float = 0.7

    @property
    def verdict(self) -> str:
        p = self.placebo["p_value"]
        if p < 0.05:
            return "execution beats the shuffled placebo: there is a detectable player signal"
        if p < 0.10:
            return "execution is borderline against the shuffled placebo: suggestive, not established"
        return "execution cannot be told from the shuffled placebo: the metric mostly measures the role"

    def report(self) -> str:
        def m(x):
            return "never" if not np.isfinite(x) else ("< 1" if x < 1 else f"{x:.1f}" if x < 10 else f"{x:.0f}")
        lines = [f"Audit of '{self.metric}'  (expected-model R2 out of match: {self.r2_out_of_match:.2f})",
                 f"{'component':<28}{'ICC, 1 match (95% CI)':<26}{f'matches to {self.target}':>16}"]
        for _, r in self.table.iterrows():
            lines.append(f"{r.label:<28}{f'{r.icc_one_match:+.2f} ({r.icc_lo:+.2f} to {r.icc_hi:+.2f})':<26}"
                         f"{m(r.matches_for_target):>16}")
        p = self.placebo
        lines.append(f"execution placebo baseline {p['placebo_mean']:+.2f}, p = {p['p_value']:.2f}: {self.verdict}")
        return "\n".join(lines)


def fit_expected_loo(df: pd.DataFrame, target: str, numeric: list, categorical: list,
                     group: str = "match_id", seed: int = 0) -> np.ndarray:
    """Leave-one-group-out predictions of `target` from the given context columns."""
    X = df[numeric + categorical].copy()
    for c in categorical:
        X[c] = pd.Categorical(X[c], categories=sorted(X[c].dropna().unique()))
    y = df[target].to_numpy(dtype=float)
    pred = np.full(len(df), np.nan)
    for g in df[group].unique():
        test = (df[group] == g).to_numpy()
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=50, l2_regularization=1.0,
                                              categorical_features="from_dtype", random_state=seed)
        model.fit(X[~test], y[~test])
        pred[test] = model.predict(X[test])
    return pred


def apply_placebo(t: pd.DataFrame, placebo: dict, target: float = 0.7) -> pd.DataFrame:
    """For metrics with a placebo, count only reliability above the shuffled-placebo baseline."""
    t = t.copy()
    t["placebo_mean"] = t.metric.map(lambda k: placebo[k]["placebo_mean"] if k in placebo else 0.0)
    t["placebo_p"] = t.metric.map(lambda k: placebo[k]["p_value"] if k in placebo else np.nan)
    for c in ["icc_one_match", "icc_lo", "icc_hi"]:
        t[c + "_adj"] = t[c] - t.placebo_mean
    t["matches_for_target"] = t.icc_one_match_adj.map(lambda r: units_needed(r, target))
    t["matches_for_target_best_case"] = t.icc_hi_adj.map(lambda r: units_needed(r, target))
    return t


def audit_metric(actions: pd.DataFrame, apps: pd.DataFrame, value: str, numeric: list, categorical: list,
                 position: str = "position_group", min_minutes: float = 45.0, min_actions: int = 10,
                 n_boot: int = 500, n_placebo: int = 300, seed: int = 0, target: float = 0.7) -> AuditResult:
    """Split a defensive metric into role and execution and test whether execution reflects the player."""
    need = {"player_id", "team_id", "match_id", value, *numeric, *categorical}
    missing = need - set(actions.columns)
    if missing:
        raise KeyError(f"actions is missing columns: {sorted(missing)}")
    a = actions.dropna(subset=[value]).reset_index(drop=True).copy()
    a[value] = a[value].astype(float)
    if position and position not in a.columns:
        pos = apps.drop_duplicates(["player_id", "match_id"]).set_index(["player_id", "match_id"])[position]
        a[position] = pos.reindex(pd.MultiIndex.from_frame(a[["player_id", "match_id"]])).to_numpy()
    cats = categorical + ([position] if position else [])
    a["expected"] = fit_expected_loo(a, value, numeric, cats, seed=seed)
    a["execution"] = a[value] - a["expected"]
    y = a[value].to_numpy()
    r2 = float(1 - np.sum((y - a.expected) ** 2) / np.sum((y - y.mean()) ** 2))

    # one row per appearance with enough minutes; players with no actions count as zero per 90
    g = a.groupby(["player_id", "match_id"]).agg(raw=(value, "sum"), role=("expected", "sum"),
                                                  quality=("execution", "mean"), n=("execution", "size"))
    pm = apps[apps.minutes >= min_minutes][["player_id", "match_id", "minutes"]].join(g, on=["player_id", "match_id"])
    pm[["raw", "role", "n"]] = pm[["raw", "role", "n"]].fillna(0.0)
    pm.loc[pm.n < min_actions, "quality"] = np.nan
    per90 = 90.0 / pm.minutes
    pm = pd.DataFrame({"player_id": pm.player_id, "match_id": pm.match_id,
                       "raw_p90": pm.raw * per90, "role_p90": pm.role * per90, "execution_per_action": pm.quality})
    labels = {"raw_p90": f"{value} per 90 (raw)", "role_p90": "role per 90",
              "execution_per_action": "execution per action"}
    table = reliability_table(pm, n_boot=n_boot, seed=seed, target=target, metrics=labels)
    placebo = icc_placebo(a, "player_id", "team_id", "execution", apps, n=n_placebo, seed=seed,
                          stat="mean", min_actions=min_actions)
    table = apply_placebo(table, {"execution_per_action": placebo}, target)
    return AuditResult(metric=value, table=table, placebo=placebo, r2_out_of_match=r2, actions=a, target=target)
