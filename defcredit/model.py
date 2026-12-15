"""Expected credit from context, fitted leave-one-match-out.

The expected model only sees the situation a defender walks into, never who the defender
is or what happened next. A defender's credit above expected is what is left over.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

NUMERIC = ["x_start", "y_start", "target_epv_start", "xloss_player_possession_start",
           "minute_start", "n_engagers"]
CATEGORICAL = ["event_subtype", "third_start", "channel_start",
               "team_in_possession_phase_type", "team_out_of_possession_phase_type",
               "game_state", "player_in_possession_position",
               "defender_position_group"]  # role includes the position a player is asked to play
FEATURES = NUMERIC + CATEGORICAL


def _design(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def fit_expected(eng: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    X = _design(eng)
    # fix category levels globally so every fold sees the same codes
    for c in CATEGORICAL:
        X[c] = X[c].cat.set_categories(sorted(X[c].dropna().unique()))
    y = eng.credit_raw.to_numpy()
    pred = np.full(len(eng), np.nan)
    for mid in eng.match_id.unique():
        test = (eng.match_id == mid).to_numpy()
        m = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=1.0, categorical_features="from_dtype",
            random_state=seed,
        )
        m.fit(X[~test], y[~test])
        pred[test] = m.predict(X[test])
    out = eng.copy()
    out["credit_expected"] = pred
    # split the residual between defenders engaging the same possession
    out["credit_above_expected"] = (out.credit_raw - out.credit_expected) / out.n_engagers
    return out


def model_r2(eng: pd.DataFrame) -> dict:
    y, p = eng.credit_raw.to_numpy(), eng.credit_expected.to_numpy()
    sst = np.sum((y - y.mean()) ** 2)
    return {"r2_out_of_match": float(1 - np.sum((y - p) ** 2) / sst),
            "n_engagements": int(len(y))}
