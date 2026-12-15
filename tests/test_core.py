"""Unit tests for the parts of the method that are easy to get silently wrong. Run: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defcredit.decompose import icc1, icc_placebo, mean_icc, spearman_brown, units_needed  # noqa: E402
from defcredit.value import possession_swing  # noqa: E402


def _possessions(rows):
    cols = ["match_id", "period", "frame_start", "event_id", "team_id", "end_type",
            "possession_epv_for_start", "possession_epv_for_end"]
    df = pd.DataFrame(rows, columns=cols)
    df["event_type"] = "player_possession"
    return df


def test_turnover_swing_is_negative_and_uses_opponent_value():
    ev = _possessions([
        (1, 1, 10, "a", 100, "possession_loss", 0.05, 0.06),  # provider delta is positive on a loss
        (1, 1, 20, "b", 200, "pass", 0.03, 0.03),            # opponent starts with EPV 0.03
    ])
    s = possession_swing(ev).set_index("event_id")
    assert s.loc["a", "handover"]
    assert s.loc["a", "swing"] == pytest.approx(-0.03 - 0.05)


def test_failed_pass_counts_as_handover_but_shot_does_not():
    ev = _possessions([
        (1, 1, 10, "a", 100, "pass", 0.02, 0.025),   # pass, next possession is the opponent's
        (1, 1, 20, "b", 200, "shot", 0.04, 0.10),    # shot, next possession is the opponent's kick-off
        (1, 1, 30, "c", 100, "pass", 0.01, 0.01),
    ])
    s = possession_swing(ev).set_index("event_id")
    assert s.loc["a", "handover"] and s.loc["a", "swing"] == pytest.approx(-0.04 - 0.02)
    assert not s.loc["b", "handover"] and s.loc["b", "swing"] == pytest.approx(0.10 - 0.04)


def test_retained_possession_and_period_boundary_keep_provider_end_value():
    ev = _possessions([
        (1, 1, 10, "a", 100, "pass", 0.02, 0.03),
        (1, 1, 20, "b", 100, "pass", 0.03, 0.035),   # last of the period: no next possession
        (1, 2, 5, "c", 200, "pass", 0.02, 0.02),
    ])
    s = possession_swing(ev).set_index("event_id")
    assert s.loc["a", "swing"] == pytest.approx(0.01)
    assert not s.loc["b", "handover"] and s.loc["b", "swing"] == pytest.approx(0.005)


def test_icc_recovers_known_value():
    rng = np.random.default_rng(0)
    players, per = 400, 6
    g = np.repeat(np.arange(players), per)
    v = rng.normal(size=players)[g] * 1.0 + rng.normal(size=players * per) * 1.0  # true ICC = 0.5
    assert icc1(pd.Series(v), pd.Series(g)) == pytest.approx(0.5, abs=0.05)


def test_icc_near_zero_for_pure_noise():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(300), 5)
    assert abs(icc1(pd.Series(rng.normal(size=1500)), pd.Series(g))) < 0.05


def test_spearman_brown_and_units_needed_are_consistent():
    rho = 0.2
    k = units_needed(rho, 0.7)
    assert spearman_brown(rho, np.array([k]))[0] == pytest.approx(0.7)
    assert units_needed(0.0) == np.inf and units_needed(-0.1) == np.inf


def test_placebo_finds_real_player_effect_and_not_a_fake_one():
    rng = np.random.default_rng(2)
    rows = []
    skill = {p: rng.normal() for p in range(40)}
    for m in range(8):
        for team, players in [(1, range(0, 20)), (2, range(20, 40))]:
            for p in players:
                for _ in range(15):
                    rows.append((m, team, p, skill[p] * 0.5 + rng.normal()))
    df = pd.DataFrame(rows, columns=["match_id", "team_id", "player_id", "v"])
    real = icc_placebo(df, "player_id", "team_id", "v", None, n=50, stat="mean")
    assert real["p_value"] < 0.05
    fake = icc_placebo(df.assign(v=rng.normal(size=len(df))), "player_id", "team_id", "v", None, n=50, stat="mean")
    assert fake["p_value"] > 0.05
    assert mean_icc(df, "player_id", "v") > 0.3
