"""The audit should call a role-only metric 'role' and find a real player effect. Run: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defcredit.audit import audit_metric  # noqa: E402


def _league(skill_sd: float, seed: int = 0):
    """10 matches, 2 teams of 10 players; each action's value depends on position and location,
    plus (optionally) a persistent player skill."""
    rng = np.random.default_rng(seed)
    positions = ["CB", "FB", "MF", "FW"]
    players = {p: (p // 10, positions[p % 4], rng.normal() * skill_sd) for p in range(20)}
    actions, apps = [], []
    for m in range(10):
        for pid, (team, pos, skill) in players.items():
            apps.append((pid, m, 90.0, pos))
            n = rng.integers(15, 35) + (15 if pos == "FW" else 0)  # forwards get more actions (role)
            x = rng.uniform(-50, 50, n)
            base = {"CB": 0.2, "FB": 0.0, "MF": -0.1, "FW": 0.3}[pos] + 0.004 * x
            v = base + skill + rng.normal(size=n)
            actions += [(pid, team, m, xi, vi) for xi, vi in zip(x, v)]
    a = pd.DataFrame(actions, columns=["player_id", "team_id", "match_id", "x", "value"])
    a["zone"] = np.where(a.x > 0, "att", "def")
    ap = pd.DataFrame(apps, columns=["player_id", "match_id", "minutes", "position_group"])
    return a, ap


def test_role_only_metric_is_called_role():
    a, ap = _league(skill_sd=0.0)
    r = audit_metric(a, ap, "value", numeric=["x"], categorical=["zone"], n_boot=50, n_placebo=100)
    t = r.table.set_index("metric")
    assert t.loc["role_p90", "icc_one_match"] > 0.5      # role is very repeatable
    assert r.placebo["p_value"] > 0.05                    # but execution is not the player
    assert "role" in r.verdict


def test_real_player_skill_is_detected():
    a, ap = _league(skill_sd=0.3)
    r = audit_metric(a, ap, "value", numeric=["x"], categorical=["zone"], n_boot=50, n_placebo=100)
    assert r.placebo["p_value"] < 0.05
    assert r.table.set_index("metric").loc["execution_per_action", "matches_for_target"] < 20
    assert "detectable" in r.verdict
    assert "execution per action" in r.report()
