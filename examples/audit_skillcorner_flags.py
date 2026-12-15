"""Worked example: audit SkillCorner's own on-ball engagement outcome flags with audit_metric.

    python examples/audit_skillcorner_flags.py      # events only, no tracking needed (~5 min)

Writes outputs/audit_examples.md. Each flag is a 0/1 outcome per engagement; the audit asks
whether a player's rate is their own or the role they play.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from defcredit.audit import audit_metric  # noqa: E402
from defcredit.load import load_appearances, load_events  # noqa: E402
from defcredit.value import engagements_with_value  # noqa: E402

NUMERIC = ["x_start", "y_start", "target_epv_start", "xloss_player_possession_start", "minute_start"]
CATEGORICAL = ["event_subtype", "third_start", "channel_start", "team_in_possession_phase_type",
               "team_out_of_possession_phase_type", "game_state", "player_in_possession_position"]
FLAGS = {
    "ball_won": "Ball won (possession changes hands)",
    "stop_possession_danger": "Stops possession danger",
    "reduce_possession_danger": "Reduces possession danger",
    "force_backward": "Forces play backward",
    "beaten_by_possession": "Beaten by the carrier",
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = ROOT / "data" / "skillcorner"
    eng = engagements_with_value(load_events(data))
    eng["ball_won"] = eng.handover
    apps = load_appearances(data)
    rows = ["| SkillCorner engagement flag | Raw rate per 90 | Role per 90 | Execution per engagement "
            "(placebo p) | Verdict |", "|---|---|---|---|---|"]
    for col, label in FLAGS.items():
        r = audit_metric(eng, apps, col, NUMERIC, CATEGORICAL)
        print(r.report(), "\n", flush=True)
        t = r.table.set_index("metric")
        verdict = "player" if r.placebo["p_value"] < 0.05 else "borderline" if r.placebo["p_value"] < 0.10 else "role"
        rows.append(f"| {label} | {t.loc['raw_p90', 'icc_one_match']:.2f} | {t.loc['role_p90', 'icc_one_match']:.2f} | "
                    f"{t.loc['execution_per_action', 'icc_one_match']:.2f} (p = {r.placebo['p_value']:.2f}) | {verdict} |")
    out = "Single-match reliability (ICC). Produced by `examples/audit_skillcorner_flags.py`.\n\n" + "\n".join(rows) + "\n"
    (ROOT / "outputs" / "audit_examples.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
