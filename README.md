# The Role, Not the Player: what defensive numbers actually measure

*SkillCorner x PySport Analytics Cup 2.0, football track.* **Video:** [youtu.be/Q22caBBIU48](https://youtu.be/Q22caBBIU48)

## The question

Goals and assists are blind to defending, so analysts reach for defensive numbers: balls won, pressures and, increasingly, *possession value removed*. They look trustworthy because they repeat week to week.

But repeating is not the same as describing the player. **How much of a defender's number is the role they were given, and how much is the player?** We answer this for both halves of defending: engaging the ball carrier, and marking the players they might pass to.

## Method

The data is 20 A-League 2024/25 matches: SkillCorner dynamic events plus 10 fps broadcast tracking.

**On-ball: a turnover-aware value swing.** SkillCorner's possession value change (`possession_epv_delta_for`) does not go negative when the ball is lost; turnovers still average +0.0015. Whenever the ball changes hands (turnover, failed pass, clearance, offside), we set the end value to minus the opponent's expected possession value (EPV) at the start of their next possession. Changes of possession now average -0.055 EPV. Each of 17,051 on-ball engagements credits the defender with the value removed from the possession it targeted, split equally among co-engaging defenders.

**Off-ball: passing options denied.** For each of 48,278 passing options, SkillCorner gives the threat a completed pass would create (`xthreat`) and its completion probability (`xpass_completion`). The value an option carries that is unlikely to arrive, `xthreat × (1 − xpass_completion)`, is credited to the *marker*: the nearest defending outfielder in the tracking data (median 6.3 m away, on camera 86% of the time).

**Role vs execution.** A gradient-boosted model predicts each action's credit from the situation and the defender's position group. The situation covers location, value at stake, loss risk, phase, game state and attackers' positions; the model never sees *who* the defender is, nor (off-ball) where defenders stand. It is fitted leave-one-match-out.

- **Role** = expected credit: the situations a player's position puts them in.
- **Execution** = actual minus expected, averaged per action. How *many* actions a player gets is set by role, so totals are not used.

**How many matches until a number describes the player?** For each metric we compute the single-match intraclass correlation (ICC: the share of match-to-match variation that is stable between players), with 95% intervals from resampling players. The Spearman-Brown formula projects reliability after *k* matches. For execution we also run 500 placebos that shuffle which defender made each action within a match and team, and count only reliability above that baseline.

## Results

| Metric | Reliability, 1 match (95% CI) | Shuffled-placebo baseline (p) | Matches to reach 0.7 |
|---|---|---|---|
| Balls won per 90 (box-score style) | 0.61 (0.50 to 0.70) |  | 1.5 |
| On-ball: value removed per 90 | 0.45 (0.32 to 0.57) |  | 2.8 |
| On-ball role | 0.65 (0.55 to 0.74) |  | 1.2 |
| On-ball execution (per engagement) | 0.04 (-0.10 to 0.17) | 0.01 (p = 0.26) | 61 |
| Off-ball: value denied per 90 | 0.67 (0.58 to 0.76) |  | 1.1 |
| Off-ball role | 0.66 (0.58 to 0.74) |  | 1.2 |
| Off-ball execution (per option) | 0.15 (-0.01 to 0.31) | 0.07 (p = 0.09) | 27 |

![Reliability against matches observed](outputs/fig_reliability.png)

- **Defensive numbers stabilise almost immediately, because they describe the role.** Balls won and value denied reach 0.7 reliability within one to three matches, and so does role. Position group alone explains 61% of on-ball role.
- **The player's own part cannot yet be told from chance.** Neither on-ball (p = 0.26) nor off-ball execution (p = 0.09) is more repeatable than shuffled labels. Net of the placebo, the point estimates imply about 27 (off-ball) and 61 (on-ball) matches to reach 0.7. The median defender here has 2.
- **SkillCorner's own engagement flags agree.** For balls won, danger stopped or reduced, forced backward and beaten, role is repeatable (ICC 0.51 to 0.72) but execution never beats the placebo (all p > 0.15; `outputs/audit_examples.md`).
- **"Skill" can be role in disguise.** Without the marker's position in the expected model, off-ball execution looks twice as repeatable (0.29 vs 0.15) and even beats the placebo (p = 0.002). As a per-90 total it also appears to (p = 0.05), most likely because the volume of options a player marks is role.

## Why it matters

Ranking defenders by balls won or value removed after a handful of matches mostly ranks **positions and tactical roles**: useful for describing a system, but not evidence about the player. The practical rule for clubs:
- trust a defensive metric after about 2 matches as a description of the role;
- don't read individual quality into it until it survives a role model and a shuffled-label placebo;
- look first to off-ball marking, and expect to need at least a season of data.

`defcredit.audit.audit_metric()` runs this whole check (role model, reliability, placebo, matches needed) on any per-action defensive metric.

**Limitations.** Value models (EPV, xThreat, xPass) are SkillCorner's, used as provided. Nearest-defender marking ignores zonal responsibility, and about 14% of marker positions are extrapolated off camera. Engagements are credited for the whole targeted possession. A full season, which finalists may receive, would test whether off-ball execution emerges.

## Reproduce

Requires Python 3.11+ (tested on 3.13). From a clean environment:

```bash
git clone https://github.com/dr34m-steppin/Evaluating-Defense-The-Role-Not-the-Player.git && cd Evaluating-Defense-The-Role-Not-the-Player
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python download_data.py --with-tracking   # ~1.8 GB from a pinned commit of SkillCorner/opendata; no git-lfs needed
python run.py                             # ~4 minutes; writes everything to outputs/
python examples/audit_skillcorner_flags.py   # optional: audit SkillCorner's engagement flags
python -m pytest                          # optional: unit tests
```

Outputs go to `outputs/` (robustness checks in `summary.json`); seeds are fixed. Code is in `defcredit/`.

Data © SkillCorner, from the [SkillCorner open data](https://github.com/SkillCorner/opendata) release. Code: MIT (see `LICENSE.md`).
