"""Figure: how many matches until a defensive number describes the player?"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .decompose import spearman_brown

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [  # fixed categorical order (validated: light surface, CVD-safe adjacent pairs)
    ("balls_won_p90", "Balls won per 90 (box-score style)", "Balls won", "#2a78d6"),
    ("offball_denied_p90", "Off-ball value denied per 90 (marking)", "Value denied", "#eb6834"),
    ("offball_execution_per_option", "Off-ball execution: per option, above expected for the role, net of placebo",
     "Off-ball execution", "#1baf7a"),
    ("execution_per_engagement", "On-ball execution: per engagement, above expected for the role, net of placebo",
     "On-ball execution", "#eda100"),
]


def reliability_curves(table: pd.DataFrame, path, median_matches: float, season_matches: int = 26,
                       target: float = 0.7) -> None:
    k = np.arange(1, 31)
    t = table.set_index("metric")
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ends = []
    for metric, label, short, color in SERIES:
        row = t.loc[metric]
        # execution lines count only reliability above the shuffled-placebo baseline
        mid = spearman_brown(row.icc_one_match_adj, k)
        lo, hi = spearman_brown(row.icc_lo_adj, k), spearman_brown(row.icc_hi_adj, k)
        if metric != "execution_per_engagement":  # its interval would bury the off-ball band; it is in the table
            ax.fill_between(k, lo, hi, color=color, alpha=0.14, linewidth=0)
        dashed = "execution" in metric  # not distinguishable from the shuffled placebo: draw as tentative
        ax.plot(k, mid, color=color, linewidth=2, label=label, solid_capstyle="round",
                linestyle=(0, (5, 3)) if dashed else "-")
        ends.append([mid[-1], short])
    # direct labels at the line ends, nudged apart so overlapping curves stay readable
    ends.sort(reverse=True)
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.06)
    for y, txt in ends:
        ax.text(k[-1] + 0.4, y, txt, va="center", fontsize=9, color=INK)

    ax.axhline(target, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(4, target + 0.015, f"reliability {target}", fontsize=8, color=INK2)
    for x, txt in [(median_matches, f"median player\nin this data ({median_matches:g} matches)"),
                   (season_matches, f"one regular\nseason ({season_matches})")]:
        ax.axvline(x, color=GRID, linewidth=1.5, zorder=0)
        left = x > 15
        ax.text(x + (-0.3 if left else 0.3), 0.24 if left else 0.50, txt, fontsize=8, color=INK2, va="bottom",
                ha="right" if left else "left")

    ax.set_xlim(1, 30)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Matches observed", color=INK2, fontsize=9)
    ax.set_ylabel("Reliability (agreement with a repeat sample)", color=INK2, fontsize=9)
    ax.set_title("Defensive numbers settle in a match or two. The player's own part can't yet be told from chance.",
                 loc="left", fontsize=10, color=INK, pad=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=1, frameon=False, fontsize=8)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.text(0.01, 0.005, "Lines: Spearman-Brown projection of single-match ICC. Dashed: execution, net of shuffled-placebo "
             "baseline, not significant.\nBands: 95% interval, players resampled; on-ball execution interval in the table. "
             "Data: SkillCorner A-League 2024/25 open data, 20 matches.", fontsize=6.5, color=INK2)
    plt.subplots_adjust(right=0.83, bottom=0.33)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
