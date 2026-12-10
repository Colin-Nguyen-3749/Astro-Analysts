"""Pictures for the monthly and overall rankings."""

from itertools import cycle

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .monthly import proposal_trends
from .plots import draw_rate_intervals


PROPOSAL_COLORS = ("#245e9b", "#087966", "#a54e20")


def plot_monthly_rankings(rankings, months):
    """Show each proposal's monthly rank, with earlier appearances easy to spot."""
    trends = proposal_trends(rankings)
    months = sorted(set(months))
    data = trends.reindex(columns=months).to_numpy(dtype=float, na_value=np.nan)
    if trends.empty:
        return empty_ranking("No proposals met the monthly ranking criteria.")

    fig, ax = plt.subplots(
        figsize=(10, max(3.2, 1.55 + len(trends) * 0.29)), layout="constrained"
    )
    labels = pd.PeriodIndex(months, freq="M").strftime("%b %y")
    ax.set_xticks(range(len(months)), labels)
    ax.set_yticks(range(len(trends)), trends["proposal_id"] + "  (" + trends["months_ranked"].astype(str) + ")")
    ax.set(xlim=(-0.5, len(months) - 0.5), ylim=(len(trends) - 0.5, -0.5))
    draw_rank_cells(ax, data)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Monthly top proposals by failure rate\nDarker = higher rank  ·  Parentheses show months ranked",
                 loc="left", pad=12)
    return fig


def draw_rank_cells(ax, data):
    """Label occupied cells and keep blanks visible as light grid squares."""
    colors = ("#15518b", "#3378ad", "#85b6d5", "#b5d0e5", "#d5e5f2")
    for (row, column), value in np.ndenumerate(data):
        rank = int(value) if np.isfinite(value) else None
        fill = "#f4f5f7" if rank is None else colors[min(rank, len(colors)) - 1]
        ax.add_patch(Rectangle((column - .47, row - .44), .94, .88, color=fill, lw=0))
        if rank is not None:
            color = "white" if rank <= 2 else "#1d3448"
            ax.text(column, row, str(rank), ha="center", va="center", color=color, fontsize=9)


def plot_overall_ranking(top, min_frames):
    """Plot pooled failure rates with intervals and the counts behind them."""
    if top.empty:
        return empty_ranking("No proposals met the overall ranking criteria.")

    fig, ax = plt.subplots(figsize=(8, 2.75), layout="constrained")
    for pos, color in zip(range(len(top)), cycle(PROPOSAL_COLORS)):
        draw_rate_intervals(ax, top.iloc[[pos]], [pos], color)
    labels = [
        f"{row.proposal_id}   ({row.failed_frames:,}/{row.known_frames:,})"
        for row in top.itertuples()
    ]
    upper = min(1.04, max(.3, top["upper_limit"].max() * 1.15))
    ax.set(yticks=range(len(top)), yticklabels=labels, xlim=(0, upper), xlabel="Failure rate")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=.25)
    ax.set_title(f"Highest overall failure rates\nAt least {min_frames} known frames per proposal", loc="left")
    return fig


def empty_ranking(message):
    """Leave a readable result when no proposals meet the chosen cutoff."""
    fig, ax = plt.subplots(figsize=(7, 1.75), layout="constrained")
    ax.set_axis_off()
    ax.text(.02, .5, message, va="center", transform=ax.transAxes)
    return fig
