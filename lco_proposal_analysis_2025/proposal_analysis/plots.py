"""Plots for the walkthrough."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def plot_monthly_rates(monthly, proposal_id, calendar_months=None):
    """Plot one dot and one interval for each available month."""
    if monthly.empty:
        raise ValueError(f"No assessed frames for {proposal_id}.")

    rows = monthly.set_index(pd.PeriodIndex(monthly["month"], freq="M")).sort_index()
    first_month, last_month = rows.index.min(), rows.index.max()
    if calendar_months is not None:
        calendar = pd.PeriodIndex(calendar_months, freq="M")
        first_month = min(first_month, calendar.min())
        last_month = max(last_month, calendar.max())
    months = pd.period_range(first_month, last_month, freq="M")
    rows = rows.reindex(months)
    rate = rows["failure_rate"]
    errors = np.vstack([rate - rows["lower_limit"], rows["upper_limit"] - rate])

    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    ax.errorbar(range(len(months)), rate, yerr=errors, fmt="o", capsize=3)
    tick_step = int(np.ceil(len(months) / 12))
    ticks = range(0, len(months), tick_step)
    ax.set_xticks(ticks, months[::tick_step].strftime("%b %Y"), rotation=35, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title=f"Monthly failure rate for {proposal_id}",
        xlabel="Month",
        ylabel="Failure rate",
        ylim=(0, min(1.05, max(0.05, rows["upper_limit"].max() * 1.10))),
    )
    ax.grid(axis="y", alpha=0.25)
    return fig


def draw_rate_intervals(ax, rows, positions, color):
    """Draw horizontal failure-rate dots and Wilson intervals."""
    rate = rows["failure_rate"]
    errors = np.vstack([rate - rows["lower_limit"], rows["upper_limit"] - rate])
    ax.errorbar(rate, positions, xerr=errors, fmt="o", capsize=3, color=color, zorder=2)
