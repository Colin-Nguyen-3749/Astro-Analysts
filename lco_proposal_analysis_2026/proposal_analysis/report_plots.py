"""Figures for the report's proposal questions."""

from calendar import month_abbr

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd


COLORS = ("#225172", "#a3420d", "#11756f")
GRAY = "#475569"


def rate_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#aab4be")
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="y", color="#dce2e7", linewidth=.8)
    ax.set_axisbelow(True)


def across_years(counts, proposals, years):
    """Plot failure rates from identical calendar windows."""
    fig, ax = plt.subplots(figsize=(8.2, 4.75))
    fig.subplots_adjust(left=.11, right=.96, top=.77, bottom=.25)
    for proposal, color, marker, label_offset in zip(proposals, COLORS, ("o", "s", "D"), (11, -15, 11)):
        rates = counts.loc[counts["proposal_id"].eq(proposal)].set_index("year")["failure_rate"].reindex(years)
        ax.plot(years, rates, color=color, marker=marker, linewidth=2, label=proposal)
        for year, rate in rates.dropna().items():
            ax.annotate(f"{rate:.1%}", (year, rate), xytext=(0, label_offset),
                        textcoords="offset points", color=color, ha="center", va="center")
    ax.set(xticks=years, xlim=(years[0] - .22, years[-1] + .22), ylim=(0, 1.07), ylabel="Observed failure rate")
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3, frameon=False)
    fig.text(.11, .92, "Failure rates for the same proposals across years", fontsize=16, weight="bold")
    fig.text(.11, .86, "Assessed frames from January 1 through November 25 of each year", color=GRAY)
    fig.text(.11, .04, "The two KEY proposals have no assessed frames in the 2026 sample.", color=GRAY)
    rate_style(ax)
    return fig


def selected_monthly_ranks(rankings, examples, last_observed_month):
    """Show the ranks of selected proposals among all eligible proposals."""
    records, labels = [], []
    for year, proposal in examples:
        months = [f"{year}-{month:02d}" for month in range(1, 13)]
        selection = rankings.loc[rankings["proposal_id"].eq(proposal) & rankings["month"].isin(months)]
        records.append(selection.set_index("month")["rank"].reindex(months).to_numpy(dtype=float))
        labels.append(f"{year}  {proposal}")

    cmap = ListedColormap(["#204c64", "#387589", "#75a8b5", "#aad0d5", "#d8e9eb"]).with_extremes(bad="#f2f3f4")
    fig, ax = plt.subplots(figsize=(7.5, 3.1), layout="constrained")
    ax.imshow(records, cmap=cmap, norm=BoundaryNorm(np.arange(.5, 6), cmap.N), aspect="auto")
    ax.set_xticks(range(12), list(month_abbr)[1:])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for (row, col), value in np.ndenumerate(np.array(records)):
        month = f"{examples[row][0]}-{col + 1:02d}"
        if month > last_observed_month:
            ax.text(col, row, "×", ha="center", va="center", color=GRAY)
        elif np.isfinite(value):
            color = "white" if value <= 2 else "#142e3a"
            ax.text(col, row, int(value), ha="center", va="center", color=color, weight="bold")
    ax.set_xlabel("Cell values show rank. × marks December 2026, outside the sample.")
    return fig


def condition_rates(rows, label):
    """Plot a single proposal's rates with Wilson intervals and counts."""
    rows = rows.sort_values("failure_rate", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 1.7 + len(rows) * .32), layout="constrained")
    for index, row in enumerate(rows.itertuples()):
        color = "#14675d" if index == 0 else "#788996"
        rate = row.failure_rate
        ax.errorbar(rate, index, xerr=[[rate - row.lower_limit], [row.upper_limit - rate]],
                    fmt="o", markersize=6, capsize=3, color=color)
        ax.annotate(f"{row.failed_frames:,}/{row.known_frames:,}", (1, index), xycoords=("axes fraction", "data"),
                    xytext=(7, 0), textcoords="offset points", ha="left", va="center", annotation_clip=False)
    ax.set_yticks(range(len(rows)), rows["condition"])
    ax.set(ylim=(len(rows) - .5, -.5), xlim=(0, min(1, np.ceil(rows["upper_limit"].max() * 10) / 10)),
           xlabel="Failure rate", ylabel=label)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.24)
    ax.set_axisbelow(True)
    return fig


def site_over_time(counts):
    """Show monthly failure rates, including gaps without assessed frames."""
    months = pd.period_range("2025-11", "2026-11", freq="M")
    rows = counts.set_index("month").reindex(months.astype(str))
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    fig.subplots_adjust(left=.105, right=.97, top=.92, bottom=.24)
    ax.axvline(1.5, color="#8c98a1", linestyle="--", linewidth=1)
    observed = rows["known_frames"].notna()
    ax.vlines(x[observed], 0, rows.loc[observed, "failure_rate"], color=COLORS[2], linewidth=1.6)
    ax.scatter(x[observed], rows.loc[observed, "failure_rate"], color=COLORS[2], s=34, zorder=3, clip_on=False)
    for position, row in zip(x[observed], rows.loc[observed].itertuples()):
        ax.annotate(f"{int(row.failed_frames)}/{int(row.known_frames)}", (position, row.failure_rate),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=GRAY)
    ax.set(xlim=(-.38, len(months) - .62), ylim=(0, 1.135), ylabel="Observed failure rate")
    ax.set_xticks(x, [m.strftime("%b\n%Y") if i in (0, 2) else m.strftime("%b") for i, m in enumerate(months)])
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(.105, .035, "Labels show failed / assessed frames. Blank months have no assessed frames at lsc.", fontsize=9, color=GRAY)
    rate_style(ax)
    return fig


def instrument_over_time(counts):
    """Show monthly failure counts for the two instruments at lsc."""
    months = pd.period_range("2026-01", "2026-11", freq="M")
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(8.6, 3.05))
    fig.subplots_adjust(left=.105, right=.97, top=.92, bottom=.22)
    for instrument, color, offset in [("sq34", COLORS[0], -.17), ("sq43", COLORS[2], .17)]:
        rows = counts.loc[counts["instrument_id"].eq(instrument)].set_index("month").reindex(months.astype(str))
        observed = rows["known_frames"].notna()
        ax.bar(x[observed] + offset, rows.loc[observed, "failed_frames"], width=.31, color=color, label=instrument)
        zeros = observed & rows["failed_frames"].eq(0)
        ax.scatter(x[zeros] + offset, np.zeros(zeros.sum()), marker="_", color=color, s=62, zorder=3, clip_on=False)
        if instrument == "sq43":
            peak = rows.loc[observed, "failed_frames"].idxmax()
            failed, total = rows.loc[peak, ["failed_frames", "known_frames"]].astype(int)
            ax.annotate(f"{failed} failures in {total} frames", (months.get_loc(pd.Period(peak, freq="M")) + offset, failed),
                        xytext=(0, 7), textcoords="offset points", ha="center", color=GRAY)
    ax.set_xticks(x, [m.strftime("%b") for m in months])
    ax.set(xlim=(-.46, len(months) - .54), ylim=(0, counts["failed_frames"].max() * 1.18), ylabel="Failed frames")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.legend(frameon=False, loc="upper right", ncols=2)
    fig.text(.105, .035, "A dash marks zero failures in an observed month. Blank positions have no assessed frames.", fontsize=9, color=GRAY)
    rate_style(ax)
    return fig


def numeric_checks(pixel_scales, saturation_rates, case_id):
    """Compare within-proposal pixel-scale coverage and saturation failure rates."""
    fig, (pixel_ax, sat_ax) = plt.subplots(
        2, 1, figsize=(7.7, 6.45), gridspec_kw={"height_ratios": [1, 1.5]}
    )
    fig.subplots_adjust(left=.29, right=.97, top=.84, bottom=.125, hspace=.95)

    order = pixel_scales["proposal_id"].drop_duplicates().tolist()
    for row in pixel_scales.itertuples():
        position = order.index(row.proposal_id)
        color = COLORS[2] if row.proposal_id == case_id else COLORS[0]
        pixel_ax.scatter(row.PIXSCALE, position, color=color, s=48, zorder=3)
        pixel_ax.annotate(f"{row.PIXSCALE:.3f}", (row.PIXSCALE, position),
                          xytext=(9, 0), textcoords="offset points", va="center", color=color)
    pixel_ax.set_yticks(range(len(order)), order)
    pixel_ax.set(xlabel="Recorded pixel scale (arcseconds / pixel)", xlim=(0, 1),
                 ylim=(len(order) - .55, -.55))
    pixel_ax.xaxis.set_major_locator(MultipleLocator(.2))
    pixel_ax.spines[["top", "right", "left"]].set_visible(False)
    pixel_ax.spines["bottom"].set_color("#aab4be")
    pixel_ax.tick_params(length=0, pad=6)
    pixel_ax.grid(axis="x", color="#dce2e7", linewidth=.8)
    pixel_ax.set_axisbelow(True)
    fig.text(.035, .945, "A   Pixel scale within the three highest-rate proposals", weight="bold", fontsize=13)
    fig.text(.035, .902, "Each point marks a distinct recorded scale for that proposal.", color=GRAY, fontsize=10)

    # Broaden the bottom panel once the long proposal IDs no longer need the left margin.
    bbox = sat_ax.get_position()
    sat_ax.set_position([.12, bbox.y0, .85, bbox.height])
    periods = ["All observed months", "Excluding June"]
    x = np.arange(len(periods))
    for label, color, offset in [("Zero", COLORS[0], -.18), ("Positive", COLORS[2], .18)]:
        values = saturation_rates.loc[saturation_rates["sat_group"].eq(label)].set_index("window").reindex(periods)
        bars = sat_ax.bar(x + offset, values["failure_rate"], width=.30, label=label, color=color)
        labels = [f"{row.failure_rate:.1%}\n{row.failed_frames}/{row.known_frames}" for row in values.itertuples()]
        sat_ax.bar_label(bars, labels=labels, padding=5, fontsize=10, color=color)
    sat_ax.set(ylim=(0, 1.08), xlim=(-.50, 1.50), ylabel="Observed failure rate")
    sat_ax.set_xticks(x, periods)
    sat_ax.yaxis.set_major_locator(MultipleLocator(.25))
    sat_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    sat_ax.legend(loc="upper right", frameon=False, ncols=2, title="Recorded SATFRAC")
    rate_style(sat_ax)
    fig.text(.035, bbox.y1 + .091, "B   Failure rates by recorded saturated-pixel fraction", weight="bold", fontsize=13)
    fig.text(.035, bbox.y1 + .052, f"{case_id} on sq43 at lsc, 2026", color=GRAY, fontsize=10)
    fig.text(.12, .027, "Labels show failed / assessed frames. All 140 June frames recorded zero SATFRAC.", color=GRAY, fontsize=9)
    return fig
