"""Plot failure rates by observing condition within the selected proposals."""

from itertools import cycle

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .plots import draw_rate_intervals
from .ranking_plots import PROPOSAL_COLORS, empty_ranking


def plot_proposal_groups(summary, top, group_label, *, shared_scale=True):
    """Use aligned panels for shared comparisons or stack proposal-specific views."""
    if summary.empty:
        return empty_ranking(f"No {group_label.lower()} groups to plot.")

    groups = [summary.loc[summary["proposal_id"].eq(pid)] for pid in top["proposal_id"]]
    if shared_scale:
        labels = condition_order(summary)
        limits = rate_axis_limits(summary, top["failure_rate"])
        fig, panels = plt.subplots(
            1, len(top), sharex=True, sharey=True, squeeze=False, layout="constrained",
            figsize=(max(7, 4.3 * len(top)), max(3.3, 2 + .43 * len(labels))),
        )
        axes = panels[0]
        for ax, rows, proposal, color in zip(axes, groups, top.itertuples(), cycle(PROPOSAL_COLORS)):
            draw_group_panel(ax, rows, proposal, color, labels, limits)
        axes[0].set_ylabel(group_label, fontsize=11)
        fig.supxlabel("Failure rate (shared scale)", fontsize=11)
    else:
        heights = [1.4 + .34 * len(rows) for rows in groups]
        fig, panels = plt.subplots(
            len(top), 1, height_ratios=heights, squeeze=False, layout="constrained",
            figsize=(9, sum(heights) + .7),
        )
        axes = panels[:, 0]
        for ax, rows, proposal, color in zip(axes, groups, top.itertuples(), cycle(PROPOSAL_COLORS)):
            limits = rate_axis_limits(rows, [proposal.failure_rate])
            draw_group_panel(ax, rows, proposal, color, condition_order(rows), limits)
            ax.set_ylabel(group_label, fontsize=11)
            ax.set_xlabel("Failure rate", fontsize=11)

    scale_note = "" if shared_scale else "\nEach panel uses its own failure-rate scale."
    fig.suptitle(
        f"Failure rates by proposal and {group_label.lower()}\n"
        "Counts show failed/known frames. Dashed lines mark each proposal’s overall rate."
        f"{scale_note}",
        fontsize=12,
    )
    return fig


def condition_order(rows):
    """List observed conditions with the unknown group last."""
    return sorted(rows["condition"].unique(), key=lambda label: (label == "Unknown", label))


def rate_axis_limits(rows, overall_rates):
    """Fit complete intervals and overall rates, with padding for the markers."""
    low = min([*rows["lower_limit"], *overall_rates])
    high = max([*rows["upper_limit"], *overall_rates])
    padding = max(.01, .06 * (high - low))
    return max(-.02, low - padding), min(1.02, high + padding)


def draw_group_panel(ax, rows, proposal, color, labels, limits):
    """Draw the observed rates and put counts in a margin outside the rate axis."""
    positions = {label: index for index, label in enumerate(labels)}
    if not rows.empty:
        draw_rate_intervals(ax, rows, rows["condition"].map(positions), color)
    ax.axvline(proposal.failure_rate, color="#636c75", ls="--", lw=1, zorder=1)
    for row in rows.itertuples():
        ax.annotate(
            f"{row.failed_frames:,}/{row.known_frames:,}",
            xy=(1, positions[row.condition]), xycoords=("axes fraction", "data"),
            xytext=(6, 0), textcoords="offset points", annotation_clip=False,
            va="center", fontsize=10, color="#38444c",
        )

    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
    ticks = [tick for tick in ticks if limits[0] <= tick <= limits[1] and 0 <= tick <= 1]
    ax.set_xticks(ticks)
    ax.set_xlim(limits)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(max(len(labels), 1) - .5, -.5)
    ax.set_title(proposal.proposal_id, fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=.25)
