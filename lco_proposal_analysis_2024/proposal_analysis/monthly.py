"""Monthly counts, rankings, and intervals."""

import numpy as np


def summarize_failures(data, groups):
    """Count failures and assessed frames within each group."""
    summary = data.groupby(groups, as_index=False, dropna=False).agg(
        failed_frames=("failed", "sum"),
        known_frames=("failed", "size"),
    )
    summary["failure_rate"] = summary["failed_frames"] / summary["known_frames"]
    return summary


def proposal_by_month(data):
    """Build the same summary as the Proposal by Month tab."""
    return summarize_failures(data, ["month", "proposal_id"])


def top_proposals(data, top_n=3, min_frames=20):
    """Rank proposals by their failure rate pooled across the export."""
    summary = summarize_failures(data, ["proposal_id"])
    eligible = summary.loc[summary["known_frames"].ge(min_frames)]
    ranked = eligible.sort_values(
        ["failure_rate", "failed_frames", "known_frames", "proposal_id"],
        ascending=[False, False, False, True],
    ).head(top_n)
    return with_wilson_intervals(ranked.reset_index(drop=True))


def with_wilson_intervals(summary):
    """Add 95% Wilson intervals using 1.96, as in the spreadsheet."""
    total = summary["known_frames"]
    rate = summary["failure_rate"]
    critical = 1.96
    scale = 1 + critical**2 / total
    center = (rate + critical**2 / (2 * total)) / scale
    margin = critical * np.sqrt(rate * (1 - rate) / total + critical**2 / (4 * total**2))
    margin = margin / scale
    return summary.assign(
        lower_limit=(center - margin).clip(lower=0, upper=rate),
        upper_limit=(center + margin).clip(lower=rate, upper=1),
    )


def rank_months(summary, top_n=5, min_frames=20, rank_by="failure_rate"):
    """Rank positive-failure groups within each month, as in Sheets."""
    if rank_by not in {"failure_rate", "failed_frames"}:
        raise ValueError("Rank by 'failure_rate' or 'failed_frames'.")
    eligible = summary.loc[summary["failed_frames"].gt(0)]
    if rank_by == "failure_rate":
        eligible = eligible.loc[eligible["known_frames"].ge(min_frames)]

    secondary = "failed_frames" if rank_by == "failure_rate" else "failure_rate"
    ordered = eligible.sort_values(
        ["month", rank_by, secondary, "known_frames", "proposal_id"],
        ascending=[True, False, False, False, True],
    ).copy()
    ordered["rank"] = ordered.groupby("month").cumcount() + 1
    return ordered.loc[
        ordered["rank"].le(top_n),
        ["month", "rank", "proposal_id", "failed_frames", "known_frames", "failure_rate"],
    ].reset_index(drop=True)


def proposal_trends(rankings):
    """Put proposals in rows and monthly ranks in columns."""
    table = rankings.pivot(index="proposal_id", columns="month", values="rank")
    table = table.astype("Int64").rename_axis(columns=None)
    appearances = table.count(axis=1).to_numpy()
    table = table.reset_index()
    table.insert(0, "months_ranked", appearances)
    return table.sort_values(
        ["months_ranked", "proposal_id"], ascending=[False, True]
    ).reset_index(drop=True)


def choose_proposal_id(assessed, proposal_id, min_frames):
    """Use the requested proposal or default to the highest eligible rate."""
    if proposal_id is not None:
        if not assessed["proposal_id"].eq(proposal_id).any():
            raise ValueError(f"No assessed frames for {proposal_id}.")
        return proposal_id
    top = top_proposals(assessed, top_n=1, min_frames=min_frames)
    if top.empty:
        raise ValueError("No proposal meets min_frames. Lower it to plot this sample.")
    return top.iloc[0]["proposal_id"]
