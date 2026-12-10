"""Optional site, telescope, and numeric breakdowns from the prior analysis."""

import pandas as pd

from .monthly import summarize_failures, with_wilson_intervals


NUMERIC_FIELDS = ("SATFRAC", "MOONDIST", "MOONFRAC", "AIRMASS", "EXPTIME", "PIXSCALE")


def grouped_proposal_rates(data, top, column, bins=None):
    """Calculate rates grouped by proposal ID and one observed condition."""
    selected = data.loc[data["proposal_id"].isin(top["proposal_id"])]
    values = condition_labels(selected[column], bins)
    groups = selected.assign(condition=values)
    summary = summarize_failures(groups, ["proposal_id", "condition"])
    return with_wilson_intervals(summary)


def condition_labels(values, bins):
    """Keep discrete values or place numeric values in shared, ordered bins."""
    if bins is None:
        clean = values.astype("string").str.strip().replace("", pd.NA)
        return clean.fillna("Unknown")

    numeric = pd.to_numeric(values, errors="coerce")
    labels = [f"{left:g} to <{right:g}" for left, right in zip(bins, bins[1:])]
    labels[-1] = f"≥{bins[-2]:g}" if bins[-1] == float("inf") else labels[-1]
    grouped = pd.cut(numeric, bins, labels=labels, right=False)
    return grouped.astype("string").fillna("Unknown")


def describe_proposal_equipment(data, top):
    """List recorded telescope classes and pixel scales for each selected proposal."""
    descriptions = []
    for proposal_id in top["proposal_id"]:
        rows = data.loc[data["proposal_id"].eq(proposal_id)]
        telescopes = describe_condition_values(rows["telescope_class"], "telescope class", "telescope classes")
        scales = describe_condition_values(rows["PIXSCALE"], "pixel scale", "pixel scales")
        descriptions.append(f"{proposal_id} recorded {telescopes} and {scales}.")
    return "\n".join(descriptions) or "No eligible proposals."


def describe_condition_values(values, singular, plural):
    """Report distinct observed values and note missing metadata."""
    labels = condition_labels(values, bins=None)
    known = sorted(labels[labels.ne("Unknown")].unique())
    missing = int(labels.eq("Unknown").sum())
    if not known:
        return f"no recorded {plural}"

    noun = singular if len(known) == 1 else plural
    description = f"{len(known)} {noun} ({', '.join(known)})"
    if missing:
        description += f" with {missing:,} missing frame values"
    return description


def compare_groups(data, group):
    """Show frame counts and failure rates for each category of one proposal."""
    clean = data[group].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
    summary = summarize_failures(data.assign(**{group: clean}), [group])
    return summary.sort_values("known_frames", ascending=False).reset_index(drop=True)


def compare_months_by_site(data, months):
    """Show the failure rate and share of frames from each site in chosen months."""
    selected = data.loc[data["month"].isin(months)].copy()
    selected["site_id"] = selected["site_id"].astype("string").fillna("Unknown")
    summary = summarize_failures(selected, ["month", "site_id"])
    totals = summary.groupby("month")["known_frames"].transform("sum")
    summary["share_of_month"] = summary["known_frames"] / totals
    return summary.sort_values(["month", "known_frames"], ascending=[True, False])


def compare_numeric_outcomes(data, columns=NUMERIC_FIELDS):
    """Compare medians and measured-frame counts for successes and failures."""
    columns = [column for column in columns if column in data]
    numeric = data[columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([float("inf"), float("-inf")], float("nan"))
    outcome = data["failed"].map({False: "Success", True: "Failure"})
    long = numeric.assign(outcome=outcome).melt(id_vars="outcome", var_name="variable")
    return long.groupby(["variable", "outcome"], as_index=False).agg(
        measured_frames=("value", "count"),
        median=("value", "median"),
    )
