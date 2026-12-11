"""Reproduce the two exploratory paired sign tests in Findings Table 1.

Run: python lco_paired_sign_tests.py lco_frames_2026_with_proposals.csv
Requires pandas and scipy. The input should be the proposal-linked 2026 CSV.
"""

import argparse

import pandas as pd
from scipy.stats import binomtest


def read_assessed_frames(csv_path):
    """Keep assessed, proposal-linked frames and recover the archive night."""
    frames = pd.read_csv(
        csv_path,
        usecols=["basename", "site_id", "WCSERR", "EXPTIME", "SATFRAC", "proposal_id"],
    )
    assessed = frames.loc[
        frames["WCSERR"].isin([0, 4]) & frames["proposal_id"].notna()
    ].copy()
    assessed["failed"] = assessed["WCSERR"].eq(4)
    assessed["night"] = assessed["basename"].str.extract(r"-(\d{8})-", expand=False)
    return assessed


def compare_site_nights(frames, higher_group, label):
    """Compare the groups within each site-night and omit ties from the test."""
    counts = (
        frames.assign(higher_group=higher_group)
        .groupby(["site_id", "night", "higher_group"])["failed"]
        .agg(failures="sum", total="size")
        .unstack("higher_group")
    )
    if not {False, True}.issubset(counts.columns.get_level_values("higher_group")):
        raise ValueError(f"{label}: both groups are required")
    pairs = counts.dropna(subset=[("total", False), ("total", True)])

    # Compare fractions by cross-multiplying so equal rates count as exact ties.
    difference = (
        pairs["failures", True] * pairs["total", False]
        - pairs["failures", False] * pairs["total", True]
    )
    higher = int(difference.gt(0).sum())
    lower = int(difference.lt(0).sum())
    if higher + lower == 0:
        raise ValueError(f"{label}: no site-nights with differing failure rates")

    test = binomtest(higher, higher + lower, p=0.5, alternative="two-sided")
    ci = test.proportion_ci(confidence_level=0.95, method="exact")
    return {
        "comparison": label,
        "paired_site_nights": len(pairs),
        "higher": higher,
        "lower": lower,
        "tied": int(difference.eq(0).sum()),
        "share_higher_among_non_ties": test.statistic,
        "ci_low": ci.low,
        "ci_high": ci.high,
        "p_value": test.pvalue,
    }


def run_paired_sign_tests(csv_path):
    """Return the positive SATFRAC cutoff and both Table 1 comparisons."""
    frames = read_assessed_frames(csv_path)
    exposure = frames.loc[frames["EXPTIME"].le(30) | frames["EXPTIME"].gt(120)]
    saturation = frames.loc[frames["SATFRAC"].gt(0) & frames["SATFRAC"].le(1)]
    cutoff = saturation["SATFRAC"].median()

    results = pd.DataFrame([
        compare_site_nights(exposure, exposure["EXPTIME"].gt(120), ">120 s vs. <=30 s"),
        compare_site_nights(
            saturation,
            saturation["SATFRAC"].gt(cutoff),
            "Higher vs. lower positive SATFRAC",
        ),
    ])
    results["adjusted_p"] = (len(results) * results["p_value"]).clip(upper=1)
    return cutoff, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to the proposal-linked 2026 LCO CSV")
    args = parser.parse_args()

    cutoff, results = run_paired_sign_tests(args.csv_path)
    print(f"Positive SATFRAC cutoff: {cutoff:.3g}")
    print(results.to_string(index=False, formatters={
        "share_higher_among_non_ties": "{:.1%}".format,
        "ci_low": "{:.1%}".format,
        "ci_high": "{:.1%}".format,
        "p_value": "{:.2e}".format,
        "adjusted_p": "{:.2e}".format,
    }))


if __name__ == "__main__":
    main()
