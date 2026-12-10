"""Load the frame export and prepare the analysis rows."""

import pandas as pd


def read_frames(csv_path):
    """Read an LCO export that already has proposal IDs."""
    return pd.read_csv(csv_path, dtype={"proposal_id": "string"})


def telescope_class(telescope_ids):
    """Translate LCO telescope prefixes into readable classes."""
    prefix = telescope_ids.astype("string").str.strip().str.lower().str[:3]
    return prefix.map({"0m4": "0.4 m", "1m0": "1 m", "2m0": "2 m"})


def assessed_frames(raw):
    """Keep frames with a month, proposal ID, and WCSERR of 0 or 4."""
    required = {"day", "WCSERR", "proposal_id"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    status = pd.to_numeric(raw["WCSERR"], errors="coerce")
    proposal = raw["proposal_id"].astype("string").str.strip().replace("", pd.NA)
    month = pd.to_datetime(raw["day"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    keep = status.isin([0, 4]) & proposal.notna() & month.notna()

    data = raw.loc[keep].copy()
    if "frame_id" in data and (data["frame_id"].isna().any() or not data["frame_id"].is_unique):
        raise ValueError("Expected one row per frame ID among the assessed frames.")

    data["proposal_id"] = proposal.loc[keep]
    data["month"] = month.loc[keep]
    data["failed"] = status.loc[keep].eq(4)
    if "telescope_id" in data and "telescope_class" not in data:
        data["telescope_class"] = telescope_class(data["telescope_id"])
    return data


def for_proposal(data, proposal_id):
    """Keep all rows for one proposal."""
    return data.loc[data["proposal_id"].eq(proposal_id)].copy()
