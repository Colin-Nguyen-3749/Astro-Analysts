"""Load the frame export and prepare the analysis rows."""

from pathlib import Path

import pandas as pd


def _data_path(filename):
    """Find a bundled filename from this module, regardless of the kernel directory."""
    path = Path(filename).expanduser()
    if path.is_absolute() or path.parent != Path("."):
        return path
    bundled = Path(__file__).resolve().parents[1] / path
    if bundled.is_file() or not path.is_file():
        return bundled
    return path


def read_frames(csv_path):
    """Read an LCO frame export."""
    return pd.read_csv(_data_path(csv_path), dtype={"proposal_id": "string"})


def with_proposal_lookup(raw, lookup_path):
    """Join an optional frame-to-proposal lookup using the archive frame ID."""
    path = _data_path(lookup_path)
    if not path.is_file():
        return raw

    lookup = pd.read_csv(path, dtype={"proposal_id": "string"})
    if "frame_id" not in lookup and "id" in lookup:
        lookup = lookup.rename(columns={"id": "frame_id"})
    lookup = lookup[["frame_id", "proposal_id"]].dropna()
    lookup = lookup.drop_duplicates().rename(columns={"proposal_id": "lookup_proposal"})
    joined = raw.merge(lookup, how="left", on="frame_id", validate="one_to_one")
    joined["proposal_id"] = joined["proposal_id"].combine_first(joined.pop("lookup_proposal"))
    return joined


def telescope_class(telescope_ids):
    """Translate LCO telescope prefixes into readable classes."""
    prefix = telescope_ids.astype("string").str.strip().str.lower().str[:3]
    return prefix.map({"0m4": "0.4 m", "1m0": "1 m", "2m0": "2 m"})


def assessed_frames(raw, require_proposal=True):
    """Keep frames with a month and WCSERR of 0 or 4."""
    required = {"day", "WCSERR"}
    if require_proposal:
        required.add("proposal_id")
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    status = pd.to_numeric(raw["WCSERR"], errors="coerce")
    proposal = raw.get("proposal_id", pd.Series(pd.NA, index=raw.index, dtype="string"))
    proposal = proposal.astype("string").str.strip().replace("", pd.NA)
    month = pd.to_datetime(raw["day"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    keep = status.isin([0, 4]) & month.notna()
    if require_proposal:
        keep &= proposal.notna()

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


def load_linked_frames(csv_path, lookup_path=None):
    """Load assessed proposal-linked frames and report linkage coverage."""
    raw = read_frames(csv_path)
    if lookup_path is not None:
        raw = with_proposal_lookup(raw, lookup_path)
    assessed = assessed_frames(raw, require_proposal=False)
    linked = assessed.loc[assessed["proposal_id"].notna()].copy()
    if linked.empty:
        message = "No assessed frame has a proposal ID."
        if lookup_path is not None:
            message += f" Put {lookup_path} beside the notebook."
        raise ValueError(message)
    print(f"Proposal IDs linked: {len(linked):,}/{len(assessed):,} assessed frames")
    return linked
