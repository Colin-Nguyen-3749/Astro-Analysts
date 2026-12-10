"""Resume an authenticated, read-only join from archive frame IDs to proposal IDs."""

import csv
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from threading import Event
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ARCHIVE = "https://archive-api.lco.global"


def target_frames(csv_path):
    """Use the same success and failure codes as the plotting notebook."""
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        return sorted({
            int(row["frame_id"])
            for row in csv.DictReader(source)
            if row["WCSERR"] in {"0", "4", "0.0", "4.0"}
        })


def archive_json(path, token):
    """Send the token to the archive endpoint, with no credential forwarding."""
    request = Request(ARCHIVE + path, headers={"Accept": "application/json"})
    request.add_unredirected_header("Authorization", f"Token {token}")
    with urlopen(request, timeout=25) as response:
        return json.load(response)


def fetch_one(frame_id, token, stop):
    """Return a proposal ID only when the archive echoes the same frame ID."""
    if stop.is_set():
        return frame_id, "", "stopped"
    try:
        record = archive_json(f"/frames/{frame_id}/", token)
    except HTTPError as error:
        if error.code in {401, 429}:
            stop.set()
        return frame_id, "", str(error.code)
    except (URLError, TimeoutError, ValueError):
        return frame_id, "", "temporary"
    if record.get("id") != frame_id:
        return frame_id, "", "mismatch"
    proposal = str(record.get("proposal_id") or record.get("PROPID") or "").strip()
    return frame_id, proposal, "matched" if proposal else "blank"


def saved_proposals(cache):
    return dict(cache.execute("SELECT frame_id, proposal_id FROM proposals"))


def write_lookup(csv_path, targets, known):
    """Write the notebook's two-column lookup atomically."""
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=csv_path.parent,
                            delete=False) as output:
        temp = Path(output.name)
        writer = csv.writer(output)
        writer.writerow(["frame_id", "proposal_id"])
        writer.writerows((frame_id, known[frame_id]) for frame_id in targets if frame_id in known)
    temp.replace(csv_path)


def restore_lookup(cache, path):
    """Keep any frame links already saved as CSV."""
    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as source:
            rows = csv.DictReader(source)
            known = [(int(row["frame_id"]), row["proposal_id"].strip())
                     for row in rows if row["proposal_id"].strip()]
        with cache:
            cache.executemany("INSERT OR IGNORE INTO proposals VALUES (?, ?)", known)


def fetch_pending(cache, pending, token):
    """Checkpoint after each small batch so a rerun skips completed IDs."""
    stop = Event()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index in range(0, len(pending), 128):
            batch = pending[index:index + 128]
            try:
                results = list(pool.map(lambda frame_id: fetch_one(frame_id, token, stop), batch))
            except KeyboardInterrupt:
                stop.set()
                raise
            matches = [(frame_id, proposal) for frame_id, proposal, _ in results if proposal]
            with cache:
                cache.executemany("INSERT OR IGNORE INTO proposals VALUES (?, ?)", matches)
            statuses = {status for _, _, status in results}
            if (index // 128) % 5 == 0 or index + len(batch) == len(pending):
                print(f"Checked {index + len(batch):,}/{len(pending):,} pending frames.", flush=True)
            if stop.is_set():
                reason = "archive quota reached" if "429" in statuses else "authentication ended"
                print(f"Stopped. {reason.capitalize()}.")
                break
            if statuses == {"temporary"}:
                print("Stopped after a batch of network errors.")
                break


def main():
    folder = Path(__file__).resolve().parents[1]
    targets = target_frames(folder / "lco_frames_2025.csv")
    output = folder / "proposal_lookup_2025.csv"
    with sqlite3.connect(folder / "proposal_lookup_2025_checkpoint.sqlite") as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS proposals (frame_id INTEGER PRIMARY KEY, proposal_id TEXT NOT NULL)")
        restore_lookup(cache, output)
        known = saved_proposals(cache)
        pending = [frame_id for frame_id in targets if frame_id not in known]
        try:
            if pending:
                token = (os.environ.get("LCO_API_TOKEN") or getpass("LCO API token (hidden): ")).strip()
                if not token:
                    raise ValueError("An LCO Observation Portal API token is required.")
                archive_json("/profile/", token)
                fetch_pending(cache, pending, token)
        except (KeyboardInterrupt, URLError, TimeoutError, ValueError) as error:
            detail = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
            print(f"Lookup stopped ({detail}).")
        finally:
            known = saved_proposals(cache)
            write_lookup(output, targets, known)
    matched = sum(frame_id in known for frame_id in targets)
    print(f"Wrote {output.name} with {matched:,}/{len(targets):,} matched frames.")
    return 0 if matched == len(targets) else 1
