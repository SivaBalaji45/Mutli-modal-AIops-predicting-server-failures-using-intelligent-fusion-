"""
step1_parse_hdfs.py
===================
Multi-Modal AIOps — HDFS Real Dataset Parser

PURPOSE:
  Parses the raw HDFS log file into a per-block event occurrence matrix.
  This is the REAL feature matrix used by DeepLog and LogAnomaly papers.

RUN THIS FIRST:
  C:\\Users\\SivaB\\anaconda3\\python.exe step1_parse_hdfs.py

INPUT  (edit HDFS_LOG_PATH below to match your folder):
  HDFS_v1/HDFS  (raw log file, ~1.5GB)

OUTPUT (saved in same folder as this script):
  event_matrix.csv   — rows=blocks, cols=E1..E29 event counts
  block_ids.csv      — ordered list of block IDs (matches event_matrix rows)

TIME: ~3-5 minutes for the full 1.5GB log file.
"""

import re
import os
import sys
import pandas as pd
import numpy as np
from collections import defaultdict

# ── CONFIG — edit this path if needed ────────────────────────────────────────
HDFS_LOG_PATH = r"C:\Users\SivaB\OneDrive\Documents\hdfs_work\HDFS.log"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Event templates (from HDFS.log_templates.csv) ────────────────────────────
# Each pattern maps to an EventId
EVENT_PATTERNS = {
    "E1":  re.compile(r"Adding an already existing block"),
    "E2":  re.compile(r"Verification succeeded for"),
    "E3":  re.compile(r"Served block"),
    "E4":  re.compile(r"Got exception while serving"),
    "E5":  re.compile(r"Receiving block"),
    "E6":  re.compile(r"Received block.*of size.*from"),
    "E7":  re.compile(r"writeBlock.*received exception"),
    "E8":  re.compile(r"PacketResponder.*Interrupted"),
    "E9":  re.compile(r"Received block.*of size.*from(?!.*dest)"),
    "E10": re.compile(r"PacketResponder.*Exception"),
    "E11": re.compile(r"PacketResponder.*terminating"),
    "E12": re.compile(r"Exception writing block.*to mirror"),
    "E13": re.compile(r"Receiving empty packet for block"),
    "E14": re.compile(r"Exception in receiveBlock for block"),
    "E15": re.compile(r"Changing block file offset"),
    "E16": re.compile(r"Transmitted block"),
    "E17": re.compile(r"Failed to transfer"),
    "E18": re.compile(r"Starting thread to transfer block"),
    "E19": re.compile(r"Reopen Block"),
    "E20": re.compile(r"Unexpected error trying to delete block"),
    "E21": re.compile(r"Deleting block"),
    "E22": re.compile(r"allocateBlock"),
    "E23": re.compile(r"addStoredBlock.*invalidSet"),
    "E24": re.compile(r"Removing block.*neededReplications"),
    "E25": re.compile(r"ask.*to replicate"),
    "E26": re.compile(r"addStoredBlock.*blockMap updated.*is added to"),
    "E27": re.compile(r"Redundant addStoredBlock"),
    "E28": re.compile(r"addStoredBlock.*does not belong to any file"),
    "E29": re.compile(r"PendingReplicationMonitor timed out"),
}

EVENT_IDS = [f"E{i}" for i in range(1, 30)]
BLK_RE    = re.compile(r"(blk_[-\d]+)")


def match_event(line: str) -> str:
    """Return the EventId that matches this log line, or 'E_unknown'."""
    for eid, pattern in EVENT_PATTERNS.items():
        if pattern.search(line):
            return eid
    return "E_unknown"


def parse_hdfs_log(log_path: str) -> pd.DataFrame:
    """
    Parse raw HDFS log → per-block event occurrence matrix.

    Returns DataFrame: index=BlockId, columns=E1..E29
    """
    if not os.path.exists(log_path):
        print(f"\nERROR: Log file not found at:\n  {log_path}")
        print("\nEdit HDFS_LOG_PATH in this script to point to your HDFS file.")
        sys.exit(1)

    print(f"Parsing: {log_path}")
    file_size = os.path.getsize(log_path) / (1024**3)
    print(f"File size: {file_size:.2f} GB — this will take ~3-5 minutes...")

    # block_id -> {E1: count, E2: count, ...}
    block_events: dict = defaultdict(lambda: defaultdict(int))

    with open(log_path, "r", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i % 1_000_000 == 0 and i > 0:
                print(f"  Processed {i:,} lines, {len(block_events):,} unique blocks...")

            blk_matches = BLK_RE.findall(line)
            if not blk_matches:
                continue

            event_id = match_event(line)
            if event_id == "E_unknown":
                continue

            for blk in blk_matches:
                block_events[blk][event_id] += 1

    print(f"\nTotal unique blocks: {len(block_events):,}")

    # Build DataFrame
    rows = []
    for blk_id, counts in block_events.items():
        row = {"BlockId": blk_id}
        for eid in EVENT_IDS:
            row[eid] = counts.get(eid, 0)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("BlockId")
    df = df[EVENT_IDS]  # enforce column order
    return df


if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 1 — Building HDFS Event Occurrence Matrix")
    print("=" * 55)

    # Parse the log
    event_matrix = parse_hdfs_log(HDFS_LOG_PATH)

    # Save outputs
    out_matrix = os.path.join(OUTPUT_DIR, "event_matrix.csv")
    out_blocks  = os.path.join(OUTPUT_DIR, "block_ids.csv")

    event_matrix.to_csv(out_matrix)
    pd.Series(event_matrix.index, name="BlockId").to_csv(out_blocks, index=False)

    print(f"\nEvent matrix shape: {event_matrix.shape}")
    print(f"Saved → {out_matrix}")
    print(f"Saved → {out_blocks}")
    print("\nEvent counts sample:")
    print(event_matrix.head(5).to_string())

    print("\n" + "=" * 55)
    print("  STEP 1 COMPLETE")
    print("  Now run: python step2_hdfs_evaluate.py")
    print("=" * 55)
