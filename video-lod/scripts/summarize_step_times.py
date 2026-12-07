#!/usr/bin/env python3
"""Aggregate callback step intervals from an archived generation report."""

import argparse
import json
from pathlib import Path
import statistics


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument(
    "--exclude-step", type=int, action="append", default=[],
    help="One-based callback interval to exclude; repeat as needed",
)
args = parser.parse_args()

report = json.loads(args.report.read_text())
excluded = set(args.exclude_step)
rows = [row for row in report.get("events", [])
        if row.get("event") == "step" and row.get("step") not in excluded]
if not rows:
    raise SystemExit("No included step events")
seconds = [float(row["seconds"]) for row in rows]
print(json.dumps({
    "report": str(args.report),
    "included_steps": [int(row["step"]) for row in rows],
    "excluded_steps": sorted(excluded),
    "count": len(seconds),
    "mean_seconds_per_step": statistics.fmean(seconds),
    "median_seconds_per_step": statistics.median(seconds),
    "minimum_seconds": min(seconds),
    "maximum_seconds": max(seconds),
}, indent=2))
