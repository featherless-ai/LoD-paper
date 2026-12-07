#!/usr/bin/env python3
"""Select the Sol tau whose profiled mean pair density matches a target."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument("--target-percent", type=float, required=True)
args = parser.parse_args()

report = json.loads(args.report.read_text())
event = next(
    (row for row in report.get("events", [])
     if row.get("event") in ("attention", "sol_statistics")),
    None,
)
if event is None:
    raise SystemExit("Report has no attention event")
trials = event.get("density_trials", [])
if event.get("density"):
    trials = [*trials, *(
        dict(row, tau=float(event["tau"])) for row in event["density"]
    )]
if not trials:
    raise SystemExit("Report has no Sol density or density_trials")

by_tau = defaultdict(list)
for row in trials:
    by_tau[float(row["tau"])].append(float(row["total_percent"]))
rows = [
    {
        "tau": tau,
        "layers": len(values),
        "mean_total_percent": sum(values) / len(values),
        "error_percentage_points": sum(values) / len(values) - args.target_percent,
    }
    for tau, values in sorted(by_tau.items())
]
best = min(rows, key=lambda row: abs(row["error_percentage_points"]))
print(json.dumps({
    "target_percent": args.target_percent,
    "recommended_tau": best["tau"],
    "recommended_mean_total_percent": best["mean_total_percent"],
    "trials": rows,
}, indent=2))
