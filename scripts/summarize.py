#!/usr/bin/env python3
"""Summarise a run directory produced by run_sim.py.

Writes summary.md and paired.csv into the run directory.

Means are over sessions with a valid selection. Paired differences compare two
policies on the same sessions; the 95% interval resamples networks, not
sessions, because sessions of one network are not independent.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

TABLE = [
    ("any_fail1", "lost, 1 dom", "pct"),
    ("loss1", "max loss, 1 dom", "mean"),
    ("loss1", "worst, 1 dom", "max"),
    ("any_fail2", "lost, 2 dom", "pct"),
    ("loss2", "max loss, 2 dom", "mean"),
    ("cert1", "cert 1 dom", "pct"),
    ("cert2", "cert 2 dom", "pct"),
    ("viol1", "cert viol 1", "pct"),
    ("viol2", "cert viol 2", "pct"),
    ("cost", "cost", "mean"),
]
PAIRS = [("B3", "B2"), ("B3", "B1"), ("B3t2", "B2t2"), ("B3t2", "B3")]
PAIR_METRICS = ["any_fail1", "loss1", "any_fail2", "loss2", "cert2", "cost"]
N_BOOT = 2000


def load(run_dir: str) -> list:
    recs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl"))):
        with open(path) as fh:
            recs.extend(json.loads(line) for line in fh if line.strip())
    return recs


def usable(rec: dict) -> bool:
    return rec.get("selected", False) and rec.get("valid", False) and "error" not in rec


def boot_ci(per_net: np.ndarray, seed: int = 12345):
    rng = np.random.default_rng(seed)
    if len(per_net) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(per_net), size=(N_BOOT, len(per_net)))
    means = per_net[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(value: float, kind: str) -> str:
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "max":
        return f"{value:.0f}"
    return f"{value:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    recs = load(args.run_dir)
    if not recs:
        raise SystemExit("no records found")

    conds = list(dict.fromkeys(r["cond"] for r in recs))
    policies = list(dict.fromkeys(r["policy"] for r in recs))
    by = defaultdict(list)
    for r in recs:
        by[(r["cond"], r["policy"])].append(r)

    lines = ["# Summary", "", f"Run: `{os.path.abspath(args.run_dir)}`", ""]
    for cond in conds:
        sample = next(r for r in recs if r["cond"] == cond)
        lines += [f"## {cond}", "",
                  f"m={sample['m']}, G={sample['G']}, RS({sample['n']},{sample['k']}), "
                  f"budget={sample['budget']:.0f} (network 0)", ""]
        header = ["policy", "objects"] + [label for _, label, _ in TABLE] + ["solve ms", "not optimal"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for policy in policies:
            rows = by.get((cond, policy), [])
            good = [r for r in rows if usable(r)]
            if not rows:
                continue
            cells = [policy, f"{len(good)}/{len(rows)}"]
            for key, _, kind in TABLE:
                vals = np.array([float(r[key]) for r in good]) if good else np.array([np.nan])
                cells.append(fmt(vals.max() if kind == "max" else vals.mean(), kind))
            times = [1000 * (r.get("time1", 0) + r.get("time2", 0)) for r in good if r["kind"] != "random"]
            cells.append(f"{np.mean(times):.0f}" if times else "-")
            not_opt = sum(1 for r in rows if r["kind"] != "random"
                          and (r.get("status1") not in (0, None) or r.get("status2") not in (0, None)))
            cells.append(str(not_opt) if rows[0]["kind"] != "random" else "-")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    paired_rows = []
    lines += ["## Paired differences (A minus B, mean over sessions, 95% CI over networks)", ""]
    lines.append("| condition | A | B | " + " | ".join(PAIR_METRICS) + " |")
    lines.append("|" + "---|" * (3 + len(PAIR_METRICS)))
    for cond in conds:
        for a, b in PAIRS:
            ra = {(r["net"], r["session"]): r for r in by.get((cond, a), []) if usable(r)}
            rb = {(r["net"], r["session"]): r for r in by.get((cond, b), []) if usable(r)}
            keys = sorted(set(ra) & set(rb))
            if not keys:
                continue
            cells = [cond, a, b]
            for metric in PAIR_METRICS:
                per_net = defaultdict(list)
                for key in keys:
                    per_net[key[0]].append(float(ra[key][metric]) - float(rb[key][metric]))
                net_means = np.array([np.mean(v) for _, v in sorted(per_net.items())])
                mean = float(np.mean([float(ra[key][metric]) - float(rb[key][metric]) for key in keys]))
                lo, hi = boot_ci(net_means)
                scale = 100.0 if metric in ("any_fail1", "any_fail2", "cert2") else 1.0
                cells.append(f"{scale * mean:+.2f} [{scale * lo:+.2f}, {scale * hi:+.2f}]")
                paired_rows.append({"cond": cond, "A": a, "B": b, "metric": metric,
                                    "mean": mean, "ci_lo": lo, "ci_hi": hi,
                                    "sessions": len(keys), "networks": len(net_means)})
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Rates (lost, cert) are in percentage points; loss and cost in fragments and cost units.", ""]

    with open(os.path.join(args.run_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(args.run_dir, "paired.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(paired_rows[0]) if paired_rows else ["cond"])
        writer.writeheader()
        writer.writerows(paired_rows)
    print(f"wrote {os.path.join(args.run_dir, 'summary.md')} and paired.csv")


if __name__ == "__main__":
    main()
