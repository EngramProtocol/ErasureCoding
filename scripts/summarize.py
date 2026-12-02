#!/usr/bin/env python3
"""Summarise a run directory produced by run_sim.py.

Writes summary.md and paired.csv into the run directory.

Tables
  min-max and random policies: outcome per policy, as in round 1
  cap rules: for each (t, s) and information model, the share of objects for
             which the rule found a set within its cap (claimed), the share of
             claimed objects that still lose data in the scenario the rule
             planned for (broken: true loss over t failed domains > n - k), and
             the mean extra cost over the n cheapest providers
  B3 frontier: loss and extra cost over all objects, including the min-max
             fallback when the cap could not be met
  paired:    differences between policies on the same objects

Intervals are 95% percentile bootstrap over networks (2000 resamples), because
sessions of one network are not independent.
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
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
N_BOOT = 2000


def load(run_dir: str) -> list:
    recs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl")) + glob.glob(os.path.join(run_dir, "*.jsonl.gz"))):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            recs.extend(json.loads(line) for line in fh if line.strip())
    return recs


def usable(rec: dict) -> bool:
    return rec.get("selected", False) and rec.get("valid", False) and "error" not in rec


def lost(rec: dict, t: int) -> bool:
    return bool(rec["any_fail1"] if t == 1 else rec["any_fail2"])


def rel_cost(rec: dict) -> float:
    return rec["cost"] / rec["cheap_n"] - 1.0


def boot_ratio(num_by_net: dict, den_by_net: dict, seed: int = 12345):
    """Pooled ratio sum(num)/sum(den) with a bootstrap interval over networks."""
    nets = sorted(den_by_net)
    num = np.array([num_by_net.get(n, 0.0) for n in nets], dtype=float)
    den = np.array([den_by_net[n] for n in nets], dtype=float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    est = num.sum() / den.sum()
    if len(nets) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nets), size=(N_BOOT, len(nets)))
    d = den[idx].sum(axis=1)
    r = np.where(d > 0, num[idx].sum(axis=1) / np.where(d > 0, d, 1), np.nan)
    r = r[~np.isnan(r)]
    return est, float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def fmt(value: float, kind: str) -> str:
    if value != value:
        return "-"
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "max":
        return f"{value:.0f}"
    return f"{value:.2f}"


def minmax_table(rows_by_policy: dict, policies: list) -> list:
    lines = []
    header = ["policy", "objects"] + [label for _, label, _ in TABLE] + ["solve ms", "not optimal"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for policy in policies:
        rows = rows_by_policy.get(policy, [])
        if not rows:
            continue
        good = [r for r in rows if usable(r)]
        cells = [policy, f"{len(good)}/{len(rows)}"]
        for key, _, kind in TABLE:
            vals = np.array([float(r[key]) for r in good]) if good else np.array([np.nan])
            cells.append(fmt(vals.max() if kind == "max" else vals.mean(), kind))
        times = [1000 * (r.get("time1", 0) + r.get("time2", 0)) for r in good if r["mode"] != "random"]
        cells.append(f"{np.mean(times):.0f}" if times else "-")
        not_opt = sum(1 for r in rows if r["mode"] != "random"
                      and (r.get("status1") not in (0, None) or r.get("status2") not in (0, None)))
        cells.append(str(not_opt) if rows[0]["mode"] != "random" else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def rule_cell(rows: list, t: int) -> str:
    good = [r for r in rows if usable(r)]
    if not good:
        return "-"
    claimed = [r for r in good if r.get("claimed")]
    share = len(claimed) / len(good)
    broken = np.mean([lost(r, t) for r in claimed]) if claimed else float("nan")
    cost = np.mean([rel_cost(r) for r in claimed]) if claimed else float("nan")
    return f"{100 * share:.0f}% / {fmt(broken, 'pct')} / {'-' if cost != cost else f'{100 * cost:+.1f}%'}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    recs = load(args.run_dir)
    if not recs:
        raise SystemExit("no records found")
    for r in recs:  # round-1 records predate these fields
        r.setdefault("mode", "random" if r["policy"] == "B0" else "minmax")
        r.setdefault("s", 0)

    conds = list(dict.fromkeys(r["cond"] for r in recs))
    policies = list(dict.fromkeys(r["policy"] for r in recs))
    by = defaultdict(list)
    for r in recs:
        by[(r["cond"], r["policy"])].append(r)

    lines = ["# Summary", "", f"Run: `{os.path.abspath(args.run_dir)}`", "",
             "Cap-rule cells: claimed / broken among claimed / extra cost over the n cheapest providers (claimed objects).", ""]
    paired_rows = []
    for cond in conds:
        sample = next(r for r in recs if r["cond"] == cond)
        lines += [f"## {cond}", "",
                  f"m={sample['m']}, G={sample['G']}, RS({sample['n']},{sample['k']}), "
                  f"budget={sample['budget']:.0f}, n cheapest={sample.get('cheap_n', float('nan')):.0f} (network 0)", ""]
        mm = [p for p in policies if (cond, p) in by and by[(cond, p)][0]["mode"] in ("random", "minmax")]
        if mm:
            lines += minmax_table({p: by[(cond, p)] for p in mm}, mm) + [""]

        caps = [p for p in policies if (cond, p) in by and by[(cond, p)][0]["mode"] == "cap"]
        if caps:
            bases = sorted({p.split(".")[0] for p in caps})
            keys = sorted({(by[(cond, p)][0]["t"], by[(cond, p)][0]["s"]) for p in caps})
            lines.append("| t | s | " + " | ".join(bases) + " |")
            lines.append("|---|---|" + "---|" * len(bases))
            for t, s in keys:
                cells = [str(t), str(s)]
                for b in bases:
                    rows = by.get((cond, f"{b}.t{t}s{s}"), [])
                    cells.append(rule_cell(rows, t) if rows else "-")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

            if any(p.startswith("B3.") for p in caps):
                s_vals = sorted({s for t, s in keys})
                lines.append("B3 frontier, all objects (min-max fallback when the cap is not met): lost in the planned scenario / extra cost")
                lines.append("")
                lines.append("| t | " + " | ".join(f"s={s}" for s in s_vals) + " |")
                lines.append("|---|" + "---|" * len(s_vals))
                for t in sorted({t for t, _ in keys}):
                    cells = [str(t)]
                    for s in s_vals:
                        rows = [r for r in by.get((cond, f"B3.t{t}s{s}"), []) if usable(r)]
                        if rows:
                            cells.append(f"{100 * np.mean([lost(r, t) for r in rows]):.1f}% / "
                                         f"{100 * np.mean([rel_cost(r) for r in rows]):+.1f}%")
                        else:
                            cells.append("-")
                    lines.append("| " + " | ".join(cells) + " |")
                lines.append("")

            for t, s in [(1, 0), (1, 2), (2, 0)]:
                for a, b in [("B3", "B1"), ("B3", "B2")]:
                    ra = {(r["net"], r["session"]): r for r in by.get((cond, f"{a}.t{t}s{s}"), []) if usable(r)}
                    rb = {(r["net"], r["session"]): r for r in by.get((cond, f"{b}.t{t}s{s}"), []) if usable(r)}
                    keys_ab = sorted(set(ra) & set(rb))
                    if not keys_ab:
                        continue
                    for metric in ("broken", "rel_cost"):
                        num, den = defaultdict(float), defaultdict(float)
                        for key in keys_ab:
                            if metric == "broken":
                                va = float(bool(ra[key].get("claimed")) and lost(ra[key], t))
                                vb = float(bool(rb[key].get("claimed")) and lost(rb[key], t))
                            else:
                                va, vb = rel_cost(ra[key]), rel_cost(rb[key])
                            num[key[0]] += va - vb
                            den[key[0]] += 1
                        est, lo, hi = boot_ratio(num, den)
                        paired_rows.append({"cond": cond, "t": t, "s": s, "A": a, "B": b, "metric": metric,
                                            "mean": est, "ci_lo": lo, "ci_hi": hi, "objects": len(keys_ab)})

    if paired_rows:
        lines += ["## Paired differences between cap rules (A minus B, percentage points)", "",
                  "broken: claimed and still losing data in the planned scenario, over all objects. "
                  "rel_cost: extra cost over the n cheapest providers.", "",
                  "| condition | t | s | A | B | broken | rel_cost |", "|---|---|---|---|---|---|---|"]
        grouped = defaultdict(dict)
        for row in paired_rows:
            grouped[(row["cond"], row["t"], row["s"], row["A"], row["B"])][row["metric"]] = row
        for (cond, t, s, a, b), d in grouped.items():
            cells = [cond, str(t), str(s), a, b]
            for metric in ("broken", "rel_cost"):
                row = d.get(metric)
                cells.append("-" if row is None else
                             f"{100 * row['mean']:+.1f} [{100 * row['ci_lo']:+.1f}, {100 * row['ci_hi']:+.1f}]")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    with open(os.path.join(args.run_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(args.run_dir, "paired.csv"), "w", newline="") as fh:
        fields = ["cond", "t", "s", "A", "B", "metric", "mean", "ci_lo", "ci_hi", "objects"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired_rows)
    print(f"wrote {os.path.join(args.run_dir, 'summary.md')} and paired.csv")


if __name__ == "__main__":
    main()
