#!/usr/bin/env python3
"""Score the pre-registered hypotheses of PREREG.md on a run directory.

Usage: python scripts/score_prereg.py results/dot2/test

Writes score.md and score.json into the run directory. Definitions, cells and
thresholds are those of PREREG.md; changing them after the tag ec-prereg-v1
makes the affected criteria exploratory.
"""

from __future__ import annotations

import argparse
import gzip
import glob
import json
import os
from collections import defaultdict

import numpy as np

N_BOOT = 2000
SEED = 12345
CORRECT_SET_GROUPS = ("E1", "E2", "E4")
H2_CELLS = [("E2_skw_a50", 1), ("E2_skw_a50", 2), ("E4_m128", 1), ("E4_m128", 2), ("E2_bal_a50", 2)]
H2_MIN_LOWER = 0.10
H3_CONDS = ["E2_bal_a25", "E2_bal_a50", "E2_bal_u10", "E2_skw_a25", "E2_skw_a50", "E2_skw_u10"]
H3_MAX_UPPER = 0.12
H4B_CONDS = ["E3_skw_w15r", "E3_skw_w15c"]
H4B_MAX_UPPER = -0.05


def load(run_dir):
    recs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl.gz"))):
        with gzip.open(path, "rt") as fh:
            recs.extend(json.loads(line) for line in fh if line.strip())
    return recs


def usable(r):
    return r.get("selected", False) and r.get("valid", False) and "error" not in r


def lost(r, t):
    return bool(r["any_fail1"] if t == 1 else r["any_fail2"])


def pooled(num: dict, den: dict):
    """Pooled ratio sum(num)/sum(den) and its 95% bootstrap interval over networks."""
    nets = sorted(n for n in den if den[n] > 0)
    if not nets:
        return float("nan"), float("nan"), float("nan"), 0
    a = np.array([num.get(n, 0.0) for n in nets])
    b = np.array([den[n] for n in nets], dtype=float)
    est = float(a.sum() / b.sum())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(nets), size=(N_BOOT, len(nets)))
    boot = a[idx].sum(axis=1) / b[idx].sum(axis=1)
    return est, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(nets)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.run_dir, "run_meta.json")))
    recs = load(args.run_dir)
    by = defaultdict(list)
    for r in recs:
        by[(r["cond"], r["policy"])].append(r)
    rows = []

    # H1: claimed B3 and B4 cap sets never break when candidate sets contain the truth
    broken, cells = 0, 0
    for (cond, policy), rs in by.items():
        if rs[0]["group"] not in CORRECT_SET_GROUPS or rs[0]["mode"] != "cap" or rs[0]["kind"] not in ("robust", "oracle"):
            continue
        cells += 1
        broken += sum(1 for r in rs if usable(r) and r.get("claimed") and lost(r, r["t"]))
    rows.append({"id": "H1", "cell": f"{cells} (condition, rule) cells", "estimate": broken,
                 "threshold": "0 broken objects", "pass": broken == 0 and cells > 0})

    # H2: label and expected-count rules with the same cap break often
    for cond, t in H2_CELLS:
        for base in ("B1", "B2"):
            num, den = defaultdict(float), defaultdict(float)
            for r in by.get((cond, f"{base}.t{t}s0"), []):
                if usable(r) and r.get("claimed"):
                    den[r["net"]] += 1
                    num[r["net"]] += lost(r, t)
            est, lo, hi, nets = pooled(num, den)
            rows.append({"id": "H2", "cell": f"{cond}, {base}.t{t}s0", "estimate": est, "ci": [lo, hi],
                         "threshold": f"lower > {H2_MIN_LOWER}", "pass": lo > H2_MIN_LOWER})

    # H3: a one-domain certificate costs little over the n cheapest providers
    for cond in H3_CONDS:
        num, den = defaultdict(float), defaultdict(float)
        for r in by.get((cond, "B3.t1s0"), []):
            if usable(r) and r.get("claimed"):
                den[r["net"]] += 1
                num[r["net"]] += r["cost"] / r["cheap_n"] - 1.0
        est, lo, hi, nets = pooled(num, den)
        rows.append({"id": "H3", "cell": f"{cond}, B3.t1s0", "estimate": est, "ci": [lo, hi],
                     "threshold": f"upper <= {H3_MAX_UPPER}", "pass": hi <= H3_MAX_UPPER})

    # H4a: realised loss never exceeds the certified worst case plus misdescribed selected providers
    viol = sum(1 for r in recs if usable(r) and (r["loss1"] > r["L1"] + r["wrong_selected"]
                                                or r["loss2"] > r["L2"] + r["wrong_selected"]))
    checked = sum(1 for r in recs if usable(r))
    rows.append({"id": "H4a", "cell": f"{checked} records", "estimate": viol,
                 "threshold": "0 violations", "pass": viol == 0 and checked > 0})

    # H4b: a margin of 2 lowers the loss rate under one failed domain when sets are wrong
    for cond in H4B_CONDS:
        s0 = {(r["net"], r["session"]): r for r in by.get((cond, "B3.t1s0"), []) if usable(r)}
        s2 = {(r["net"], r["session"]): r for r in by.get((cond, "B3.t1s2"), []) if usable(r)}
        num, den = defaultdict(float), defaultdict(float)
        for key in sorted(set(s0) & set(s2)):
            den[key[0]] += 1
            num[key[0]] += float(lost(s2[key], 1)) - float(lost(s0[key], 1))
        est, lo, hi, nets = pooled(num, den)
        rows.append({"id": "H4b", "cell": f"{cond}, B3.t1s2 minus B3.t1s0", "estimate": est, "ci": [lo, hi],
                     "threshold": f"upper < {H4B_MAX_UPPER}", "pass": hi < H4B_MAX_UPPER})

    passed = sum(r["pass"] for r in rows)
    lines = ["# Pre-registered criteria", "",
             f"Run: `{os.path.abspath(args.run_dir)}`, seed base {meta.get('seed_base')}, "
             f"commit {meta.get('git_commit')}, tags {meta.get('git_tags')}", "",
             f"**{passed} of {len(rows)} criteria pass.**", "",
             "| id | cell | estimate | 95% CI | threshold | pass |", "|---|---|---|---|---|---|"]
    for r in rows:
        ci = r.get("ci")
        est = r["estimate"]
        est_s = f"{est:.4f}" if isinstance(est, float) else str(est)
        ci_s = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "-"
        lines.append(f"| {r['id']} | {r['cell']} | {est_s} | {ci_s} | {r['threshold']} | {'yes' if r['pass'] else 'NO'} |")
    with open(os.path.join(args.run_dir, "score.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(args.run_dir, "score.json"), "w") as fh:
        json.dump({"passed": passed, "total": len(rows), "rows": rows}, fh, indent=2)
    print("\n".join(lines))
    if meta.get("seed_base") != 2000:
        print("\nnote: this run does not use the test seeds; the scores are not the pre-registered result")


if __name__ == "__main__":
    main()
