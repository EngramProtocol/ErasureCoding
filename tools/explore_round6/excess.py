"""Round 6, exploratory: the pre-placement excess of the cheapest set against the prices.

For every object paired at t (B3.t{t}s0 and B4.t{t}s0 both claim), with p = n - k:
    X_true = max(0, Ltrue_min - p)   lower bound on replacements under the true domains (MĐ6)
    X_unc  = max(0, Lobs_min - p) - X_true
where L*_min is the smallest worst-case count among 32 random cheapest sets. The script
prints the cell means and the correlations between cells. The cost-model and order
variants are left out of the correlations, since they change the cost of a replacement.
Because pi_prot and X_true do not depend on the observation, cells that share networks
repeat them; the last line therefore also correlates them over the distinct settings.

    python tools/explore_round6/excess.py results/dot6/main
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np


def load(results: str) -> list:
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*.objects.jsonl.gz"))):
        cond = os.path.basename(path).split(".")[0]
        if cond.startswith("D_"):
            continue
        with gzip.open(path, "rt") as fh:
            feats = {(o["net"], o["session"]): o for o in map(json.loads, fh)}
        recs = defaultdict(dict)
        with gzip.open(os.path.join(results, cond + ".jsonl.gz"), "rt") as fh:
            for r in map(json.loads, fh):
                if r["policy"] in ("B3.t1s0", "B4.t1s0", "B3.t2s0", "B4.t2s0"):
                    recs[(r["net"], r["session"])][r["policy"]] = r
        for key, pol in recs.items():
            o = feats[key]
            for t in (1, 2):
                b3, b4 = pol.get(f"B3.t{t}s0"), pol.get(f"B4.t{t}s0")
                if not (b3 and b4 and b3["claimed"] and b4["claimed"]):
                    continue
                p, c0 = b3["n"] - b3["k"], b3["cheap_n"]
                xt = max(0, o[f"Ltrue{t}_cheap_min"] - p)
                xo = max(0, o[f"Lobs{t}_cheap_min"] - p)
                rows.append({"cond": cond, "t": t, "prot": 100 * (b4["cost"] - c0) / c0,
                             "unc": 100 * (b3["cost"] - b4["cost"]) / c0, "xt": xt, "xu": xo - xt,
                             "rep_unc": b3["outside_cheap"] - b4["outside_cheap"]})
    return rows


def main(results: str) -> None:
    rows = load(results)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["cond"], r["t"])].append(r)
    print(f"{'cell':22s} {'pairs':>5s} {'pi_prot':>7s} {'X_true':>6s} {'pi_unc':>7s} {'X_unc':>6s} {'extra repl.':>11s}")
    agg = []
    for (cond, t), rs in sorted(cells.items()):
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("prot", "xt", "unc", "xu", "rep_unc")}
        m["t"] = t
        agg.append((cond, m))
        print(f"{cond + ' t=' + str(t):22s} {len(rs):5d} {m['prot']:7.2f} {m['xt']:6.2f} {m['unc']:7.2f} {m['xu']:6.2f} {m['rep_unc']:11.2f}")
    keep = [(cond, m) for cond, m in agg if "bigcheap" not in cond and "cheapamb" not in cond]
    for x, y, label in (("xt", "prot", "X_true and pi_prot"), ("xu", "unc", "X_unc and pi_unc")):
        a, b = np.array([m[x] for _, m in keep]), np.array([m[y] for _, m in keep])
        slope, icpt = np.polyfit(a, b, 1)
        print(f"{len(keep)} cells, {label}: correlation {np.corrcoef(a, b)[0, 1]:.3f}, "
              f"slope {slope:.2f} points of C0 per provider, intercept {icpt:.2f}")
    # pi_prot and X_true depend on the network, the code and t only. Conditions of one
    # network type share their networks, so the cells above repeat these values; average
    # them per distinct setting before correlating.
    settings = defaultdict(list)
    for cond, m in keep:
        net = "balanced" if "_bal_" in cond else "skewed"
        code = "RS(16,8)" if "rs8" in cond else "RS(16,12)" if "rs12" in cond else "RS(16,10)"
        G = 16 if "G16" in cond else 8
        settings[(net, code, G, m["t"])].append(m)
    a = np.array([np.mean([m["xt"] for m in ms]) for ms in settings.values()])
    b = np.array([np.mean([m["prot"] for m in ms]) for ms in settings.values()])
    slope, icpt = np.polyfit(a, b, 1)
    print(f"{len(settings)} distinct settings (network, code, G, t), X_true and pi_prot: "
          f"correlation {np.corrcoef(a, b)[0, 1]:.3f}, slope {slope:.2f} points of C0 per provider, "
          f"intercept {icpt:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
