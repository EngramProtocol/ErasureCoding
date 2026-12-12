"""Round 6, exploratory: group D (skewed network, 25% ambiguity, 15% misdescribed providers).

For B0 and every B3 rule, on the objects where the rule claims: the mean number f of
misdescribed providers in the placement, the share with f > s_eff (s_eff = n - k - L_t),
the share that loses data under the true domains (loss_t > n - k), the same share among
f > s_eff and among f <= s_eff (MĐ1 (c) makes the latter 0), and the mean extra cost.
It also bootstraps over networks the share of the largest domain among the misdescribed
providers that B3.t1s{0,2,4} selects, against B0 on the same objects.

    python tools/explore_round6/misdescription.py results/dot6/main
"""
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

POLICIES = ["B0"] + [f"B3.t1s{s}" for s in range(5)] + [f"B3.t2s{s}" for s in range(3)]


def main(results: str) -> None:
    for cond in ("D_skw_w15r", "D_skw_w15c"):
        by = defaultdict(dict)
        with gzip.open(os.path.join(results, cond + ".jsonl.gz"), "rt") as fh:
            for r in map(json.loads, fh):
                by[(r["net"], r["session"])][r["policy"]] = r
        print(f"\n{cond}\n{'rule':9s} {'claimed':>7s} {'f':>5s} {'f>s_eff':>7s} {'loses data':>10s} "
              f"{'| f>s_eff':>8s} {'| f<=s_eff':>9s} {'extra cost':>10s}")
        for pol in POLICIES:
            recs = [d[pol] for d in by.values() if pol in d]
            t = 1 if pol == "B0" else int(pol[4])
            cl = recs if pol == "B0" else [r for r in recs if r["claimed"]]
            p = cl[0]["n"] - cl[0]["k"]
            f = np.array([r["wrong_selected"] for r in cl])
            over = f > np.array([p - r[f"L{t}"] for r in cl])
            lost = np.array([r[f"loss{t}"] > p for r in cl])
            cost = np.mean([100 * (r["cost"] - r["cheap_n"]) / r["cheap_n"] for r in cl])
            print(f"{pol:9s} {len(cl) / len(recs):7.3f} {f.mean():5.2f} {over.mean():7.3f} {lost.mean():10.3f} "
                  f"{lost[over].mean() if over.any() else float('nan'):8.3f} "
                  f"{lost[~over].mean() if (~over).any() else float('nan'):9.3f} {cost:10.2f}")
        for pol in ("B3.t1s0", "B3.t1s2", "B3.t1s4"):
            per = defaultdict(lambda: np.zeros(4))
            for (net, _), d in by.items():
                b3, b0 = d.get(pol), d["B0"]
                if b3 and b3["claimed"]:
                    per[net] += [b3["wrong_big"], b3["wrong_selected"], b0["wrong_big"], b0["wrong_selected"]]
            A = np.array([per[k] for k in sorted(per)])

            def stat(a):
                s = a.sum(0)
                return s[0] / s[1] - s[2] / s[3]
            rng = np.random.default_rng(12345)
            boot = [stat(A[rng.integers(0, len(A), len(A))]) for _ in range(2000)]
            s = A.sum(0)
            print(f"{pol}: largest domain among misdescribed selected, B3 {s[0] / s[1]:.3f}, B0 {s[2] / s[3]:.3f}, "
                  f"difference {stat(A):.3f} [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")


if __name__ == "__main__":
    main(sys.argv[1])
