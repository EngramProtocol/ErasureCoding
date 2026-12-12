"""Aggregates for the exploratory round-2 re-analysis (reads features.py output).

usage: python analyze.py feat_r2.csv.gz > summary.txt
"""
import csv
import gzip
import math
import sys
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(gzip.open(sys.argv[1], "rt")))


def num(x):
    return float(x) if x not in ("", None) else None


def boot_mean(groups, B=2000, seed=12345):
    """groups: list of per-network arrays. Resample networks, pool objects."""
    rng = np.random.default_rng(seed)
    nets = [g for g in groups if len(g)]
    if not nets:
        return None, None, None
    pooled = np.concatenate(nets)
    est = pooled.mean()
    idx = rng.integers(0, len(nets), size=(B, len(nets)))
    sums = np.array([g.sum() for g in nets])
    cnts = np.array([len(g) for g in nets])
    bs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


by_cond = defaultdict(list)
for r in rows:
    by_cond[r["cond"]].append(r)
order = list(by_cond)

print("== 1. Price split per cell (s = 0), paired objects, mean over pooled objects,"
      " 95% CI by resampling networks (2000, seed 12345)")
print(f"{'cond':12s} r  pairs  cov3   prot   unc    Delta [CI]            Delta>0 share  H    a*avg  amb_cheap")
for c in order:
    R = by_cond[c]
    n, k, G = int(R[0]["n"]), int(R[0]["k"]), int(R[0]["G"])
    p = n - k
    for t in (1, 2):
        per_net = defaultdict(list)
        cov = np.mean([int(x[f"claim{t}s0"]) for x in R])
        for x in R:
            C0, C3, C4 = num(x["C0"]), num(x[f"C3_{t}s0"]), num(x[f"C4_{t}"])
            if C3 is None or C4 is None:
                continue
            per_net[x["net"]].append(((C4 - C0) / C0 * 100, (C3 - C4) / C0 * 100))
        prot = [np.array([a for a, b in v]) for v in per_net.values()]
        unc = [np.array([b for a, b in v]) for v in per_net.values()]
        dlt = [np.array([b - a for a, b in v]) for v in per_net.values()]
        pairs = sum(len(v) for v in per_net.values())
        if not pairs:
            print(f"{c:12s} {t}  0")
            continue
        pm = np.concatenate(prot).mean()
        um = np.concatenate(unc).mean()
        de, lo, hi = boot_mean(dlt)
        pos = np.mean(np.concatenate(dlt) > 0)
        H = ((p) / n) / (t / G)
        # averaging threshold for ambiguity with candidate size 2 or 3 equally likely
        e1 = t / G
        ebar = (1 - math.comb(G - 2, t) / math.comb(G, t) + 1 - math.comb(G - 3, t) / math.comb(G, t)) / 2
        astar = (p - n * e1) / (n * (ebar - e1))
        ac = np.mean([float(x["amb_cheap"]) for x in R]) / n
        print(f"{c:12s} {t} {pairs:5d}  {cov:5.3f} {pm:6.2f} {um:6.2f} {de:7.2f} [{lo:6.2f},{hi:6.2f}]  {pos:5.3f}"
              f"   {H:4.2f} {astar:5.2f}  {ac:5.3f}")

print("\n== 2. Excess of the cheapest set over the capacity p-s (s = 0), before any optimisation")
print("u_prot = max(0, Ltrue(S0) - p);  u_tot = max(0, Lobs(S0) - p);  u_unc = u_tot - u_prot;"
      "  expo = sum of exposures of S0")
print(f"{'cond':12s} r  Ltrue  Lobs   expo   u_prot u_unc   prot   unc   sign(Delta) vs sign(u_unc-u_prot) agree")
for c in order:
    R = by_cond[c]
    n, k = int(R[0]["n"]), int(R[0]["k"])
    p = n - k
    for t in (1, 2):
        Lt = np.array([float(x[f"Ltrue{t}_cheap"]) for x in R])
        Lo = np.array([float(x[f"Lobs{t}_cheap"]) for x in R])
        ex = np.array([float(x[f"expo{t}_cheap"]) for x in R])
        up = np.maximum(0, Lt - p)
        ut = np.maximum(0, Lo - p)
        uu = ut - up
        prs = [(num(x["C0"]), num(x[f"C3_{t}s0"]), num(x[f"C4_{t}"])) for x in R]
        ok = [i for i, (a, b, cc) in enumerate(prs) if b is not None and cc is not None]
        if not ok:
            continue
        d = np.array([(prs[i][1] - 2 * prs[i][2] + prs[i][0]) / prs[i][0] for i in ok])
        sgn = np.sign(uu[ok] - up[ok])
        agree = np.mean(np.sign(np.round(d, 9)) == sgn)
        pm = np.mean([(prs[i][2] - prs[i][0]) / prs[i][0] * 100 for i in ok])
        um = np.mean([(prs[i][1] - prs[i][2]) / prs[i][0] * 100 for i in ok])
        print(f"{c:12s} {t} {Lt.mean():6.2f} {Lo.mean():6.2f} {ex.mean():6.2f} {up.mean():6.2f} {uu.mean():6.2f}"
              f" {pm:6.2f} {um:6.2f}   {agree:5.3f}")

print("\n== 3. Unclaimed worst-case placements: does the budget-free exposure bound already rule them out?")
print(f"{'cond':12s} target  unclaimed  bound>p-s (structural, proven)")
for c in order:
    R = by_cond[c]
    n, k = int(R[0]["n"]), int(R[0]["k"])
    p = n - k
    for t, smax in ((1, 4), (2, 2)):
        for sv in range(smax + 1):
            key = f"claim{t}s{sv}"
            if key not in R[0]:
                continue
            unc = [x for x in R if x[key] == "0"]
            if not unc:
                continue
            proven = sum(float(x[f"expo{t}_min"]) > p - sv + 1e-9 for x in unc)
            print(f"{c:12s} r={t} s={sv}  {len(unc):5d}  {proven:5d}")

print("\n== 4. Tightness of the averaging bound on the chosen worst-case placements (claimed, s = 0)")
for t in (1, 2):
    gaps, n_eq = [], 0
    for x in rows:
        L, e = num(x.get(f"L3_{t}s0")), num(x.get(f"expo3_{t}s0"))
        if L is None or e is None or x[f"claim{t}s0"] != "1":
            continue
        g = L - math.ceil(e - 1e-9)
        gaps.append(g)
    gaps = np.array(gaps)
    print(f"r={t}: placements {len(gaps)}, L_r - ceil(bound): mean {gaps.mean():.2f}, "
          f"share 0: {np.mean(gaps == 0):.3f}, share <=1: {np.mean(gaps <= 1):.3f}, max {gaps.max():.0f}")

print("\n== 5. Misdescribed providers: how many the placements contain (f), E3 only")
print(f"{'cond':12s} wrong/net  cheap  B0(random)  B3 s=0   s=1   s=2   s=3   s=4    uniform n*w/m")
for c in order:
    R = by_cond[c]
    if not R[0]["cond"].startswith("E3"):
        continue
    n, m = int(R[0]["n"]), int(R[0]["m"])
    wn = np.mean([float(x["wrong_net"]) for x in R])
    ch = np.mean([float(x["wrong_cheap"]) for x in R])
    f0 = np.mean([float(x["f0"]) for x in R if x["f0"] != ""])
    fs = []
    for sv in range(5):
        vals = [float(x[f"f3_1s{sv}"]) for x in R if x[f"claim1s{sv}"] == "1" and x[f"f3_1s{sv}"] != ""]
        fs.append(np.mean(vals) if vals else float("nan"))
    print(f"{c:12s} {wn:6.2f}  {ch:6.2f}  {f0:6.2f}     " + "  ".join(f"{v:5.2f}" for v in fs)
          + f"   {n * wn / m:5.2f}")

print("\n== 6. Effective margin and violations, B3 r=1 claimed placements in E3")
print(f"{'cond':12s} s  certified  f>s_eff  viol  viol|f>s_eff  viol|f<=s_eff")
for c in order:
    R = by_cond[c]
    if not R[0]["cond"].startswith("E3"):
        continue
    n, k = int(R[0]["n"]), int(R[0]["k"])
    p = n - k
    for sv in range(5):
        cl = [x for x in R if x[f"claim1s{sv}"] == "1"]
        if not cl:
            continue
        f = np.array([float(x[f"f3_1s{sv}"]) for x in cl])
        seff = np.array([p - float(x[f"L3_1s{sv}"]) for x in cl])
        v = np.array([int(x[f"viol3_1s{sv}"]) for x in cl])
        over = f > seff
        a = v[over].mean() if over.any() else float("nan")
        b = v[~over].mean() if (~over).any() else float("nan")
        print(f"{c:12s} {sv}  {len(cl):5d}  {over.mean():6.3f}  {v.mean():5.3f}   {a:6.3f}      {b:6.3f}")
