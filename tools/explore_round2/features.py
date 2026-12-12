"""Exploratory re-analysis of the round-2 test records (no new seeds).

Regenerates every network and observation from the recorded seeds, checks
that the recorded worst-case counts match, and writes one row per object with
pre-placement features (computed before any optimisation) and the paired
costs of the cheapest set (C0), the oracle (C4) and the worst-case rule (C3).

usage: python features.py <repo> <round2_test_dir> <out.csv.gz>
"""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

REPO, TEST, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, REPO)
from ecp.generator import make_network, observe  # noqa: E402

DIST_CODE = {"balanced": 0, "skewed": 1}
MC = 64  # random tie-breaks of the cheapest set


def exposure(d, G, r):
    """share of r-subsets of G domains that meet a candidate set of size d"""
    return 1.0 - math.comb(G - d, r) / math.comb(G, r)


def worst_counts(member, sel, G, r):
    """member: (m, G) 0/1 matrix of candidate (or true) domains; sel: (B, n) indices.
    Returns L_r for each row of sel."""
    M = member[sel]                       # (B, n, G)
    if r == 1:
        return M.sum(axis=1).max(axis=1)
    best = None
    for a, b in combinations(range(G), 2):
        c = np.maximum(M[:, :, a], M[:, :, b]).sum(axis=1)
        best = c if best is None else np.maximum(best, c)
    return best


def cheapest_draws(cost, n, rng, draws):
    """draws of the n cheapest providers with uniform tie-breaking"""
    order = np.argsort(cost, kind="stable")
    thr = cost[order[n - 1]]
    below = np.flatnonzero(cost < thr)
    tied = np.flatnonzero(cost == thr)
    need = n - len(below)
    out = np.empty((draws, n), dtype=int)
    for t in range(draws):
        out[t] = np.concatenate([below, rng.choice(tied, size=need, replace=False)])
    return out


def main():
    meta = json.loads((TEST / "run_meta.json").read_text())
    base = int(meta["seed_base"])
    conds = {c["name"]: c for c in meta["conditions"]}
    rows, mism, checked = [], 0, 0
    for name, cond in conds.items():
        recs = defaultdict(dict)
        with gzip.open(TEST / f"{name}.jsonl.gz", "rt") as fh:
            for line in fh:
                r = json.loads(line)
                recs[(r["net"], r["session"])][r["policy"]] = r
        m, G, n, k = (int(cond[x]) for x in ("m", "G", "n", "k"))
        p = n - k
        nets = sorted({key[0] for key in recs})
        for net_idx in nets:
            seq = np.random.SeedSequence([base, net_idx, m, G, DIST_CODE[cond["dist"]]])
            net = make_network(np.random.default_rng(seq), m, G, cond["dist"])
            true_m = np.zeros((m, G), dtype=np.int8)
            true_m[np.arange(m), net.g] = 1
            sessions = sorted(s for (ni, s) in recs if ni == net_idx)
            for s in sessions:
                orng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 1]))
                obs = observe(orng, net, amb=float(cond["amb"]),
                              full_unknown=float(cond["full_unknown"]),
                              wrong=float(cond["wrong"]), wrong_mode=cond["wrong_mode"])
                cand = np.zeros((m, G), dtype=np.int8)
                for i, Di in enumerate(obs.D):
                    cand[i, list(Di)] = 1
                d = cand.sum(axis=1)
                wrong = np.array([net.g[i] not in obs.D[i] for i in range(m)])
                pol = recs[(net_idx, s)]
                # check: recorded L1/L2 of every selected set
                for rec in pol.values():
                    if rec.get("sel"):
                        sel = np.array([rec["sel"]])
                        L1 = int(worst_counts(cand, sel, G, 1)[0])
                        L2 = int(worst_counts(cand, sel, G, 2)[0])
                        checked += 1
                        if L1 != rec["L1"] or L2 != rec["L2"] or \
                                int(wrong[rec["sel"]].sum()) != rec.get("wrong_selected", 0):
                            mism += 1
                rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 99]))
                cheap = cheapest_draws(net.cost, n, rng, MC)
                C0 = float(np.sort(net.cost)[:n].sum())
                row = {"cond": name, "net": net_idx, "obj": s, "m": m, "G": G, "n": n, "k": k,
                       "dist": cond["dist"], "amb": cond["amb"], "unk": cond["full_unknown"],
                       "wrong": cond["wrong"], "wmode": cond["wrong_mode"],
                       "budget": pol["B0"]["budget"], "C0": C0,
                       "amb_cheap": float((d[cheap] > 1).sum(axis=1).mean()),
                       "wrong_net": int(wrong.sum()), "wrong_cheap": float(wrong[cheap].sum(axis=1).mean())}
                for r in (1, 2):
                    e = np.array([exposure(int(x), G, r) for x in d])
                    row[f"expo{r}_cheap"] = float(e[cheap].sum(axis=1).mean())
                    row[f"expo{r}_min"] = float(np.sort(e)[:n].sum())   # n smallest: budget-free bound
                    row[f"Ltrue{r}_cheap"] = float(worst_counts(true_m, cheap, G, r).mean())
                    row[f"Lobs{r}_cheap"] = float(worst_counts(cand, cheap, G, r).mean())
                    b4 = pol.get(f"B4.t{r}s0")
                    row[f"C4_{r}"] = b4["cost"] if b4 and b4.get("claimed") else ""
                    for sv in range(0, 5 if r == 1 else 3):
                        b3 = pol.get(f"B3.t{r}s{sv}")
                        if not b3:
                            continue
                        tag = f"{r}s{sv}"
                        row[f"claim{tag}"] = int(bool(b3.get("claimed")))
                        row[f"C3_{tag}"] = b3["cost"] if b3.get("claimed") else ""
                        row[f"L3_{tag}"] = b3.get(f"L{r}", "")
                        row[f"f3_{tag}"] = b3.get("wrong_selected", "")
                        row[f"viol3_{tag}"] = int(bool(b3.get(f"viol{r}")))
                        row[f"loss3_{tag}"] = b3.get(f"loss{r}", "")
                        sel = b3.get("sel")
                        if sel:
                            row[f"amb3_{tag}"] = int((d[sel] > 1).sum())
                            row[f"expo3_{tag}"] = float(sum(exposure(int(d[i]), G, r) for i in sel))
                    for j in (1, 2):
                        bj = pol.get(f"B{j}.t{r}s0")
                        if bj:
                            row[f"claimB{j}_{r}"] = int(bool(bj.get("claimed")))
                            row[f"violB{j}_{r}"] = int(bool(bj.get(f"viol{r}")))
                            row[f"CB{j}_{r}"] = bj["cost"] if bj.get("claimed") else ""
                b0 = pol.get("B0")
                row["f0"] = b0.get("wrong_selected", "") if b0 else ""
                rows.append(row)
        print(name, "done", file=sys.stderr)
    keys = sorted({k for r in rows for k in r}, key=lambda x: (x not in rows[0], x))
    with gzip.open(OUT, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"objects {len(rows)}  checked placements {checked}  mismatches {mism}")


if __name__ == "__main__":
    main()
