#!/usr/bin/env python3
"""Round-6 analysis: correctness checks K1 to K6, hypotheses H6.1 to H6.6 and
the descriptive tables of PREREG_round6.md.

usage:
  python scripts/analyze_round6.py --main results/dot6/main \
      [--scale results/dot6/scale] --out results/dot6/analysis

Writes summary_round6.md, cells_round6.csv, criteria_round6.json and, with
--scale, scale_round6.csv. Estimates are means over pooled objects; intervals
resample the networks (2,000 times, seed 12345), with the same resamples for
both sides of a paired comparison.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecp.generator import make_network  # noqa: E402

B_RESAMPLES = 2000
SEED = 12345
LEVELS = ("00", "25u", "37u", "50u", "75u")
ALPHA = {"00": 0.0, "25u": 25.0, "37u": 37.5, "50u": 50.0, "75u": 75.0}
NETS = ("bal", "skw")


# ---------------------------------------------------------------- loading

def load(directory: Path) -> tuple:
    """records[cond][(net, session)][policy] and objects[cond][(net, session)]"""
    records, objects, meta = {}, {}, {}
    run_meta = json.loads((directory / "run_meta.json").read_text())
    for c in run_meta["conditions"]:
        meta[c["name"]] = c
    for path in sorted(directory.glob("*.jsonl.gz")):
        if path.name.endswith(".objects.jsonl.gz"):
            cond = path.name[: -len(".objects.jsonl.gz")]
            with gzip.open(path, "rt") as fh:
                objects[cond] = {(o["net"], o["session"]): o for o in map(json.loads, fh)}
        else:
            cond = path.name[: -len(".jsonl.gz")]
            per = defaultdict(dict)
            with gzip.open(path, "rt") as fh:
                for r in map(json.loads, fh):
                    per[(r["net"], r["session"])][r["policy"]] = r
            records[cond] = dict(per)
    return records, objects, meta, run_meta


# -------------------------------------------------------------- bootstrap

class Boot:
    """Pooled-object means with network resampling. Values are grouped by
    network; the resample indices are drawn once per call from a fixed seed,
    so two statistics computed on the same networks share their resamples."""

    def __init__(self, nets, seed: int = SEED):
        self.nets = sorted(set(nets))
        self.idx = np.random.default_rng(seed).integers(0, len(self.nets),
                                                        size=(B_RESAMPLES, len(self.nets)))

    def dist(self, pairs):
        """pairs: iterable of (network, value). Returns (estimate, resampled estimates, n);
        resamples without any object are dropped."""
        sums = defaultdict(float)
        cnts = defaultdict(int)
        for net, v in pairs:
            sums[net] += v
            cnts[net] += 1
        n = sum(cnts.values())
        if n == 0:
            return (None, None, 0)
        s = np.array([sums.get(k, 0.0) for k in self.nets])
        c = np.array([cnts.get(k, 0) for k in self.nets])
        bs_c = c[self.idx].sum(axis=1)
        ok = bs_c > 0
        return (float(s.sum() / c.sum()), s[self.idx].sum(axis=1)[ok] / bs_c[ok], int(n))

    def mean(self, pairs):
        """pairs: iterable of (network, value). Returns (estimate, lo, hi, n)."""
        est, bs, n = self.dist(pairs)
        if est is None:
            return (None, None, None, 0)
        return (est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), n)

    def ratio(self, triples):
        """triples: (network, a, b) per object. Returns (sum a / sum b, lo, hi, n)."""
        sa, sb, cnt = defaultdict(float), defaultdict(float), defaultdict(int)
        for net, a, b in triples:
            sa[net] += a
            sb[net] += b
            cnt[net] += 1
        n = sum(cnt.values())
        A = np.array([sa.get(k, 0.0) for k in self.nets])
        Bv = np.array([sb.get(k, 0.0) for k in self.nets])
        if n == 0 or Bv.sum() == 0:
            return (None, None, None, n)
        bA, bB = A[self.idx].sum(axis=1), Bv[self.idx].sum(axis=1)
        ok = bB != 0
        bs = bA[ok] / bB[ok]
        return (float(A.sum() / Bv.sum()), float(np.percentile(bs, 2.5)),
                float(np.percentile(bs, 97.5)), int(n))

    def ratio_diff(self, num_a, den_a, num_b, den_b):
        """Difference of pooled ratios a - b; arguments map network -> sum."""
        def vec(d):
            return np.array([d.get(k, 0.0) for k in self.nets], dtype=float)
        na, da, nb, db = map(vec, (num_a, den_a, num_b, den_b))
        if da.sum() == 0 or db.sum() == 0:
            return (None, None, None)
        est = na.sum() / da.sum() - nb.sum() / db.sum()
        A, Bd = da[self.idx].sum(axis=1), db[self.idx].sum(axis=1)
        ok = (A > 0) & (Bd > 0)
        bs = na[self.idx].sum(axis=1)[ok] / A[ok] - nb[self.idx].sum(axis=1)[ok] / Bd[ok]
        return (float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


# ---------------------------------------------------------------- helpers

def claimed(rec) -> bool:
    return bool(rec and rec.get("claimed"))


def prices(objs: dict, t: int):
    """Per paired object: (net, key, C0, C3, C4)."""
    out = []
    for key, pol in objs.items():
        b3, b4 = pol.get(f"B3.t{t}s0"), pol.get(f"B4.t{t}s0")
        if claimed(b3) and claimed(b4):
            out.append((key[0], key, float(b3["cheap_n"]), float(b3["cost"]), float(b4["cost"])))
    return out


def unc_by_key(objs: dict, t: int) -> dict:
    return {key: 100.0 * (c3 - c4) / c0 for _, key, c0, c3, c4 in prices(objs, t)}


def state(rec) -> str:
    if claimed(rec):
        return "certified"
    fs = rec.get("free_status")
    if fs == 2:
        return "structural"
    if fs == 0 and rec.get("free_cost") is not None and rec["free_cost"] > rec["budget"] + 1e-9:
        return "budget"
    return "unresolved"


def fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def ci(t):
    return f"{fmt(t[0])} [{fmt(t[1])}, {fmt(t[2])}]"


def p_some_domain_short(sizes, ambiguous: int, need: int) -> float:
    """Exact probability that some domain keeps fewer than `need` exactly described
    providers when `ambiguous` providers, drawn uniformly, become ambiguous."""
    poly = [1]
    for N in sizes:
        term = [math.comb(N, x) for x in range(0, max(N - need, -1) + 1)]
        new = [0] * (len(poly) + len(term) - 1)
        for i, u in enumerate(poly):
            for j, v in enumerate(term):
                new[i + j] += u * v
        poly = new
    ok = poly[ambiguous] if ambiguous < len(poly) else 0
    return 1.0 - ok / math.comb(sum(sizes), ambiguous)


def domain_sizes(m: int, G: int, dist: str) -> list:
    net = make_network(np.random.default_rng(0), m, G, dist)
    return np.bincount(net.g, minlength=G).tolist()


# ------------------------------------------------------------ correctness

def checks(R: dict, F: dict) -> dict:
    out = {"K1": 0, "K2_claim": 0, "K2_cost": 0, "K2_feature": 0, "K2_oracle": 0,
           "K3_claim": 0, "K3_cost": 0, "K4": 0, "K5": 0,
           "K6_claimed_not_optimal": 0, "K6_unclaimed_not_proven": 0, "time_limit_records": 0}
    for cond, objs in R.items():
        group = cond.split("_")[0]
        for key, pol in objs.items():
            for name, rec in pol.items():
                if "." not in name:
                    continue
                if rec.get("status1") == 1 or rec.get("status2") == 1 or rec.get("free_status") == 1:
                    out["time_limit_records"] += 1
                if claimed(rec) and rec.get("status1") != 0:
                    out["K6_claimed_not_optimal"] += 1
                if rec.get("claimed") is False and rec.get("status1") != 2:
                    out["K6_unclaimed_not_proven"] += 1
                if name.startswith("B3.") and claimed(rec):
                    t = int(name[4])
                    if group in ("A", "B") and rec.get(f"viol{t}"):
                        out["K4"] += 1
                    if group == "D":
                        seff = rec["n"] - rec["k"] - rec[f"L{t}"]
                        if rec["wrong_selected"] <= seff and rec.get(f"viol{t}"):
                            out["K5"] += 1
            if group in ("A", "B"):
                for t in (1, 2):
                    b3, b4 = pol.get(f"B3.t{t}s0"), pol.get(f"B4.t{t}s0")
                    if claimed(b3) and claimed(b4):
                        c0 = float(b3["cheap_n"])
                        if not (c0 <= b4["cost"] + 1e-9 and b4["cost"] <= b3["cost"] + 1e-9):
                            out["K1"] += 1
    for nt in NETS:
        conds = [f"A_{nt}_{lv}" for lv in LEVELS if f"A_{nt}_{lv}" in R]
        for lo, hi in zip(conds, conds[1:]):
            for key in set(R[lo]) & set(R[hi]):
                for t in (1, 2):
                    for s in (0, 1, 2):
                        a, b = R[lo][key].get(f"B3.t{t}s{s}"), R[hi][key].get(f"B3.t{t}s{s}")
                        if a is None or b is None:
                            continue
                        if claimed(b) and not claimed(a):
                            out["K2_claim"] += 1
                        if claimed(a) and claimed(b) and b["cost"] < a["cost"] - 1e-9:
                            out["K2_cost"] += 1
                    o_a, o_b = R[lo][key].get(f"B4.t{t}s0"), R[hi][key].get(f"B4.t{t}s0")
                    if o_a and o_b and (o_a.get("cost") != o_b.get("cost")):
                        out["K2_oracle"] += 1
                    fa, fb = F.get(lo, {}).get(key), F.get(hi, {}).get(key)
                    if fa and fb and f"Lobs{t}_cheap" in fa and fb[f"Lobs{t}_cheap"] < fa[f"Lobs{t}_cheap"] - 1e-9:
                        out["K2_feature"] += 1
        chain = [f"B_{nt}_rs8", f"A_{nt}_50u", f"B_{nt}_rs12"]
        if all(c in R for c in chain):
            keys = set(R[chain[0]]) & set(R[chain[1]]) & set(R[chain[2]])
            for key in keys:
                for t in (1, 2):
                    names = [f"B3.t{t}s{s}" for s in (0, 1, 2)] + [f"B4.t{t}s0"]
                    for name in names:
                        recs = [R[c][key].get(name) for c in chain]
                        if any(r is None for r in recs):
                            continue
                        cl = [claimed(r) for r in recs]
                        if (cl[2] and not cl[1]) or (cl[1] and not cl[0]):
                            out["K3_claim"] += 1
                        costs = [r["cost"] if claimed(r) else None for r in recs]
                        for x, y in zip(costs, costs[1:]):
                            if x is not None and y is not None and y < x - 1e-9:
                                out["K3_cost"] += 1
    return out


# --------------------------------------------------------------- cells

def cell_table(R: dict, F: dict, nets_of: dict) -> list:
    rows = []
    for cond, objs in R.items():
        boot = Boot(nets_of[cond])
        for t in (1, 2):
            pr = prices(objs, t)
            prot = boot.mean((net, 100 * (c4 - c0) / c0) for net, _, c0, c3, c4 in pr)
            unc = boot.mean((net, 100 * (c3 - c4) / c0) for net, _, c0, c3, c4 in pr)
            dlt = boot.mean((net, 100 * (c3 - 2 * c4 + c0) / c0) for net, _, c0, c3, c4 in pr)
            pos = (sum(1 for _, _, c0, c3, c4 in pr if c3 - 2 * c4 + c0 > 1e-9) / len(pr)) if pr else None
            row = {"cond": cond, "t": t, "objects": len(objs), "pairs": len(pr),
                   "prot": prot[0], "prot_lo": prot[1], "prot_hi": prot[2],
                   "unc": unc[0], "unc_lo": unc[1], "unc_hi": unc[2],
                   "delta": dlt[0], "delta_lo": dlt[1], "delta_hi": dlt[2], "delta_pos": pos}
            for s in (0, 1, 2):
                recs = [pol.get(f"B3.t{t}s{s}") for pol in objs.values()]
                recs = [r for r in recs if r is not None]
                if not recs:
                    continue
                st = defaultdict(int)
                for r in recs:
                    st[state(r)] += 1
                row[f"cov_s{s}"] = st["certified"] / len(recs)
                for k in ("structural", "budget", "unresolved"):
                    row[f"{k}_s{s}"] = st[k]
            b3 = [pol.get(f"B3.t{t}s0") for pol in objs.values()]
            b3 = [r for r in b3 if claimed(r)]
            b4 = [pol.get(f"B4.t{t}s0") for pol in objs.values()]
            b4 = [r for r in b4 if claimed(r)]
            row["amb_kept"] = float(np.mean([r["amb_selected"] for r in b3])) if b3 else None
            row["outside_b3"] = float(np.mean([r["outside_cheap"] for r in b3])) if b3 else None
            row["outside_b4"] = float(np.mean([r["outside_cheap"] for r in b4])) if b4 else None
            feats = list(F.get(cond, {}).values())
            for f in ("amb_cheap", f"expo{t}_cheap", f"Lobs{t}_cheap", f"Ltrue{t}_cheap"):
                vals = [x[f] for x in feats if f in x]
                row[f.replace(str(t), "r") if f != "amb_cheap" else f] = float(np.mean(vals)) if vals else None
            rows.append(row)
    return rows


# ----------------------------------------------------------- hypotheses

def paired_diff(boot, a: dict, b: dict):
    """mean of a[key] - b[key] over common keys (key = (net, session))"""
    keys = set(a) & set(b)
    return boot.mean((k[0], a[k] - b[k]) for k in keys)


def indep_diff(nets_a, pairs_a, nets_b, pairs_b):
    """Difference of pooled means of two groups on different networks, with
    independent network resamples (seeds 12345 and 12346)."""
    ea, da, na = Boot(nets_a, SEED).dist(pairs_a)
    eb, db, nb = Boot(nets_b, SEED + 1).dist(pairs_b)
    if ea is None or eb is None:
        return (None, None, None)
    k = min(len(da), len(db))
    d = da[:k] - db[:k]
    return (ea - eb, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def hypotheses(R: dict, F: dict, meta: dict, nets_of: dict) -> dict:
    H = {}

    def boot_for(*conds):
        nets = set()
        for c in conds:
            nets |= set(nets_of.get(c, []))
        return Boot(nets)

    # H6.1
    cells = []
    for nt in NETS:
        for lv in ("25u", "37u", "50u", "75u"):
            c = f"A_{nt}_{lv}"
            if c not in R:
                continue
            u1, u2 = unc_by_key(R[c], 1), unc_by_key(R[c], 2)
            res = paired_diff(boot_for(c), u2, u1)
            cells.append({"cell": c, "diff_r2_minus_r1": res, "pass": res[1] is not None and res[1] > 0})
    H["H6.1"] = {"cells": cells, "supported": bool(cells) and len(cells) == 8 and all(x["pass"] for x in cells)}

    # H6.2: pi_unc(t=1) / pi_unc(t=2), pooled sums on objects paired at both t
    cells = []
    for nt in NETS:
        for lv in ("25u", "37u", "50u"):
            c = f"A_{nt}_{lv}"
            if c not in R:
                continue
            u1, u2 = unc_by_key(R[c], 1), unc_by_key(R[c], 2)
            keys = set(u1) & set(u2)
            res = boot_for(c).ratio((k[0], u1[k], u2[k]) for k in keys)
            cells.append({"cell": c, "ratio_r1_over_r2": res, "pass": res[2] is not None and res[2] < 1 / 3})
    H["H6.2"] = {"cells": cells, "supported": len(cells) == 6 and all(x["pass"] for x in cells)}

    # H6.3: (a) balanced Delta > 0 at 25 and 50%, (b) skewed Delta < 0 at 25%,
    # (c) pi_unc(t=2) larger in the skewed than in the balanced network at 25 and 50%
    want = [("A_bal_25u", ">"), ("A_bal_50u", ">"), ("A_skw_25u", "<")]
    cells = []
    for c, sign in want:
        if c not in R:
            continue
        boot = boot_for(c)
        res = boot.mean((net, 100 * (c3 - 2 * c4 + c0) / c0) for net, _, c0, c3, c4 in prices(R[c], 2))
        ok = res[0] is not None and ((res[1] > 0) if sign == ">" else (res[2] < 0))
        cells.append({"cell": c, "expected": sign + "0", "delta_r2": res, "pass": bool(ok)})
    for lv in ("25u", "50u"):
        a, b = f"A_skw_{lv}", f"A_bal_{lv}"
        if a not in R or b not in R:
            continue
        pa = [(net, 100 * (c3 - c4) / c0) for net, _, c0, c3, c4 in prices(R[a], 2)]
        pb = [(net, 100 * (c3 - c4) / c0) for net, _, c0, c3, c4 in prices(R[b], 2)]
        res = indep_diff(nets_of[a], pa, nets_of[b], pb)
        cells.append({"cell": f"{a} minus {b}", "unc_r2_diff": res, "pass": res[1] is not None and res[1] > 0})
    H["H6.3"] = {"cells": cells, "supported": len(cells) == 5 and all(x["pass"] for x in cells)}

    # H6.4
    cells = []
    for nt in NETS:
        u, d = f"A_{nt}_50u", f"A_{nt}_50d"
        if u not in R or d not in R:
            continue
        boot = boot_for(u, d)
        for t in (1, 2):
            la = {k: f[f"Lobs{t}_cheap"] for k, f in F.get(d, {}).items()}
            lb = {k: f[f"Lobs{t}_cheap"] for k, f in F.get(u, {}).items()}
            ra = paired_diff(boot, la, lb)
            rb = paired_diff(boot, unc_by_key(R[d], t), unc_by_key(R[u], t))
            cells.append({"cell": f"{nt} t={t}", "L_cheap_diff": ra, "unc_diff": rb,
                          "pass": ra[1] is not None and ra[1] > 0 and rb[1] is not None and rb[1] > 0})
    H["H6.4"] = {"cells": cells, "supported": len(cells) == 4 and all(x["pass"] for x in cells)}

    # H6.5
    cells_a, cells_b = [], []
    for nt in NETS:
        rs8, rs10, rs12 = f"B_{nt}_rs8", f"A_{nt}_50u", f"B_{nt}_rs12"
        if rs8 in R and rs10 in R:
            res = paired_diff(boot_for(rs8, rs10), unc_by_key(R[rs8], 2), unc_by_key(R[rs10], 2))
            cells_a.append({"cell": nt, "unc_rs8_minus_rs10": res, "pass": res[2] is not None and res[2] < 0})
        if rs12 in R:
            c = meta[rs12]
            n, k = int(c["n"]), int(c["k"])
            need = n // int(c["G"])
            pred = p_some_domain_short(domain_sizes(int(c["m"]), int(c["G"]), c["dist"]),
                                       int(round(float(c["amb"]) * int(c["m"]))), need)
            recs = [pol.get("B3.t2s0") for pol in R[rs12].values()]
            recs = [r for r in recs if r is not None]
            obs = sum(state(r) == "structural" for r in recs) / len(recs)
            se = math.sqrt(pred * (1 - pred) / len(recs)) if 0 < pred < 1 else 0.0
            cells_b.append({"cell": nt, "predicted": pred, "observed": obs, "objects": len(recs),
                            "se": se, "pass": abs(obs - pred) <= 3 * se + 1e-12})
    H["H6.5"] = {"a": cells_a, "b": cells_b,
                 "supported": len(cells_a) == 2 and len(cells_b) == 2
                 and all(x["pass"] for x in cells_a + cells_b)}

    # H6.6
    res = {}
    for c in ("D_skw_w15r", "D_skw_w15c"):
        if c not in R:
            continue
        boot = boot_for(c)
        pairs = []
        for key, pol in R[c].items():
            b3, b0 = pol.get("B3.t1s4"), pol.get("B0")
            if claimed(b3) and b0 and b0.get("selected"):
                pairs.append((key[0], b3["wrong_selected"] - b0["wrong_selected"]))
        r = boot.mean(pairs)
        res[f"a_{c}"] = {"f_B3s4_minus_B0": r, "pass": r[1] is not None and r[1] > 0}
    if "D_skw_w15r" in R and "D_skw_w15c" in R:
        boot = boot_for("D_skw_w15r", "D_skw_w15c")
        num, den = {}, {}
        for c in ("D_skw_w15c", "D_skw_w15r"):
            nm, dn = defaultdict(float), defaultdict(float)
            for key, pol in R[c].items():
                b3 = pol.get("B3.t1s0")
                if claimed(b3) and b3["wrong_selected"] > b3["n"] - b3["k"] - b3["L1"]:
                    dn[key[0]] += 1
                    nm[key[0]] += 1 if b3.get("viol1") else 0
            num[c], den[c] = nm, dn
        r = boot.ratio_diff(num["D_skw_w15c"], den["D_skw_w15c"], num["D_skw_w15r"], den["D_skw_w15r"])
        res["b"] = {"viol_rate_conc_minus_random": r, "pass": r[1] is not None and r[1] > 0}
    H["H6.6"] = dict(res, supported=all(k in res for k in ("a_D_skw_w15r", "a_D_skw_w15c", "b"))
                     and all(v["pass"] for v in res.values()))
    return H


def misdescription_table(R: dict, F: dict) -> list:
    """Exploratory: how often candidate sets list the largest domain, for misdescribed
    and correctly described providers, in the network and in the placements."""
    rows = []
    for c in sorted(x for x in R if x.startswith("D_")):
        feats = list(F.get(c, {}).values())
        if feats and "wrong_big_listed" in feats[0]:
            m = R[c][next(iter(R[c]))]["B0"]["m"]
            wl = sum(f["wrong_big_listed"] for f in feats)
            w = sum(f["n_wrong"] for f in feats)
            al = sum(f["big_listed"] for f in feats)
            rows.append({"cond": c, "where": "network", "wrong_share_listing_big": wl / w if w else None,
                         "correct_share_listing_big": (al - wl) / (m * len(feats) - w) if feats else None})
        for p in ("B0", "B3.t1s0", "B3.t1s2", "B3.t1s4"):
            recs = [pol[p] for pol in R[c].values() if p in pol and pol[p].get("selected")
                    and (p == "B0" or claimed(pol[p]))]
            if not recs or "big_listed" not in recs[0]:
                continue
            w = sum(r["wrong_selected"] for r in recs)
            wl = sum(r["wrong_big_listed"] for r in recs)
            al = sum(r["big_listed"] for r in recs)
            n = sum(r["n"] for r in recs)
            rows.append({"cond": c, "where": p, "wrong_per_object": w / len(recs),
                         "wrong_share_listing_big": wl / w if w else None,
                         "correct_share_listing_big": (al - wl) / (n - w) if n > w else None})
    return rows


def acceptance_rows(R: dict) -> list:
    """B1, B2 and B3 with s = 0 in the conditions that run B1: share claimed, share of
    claimed placements whose true-domain loss exceeds n - k - s in some scenario of t
    domains (the promise is broken), and mean extra cost of the claimed placements."""
    rows = []
    for c in R:
        if not any("B1.t1s0" in pol for pol in R[c].values()):
            continue
        for p in ("B1.t1s0", "B2.t1s0", "B3.t1s0", "B1.t2s0", "B2.t2s0", "B3.t2s0"):
            recs = [pol[p] for pol in R[c].values() if p in pol]
            if not recs:
                continue
            cl = [r for r in recs if claimed(r)]
            t, s = int(p[4]), int(p[6])
            rows.append({"cond": c, "rule": p, "claimed": len(cl) / len(recs),
                         "broke": (sum(r[f"loss{t}"] > r["n"] - r["k"] - s for r in cl) / len(cl)) if cl else None,
                         "cost": float(np.mean([100 * (r["cost"] - r["cheap_n"]) / r["cheap_n"] for r in cl]))
                         if cl else None})
    return rows


# --------------------------------------------------------------- scale

def scale_table(directory: Path) -> list:
    R, _, meta, _ = load(directory)
    rows = []
    for cond, objs in R.items():
        c = meta[cond]
        by = defaultdict(list)
        for pol in objs.values():
            for name, rec in pol.items():
                by[name].append(rec)
        for name, recs in sorted(by.items()):
            t1 = np.array([r.get("time1") or 0.0 for r in recs])
            tot = np.array([(r.get("time1") or 0) + (r.get("time2") or 0) + (r.get("free_time") or 0)
                            for r in recs])
            st = defaultdict(int)
            for r in recs:
                st[r.get("status1")] += 1
            rows.append({"cond": cond, "m": c["m"], "G": c["G"], "policy": name, "solves": len(recs),
                         "median_s": float(np.median(t1)), "p95_s": float(np.percentile(t1, 95)),
                         "p99_s": float(np.percentile(t1, 99)), "max_s": float(t1.max()),
                         "max_total_s": float(tot.max()),
                         "optimal": st.get(0, 0), "time_limit": st.get(1, 0), "infeasible": st.get(2, 0),
                         "claimed": sum(claimed(r) for r in recs) / len(recs)})
    return rows


# ---------------------------------------------------------------- report

def write_report(out: Path, run_meta, K, H, cells, scale_rows, R, mis_rows=()):
    L = ["# Round 6: summary", "",
         f"Main run: git {run_meta.get('git_commit')}, tags {run_meta.get('git_tags')}, "
         f"seed base {run_meta.get('seed_base')}, elapsed {run_meta.get('elapsed_s')} s.", "",
         "## Correctness checks (all must be 0)", ""]
    for k, v in K.items():
        if k != "time_limit_records":
            L.append(f"- {k}: {v}")
    L.append(f"- records with a time-limit status (reported, not a failure): {K['time_limit_records']}")
    L += ["", "## Hypotheses", ""]
    for h, res in H.items():
        L.append(f"### {h}: {'supported' if res.get('supported') else 'not supported'}")
        L.append("")
        L.append("```")
        L.append(json.dumps({k: v for k, v in res.items() if k != "supported"}, indent=1, default=str))
        L.append("```")
        L.append("")
    L += ["## Price split by cell (s = 0; points of C0; 95% intervals over networks)", "",
          "| cond | t | pairs | π_prot | π_unc | Δ | Δ>0 | cov s0/s1/s2 | struct s0/s1/s2 | budget s0/s1/s2 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cells:
        cov = "/".join(fmt(r.get(f"cov_s{s}"), 3) for s in (0, 1, 2))
        stc = "/".join(str(r.get(f"structural_s{s}", "")) for s in (0, 1, 2))
        bud = "/".join(str(r.get(f"budget_s{s}", "")) for s in (0, 1, 2))
        L.append(f"| {r['cond']} | {r['t']} | {r['pairs']} | {ci((r['prot'], r['prot_lo'], r['prot_hi']))} | "
                 f"{ci((r['unc'], r['unc_lo'], r['unc_hi']))} | {ci((r['delta'], r['delta_lo'], r['delta_hi']))} | "
                 f"{fmt(r['delta_pos'], 3)} | {cov} | {stc} | {bud} |")
    L += ["", "## Pre-placement features and replacements (means)", "",
          "| cond | t | amb in cheapest set | exposure of cheapest set | L obs cheapest | L true cheapest | "
          "ambiguous kept by B3 | outside cheapest, B4 | outside cheapest, B3 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in cells:
        L.append(f"| {r['cond']} | {r['t']} | {fmt(r.get('amb_cheap'))} | {fmt(r.get('expor_cheap'))} | "
                 f"{fmt(r.get('Lobsr_cheap'))} | {fmt(r.get('Ltruer_cheap'))} | {fmt(r.get('amb_kept'))} | "
                 f"{fmt(r.get('outside_b4'))} | {fmt(r.get('outside_b3'))} |")
    acc = acceptance_rows(R)
    if acc:
        L += ["", "## Acceptance rules B1 and B2 against B3 (s = 0)", "",
              "A claimed placement breaks its promise when the true domains make it lose more than",
              "n - k - s fragments in some scenario of t domains (here s = 0, so it loses data).", "",
              "| cond | rule | claimed | broke the promise, among claimed | mean extra cost of claimed (points of C0) |",
              "|---|---|---|---|---|"]
        for a in acc:
            L.append(f"| {a['cond']} | {a['rule']} | {fmt(a['claimed'], 3)} | {fmt(a['broke'], 3)} | {fmt(a['cost'])} |")
    if mis_rows:
        L += ["", "## Misdescription: candidate sets that list the largest domain (exploratory)", "",
              "| cond | where | misdescribed per object | misdescribed listing the largest domain | "
              "correctly described listing it |", "|---|---|---|---|---|"]
        for r in mis_rows:
            L.append(f"| {r['cond']} | {r['where']} | {fmt(r.get('wrong_per_object'))} | "
                     f"{fmt(r.get('wrong_share_listing_big'), 3)} | {fmt(r.get('correct_share_listing_big'), 3)} |")
    if scale_rows:
        L += ["", "## Scale grid: cap solve time (s) and status", "",
              "| cond | m | G | policy | solves | median | p95 | p99 | max | max total | optimal | limit | infeasible |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in scale_rows:
            L.append(f"| {r['cond']} | {r['m']} | {r['G']} | {r['policy']} | {r['solves']} | "
                     f"{fmt(r['median_s'], 3)} | {fmt(r['p95_s'], 3)} | {fmt(r['p99_s'], 3)} | {fmt(r['max_s'], 3)} | "
                     f"{fmt(r['max_total_s'], 3)} | {r['optimal']} | {r['time_limit']} | {r['infeasible']} |")
    (out / "summary_round6.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True)
    ap.add_argument("--scale", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R, F, meta, run_meta = load(Path(args.main))
    nets_of = {c: sorted({k[0] for k in objs}) for c, objs in R.items()}
    K = checks(R, F)
    H = hypotheses(R, F, meta, nets_of)
    cells = cell_table(R, F, nets_of)
    with open(out / "cells_round6.csv", "w", newline="") as fh:
        keys = sorted({k for r in cells for k in r}, key=lambda k: (k not in ("cond", "t"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(cells)
    scale_rows = scale_table(Path(args.scale)) if args.scale else []
    if scale_rows:
        with open(out / "scale_round6.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(scale_rows[0]))
            w.writeheader()
            w.writerows(scale_rows)
    mis_rows = misdescription_table(R, F)
    (out / "criteria_round6.json").write_text(json.dumps({"checks": K, "hypotheses": H}, indent=1, default=str))
    write_report(out, run_meta, K, H, cells, scale_rows, R, mis_rows)
    bad = {k: v for k, v in K.items() if v and k != "time_limit_records"}
    print(f"checks failing: {bad or 'none'}; "
          + "; ".join(f"{h} {'supported' if r.get('supported') else 'not supported'}" for h, r in H.items()))


if __name__ == "__main__":
    main()
