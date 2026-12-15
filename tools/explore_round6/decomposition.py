"""Round 6, exploratory: headroom decomposition of the cheapest set, paired-sample
checks for the prices, and a cost lower bound from forced replacements.

1. Decomposition. With h = n - k - s - n t / G > 0 (G divides n t), the worst-case count
   of a set S splits into L_t(S) = n t / G + E_t(S) + K_t(S), where
       E_t(S) = sum_i (phi_t(d_i) - t / G)        excess exposure of the candidate sets
       K_t(S) = L_t(S) - sum_i phi_t(d_i)          gap between the worst case and the mean
   and S is certified iff rho(S) = (E + K) / h <= 1. For the cheapest set S0 the script
   uses the object features of the run, which average 32 cheapest sets drawn with ties at
   the threshold cost broken uniformly at random: lambda = E / h, kappa = K / h,
   rho = lambda + kappa, and rho_true = (L_t^true(S0) - n t / G) / h under the true domains.
   Cell means are taken over the objects that both B3(t,0) and B4(t,0) certify, the
   objects on which pi_unc is defined. Correlations between cells use the conditions
   with standard costs and h > 0.
2. Paired samples. For the conditions of group A, pi_prot on the paired objects against
   pi_prot on every object B4 certifies, and the prices on the objects that are paired at
   every ambiguity level of a series (common feasible set), with network bootstrap.
3. Replacement cost. q3 = max(0, L_t(S0) - (p - s)) and q4 = max(0, L_t^true(S0) - (p - s)),
   with L of the most favourable of the 32 cheapest sets. Every placement that meets the
   target costs at least C0 + sum_{j <= q} (u_j - v_j), u ascending costs outside S0 and
   v descending costs inside S0 (the same multisets for every cheapest set).

    python tools/explore_round6/decomposition.py results/dot6/main [cells.csv]

The optional second argument writes the cell table of part 1 as CSV.
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from analyze_round6 import Boot, claimed, load  # noqa: E402
from run_sim import DIST_CODE, SEED_BASE  # noqa: E402
from ecp.generator import make_network  # noqa: E402

LEVELS_U = ("00", "25u", "37u", "50u", "75u")
LEVELS_D = ("00", "25d", "50d")


def standard(cond: str) -> bool:
    return not cond.startswith("D_") and "bigcheap" not in cond and "cheapamb" not in cond


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)  # noqa: E731
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(rank(a), rank(b))[0, 1])


def paired(R, cond, t):
    """{key: (C0, C3, C4)} for objects that B3(t,0) and B4(t,0) both certify."""
    out = {}
    for key, pol in R[cond].items():
        b3, b4 = pol.get(f"B3.t{t}s0"), pol.get(f"B4.t{t}s0")
        if claimed(b3) and claimed(b4):
            out[key] = (float(b3["cheap_n"]), float(b3["cost"]), float(b4["cost"]))
    return out


def decomposition(R, F, meta):
    print("== 1. decomposition of the cheapest set (means over paired objects)")
    print(f"{'cell':18s} {'h':>3s} {'pairs':>5s} {'lambda':>6s} {'kappa':>6s} {'rho':>6s} {'rho_tr':>6s} "
          f"{'pi_unc':>7s} {'pi_prot':>7s} {'rho_min>1':>9s} {'& unc=0':>7s} {'& C3=C0':>7s}")
    cells, zero_rule = [], [0, 0]
    for cond in sorted(F):
        if cond.startswith("D_"):
            continue
        c = meta[cond]
        n, k, G = int(c["n"]), int(c["k"]), int(c["G"])
        for t in (1, 2):
            if (n * t) % G:
                continue
            h = (n - k) - n * t // G
            P = paired(R, cond, t)
            if h <= 0:
                print(f"{cond:18s} t={t} h=0: lambda and rho undefined, see the zero-headroom check")
                continue
            rows = []
            for key, (c0, c3, c4) in P.items():
                o = F[cond][key]
                e = o[f"expo{t}_cheap"] - n * t / G
                kk = o[f"Lobs{t}_cheap"] - o[f"expo{t}_cheap"]
                rmin = (o[f"Lobs{t}_cheap_min"] - n * t / G) / h
                rows.append((key[0], e / h, kk / h, (e + kk) / h, (o[f"Ltrue{t}_cheap"] - n * t / G) / h,
                             100 * (c3 - c4) / c0, 100 * (c4 - c0) / c0, rmin, c3 - c0))
                if rmin <= 1 + 1e-9:   # a sampled cheapest set is certified: no price at all
                    zero_rule[0] += 1
                    zero_rule[1] += int(abs(c3 - c0) < 1e-9 and abs(c4 - c0) < 1e-9)
            A = np.array([r[1:] for r in rows])
            over = A[:, 6] > 1 + 1e-9
            cell = {"cond": cond, "t": t, "h": h, "pairs": len(rows), "lam": A[:, 0].mean(),
                    "kap": A[:, 1].mean(), "rho": A[:, 2].mean(), "rho_true": A[:, 3].mean(),
                    "unc": A[:, 4].mean(), "prot": A[:, 5].mean(), "over": over.mean(),
                    "over_unc0": (over & (np.abs(A[:, 4]) < 1e-9)).sum() / max(over.sum(), 1),
                    "over_c30": (over & (np.abs(A[:, 7]) < 1e-9)).sum() / max(over.sum(), 1)}
            cells.append(cell)
            print(f"{cond:18s} t={t} {h:3d} {len(rows):5d} {cell['lam']:6.2f} {cell['kap']:6.2f} {cell['rho']:6.2f} "
                  f"{cell['rho_true']:6.2f} {cell['unc']:7.2f} {cell['prot']:7.2f} {cell['over']:9.3f} "
                  f"{cell['over_unc0']:7.3f} {cell['over_c30']:7.3f}")
    print(f"objects whose most favourable cheapest set has rho <= 1: {zero_rule[0]}, "
          f"of which with C3 = C4 = C0: {zero_rule[1]}")
    std = [c for c in cells if standard(c["cond"])]
    lam, rho, unc = [c["lam"] for c in std], [c["rho"] for c in std], [c["unc"] for c in std]
    gap = [c["rho"] - c["rho_true"] for c in std]
    for label, x in (("lambda", lam), ("rho", rho), ("rho - rho_true", gap)):
        p, s = corr(x, unc)
        print(f"{len(std)} cells with standard costs and h > 0, pi_unc against {label}: Pearson {p:.3f}, Spearman {s:.3f}")
    tot = [c["unc"] + c["prot"] for c in std]
    p, s = corr(rho, tot)
    print(f"{len(std)} cells, pi_prot + pi_unc against rho: Pearson {p:.3f}, Spearman {s:.3f}")
    worst = max(std, key=lambda c: c["over_c30"])
    print(f"largest share, among objects whose sampled cheapest sets all have rho > 1, of objects still "
          f"certified at cost C0: {worst['over_c30']:.3f} ({worst['cond']}, t={worst['t']})")
    by = {(c["cond"], c["t"]): c for c in std}
    match = [(by[(f"A_{nt}_{lv}u", t)], by[(f"A_{nt}_{lv}d", t)]) for nt in ("bal", "skw")
             for lv in ("25", "50") for t in (1, 2)]
    print(f"matched exposure (uniform against dominant-domain distractors, same lambda): "
          f"{len(match)} pairs of cells, rho higher with dominant distractors in "
          f"{sum(d['rho'] > u['rho'] for u, d in match)}, pi_unc higher in {sum(d['unc'] > u['unc'] for u, d in match)}")
    kap_major = [c for c in std if c["kap"] > c["lam"]]
    print(f"cells where kappa exceeds lambda: {len(kap_major)} of {len(std)}; "
          f"among cells with ambiguity, uniform distractors: "
          f"{sum(1 for c in kap_major if c['cond'].endswith('u') and '_bal_' in c['cond'])} balanced, "
          f"{sum(1 for c in kap_major if c['cond'].endswith('u') and '_skw_' in c['cond'])} skewed; "
          f"dominant-domain distractors: {sum(1 for c in kap_major if c['cond'].endswith('d'))}")
    for c in std:
        if c["cond"] in ("A_bal_50u", "A_bal_50d", "A_skw_50u", "A_skw_50d", "A_bal_00", "A_skw_00"):
            print(f"  {c['cond']} t={c['t']}: lambda {c['lam']:.2f} kappa {c['kap']:.2f} rho {c['rho']:.2f} "
                  f"rho_true {c['rho_true']:.2f} pi_unc {c['unc']:.2f}")
    return cells


def paired_samples(R, nets_of):
    print("== 2. paired samples")
    worst = (0.0, None)
    for nt in ("bal", "skw"):
        for lv in LEVELS_U[1:] + LEVELS_D[1:]:
            cond = f"A_{nt}_{lv}"
            for t in (1, 2):
                P = paired(R, cond, t)
                allp = [(key[0], 100 * (rec[f"B4.t{t}s0"]["cost"] - rec[f"B4.t{t}s0"]["cheap_n"])
                         / rec[f"B4.t{t}s0"]["cheap_n"]) for key, rec in R[cond].items() if claimed(rec.get(f"B4.t{t}s0"))]
                pp = [(key[0], 100 * (c4 - c0) / c0) for key, (c0, c3, c4) in P.items()]
                d = np.mean([v for _, v in pp]) - np.mean([v for _, v in allp])
                if abs(d) > abs(worst[0]):
                    worst = (d, (cond, t, len(pp), len(allp)))
    print(f"largest gap between pi_prot on paired objects and on all objects B4 certifies: "
          f"{worst[0]:+.2f} points ({worst[1][0]}, t={worst[1][1]}, {worst[1][2]} of {worst[1][3]} objects)")
    for nt in ("bal", "skw"):
        for series in (LEVELS_U, LEVELS_D):
            for t in (1, 2):
                Ps = {lv: paired(R, f"A_{nt}_{lv}", t) for lv in series}
                common = set.intersection(*(set(P) for P in Ps.values()))
                boot = Boot(nets_of[f"A_{nt}_{series[0]}"])
                parts = []
                for lv in series:
                    P = Ps[lv]
                    unc = boot.mean((k[0], 100 * (P[k][1] - P[k][2]) / P[k][0]) for k in common)
                    prot = boot.mean((k[0], 100 * (P[k][2] - P[k][0]) / P[k][0]) for k in common)
                    dl = boot.mean((k[0], 100 * ((P[k][1] - P[k][2]) - (P[k][2] - P[k][0])) / P[k][0]) for k in common)
                    parts.append(f"{lv}: unc {unc[0]:.2f} prot {prot[0]:.2f} delta {dl[0]:.2f} [{dl[1]:.2f}, {dl[2]:.2f}]")
                print(f"common feasible set {nt} t={t} {series[-1][-1]} ({len(common)} objects): " + "; ".join(parts))


def network_costs(meta, cond, nets):
    c = meta[cond]
    m, G = int(c["m"]), int(c["G"])
    out = {}
    for net_idx in nets:
        rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE["r6"], net_idx, m, G, DIST_CODE[c["dist"]]]))
        out[net_idx] = make_network(rng, m, G, c["dist"], cost_model=c.get("cost_model", "uniform")).cost
    return out


def replacement_bound(R, F, meta, nets_of):
    print("== 3. cost lower bound from forced replacements (standard costs, s = 0)")
    stats = {3: defaultdict(float), 4: defaultdict(float)}
    for cond in sorted(F):
        if not standard(cond):
            continue
        c = meta[cond]
        n, k = int(c["n"]), int(c["k"])
        costs = network_costs(meta, cond, nets_of[cond])
        for t in (1, 2):
            for key, (c0, c3, c4) in paired(R, cond, t).items():
                o = F[cond][key]
                cs = np.sort(costs[key[0]])
                j = min(n, len(cs) - n)
                gain = cs[n:n + j] - cs[:n][::-1][:j]     # u_j - v_j, j = 1..min(n, m - n)
                for which, L, actual in ((3, o[f"Lobs{t}_cheap_min"], c3 - c0), (4, o[f"Ltrue{t}_cheap_min"], c4 - c0)):
                    q = max(0, int(L) - (n - k))
                    lb = float(gain[:q].sum())
                    st = stats[which]
                    st["objects"] += 1
                    st["q_pos"] += q > 0
                    st["lb_zero_q_pos"] += q > 0 and lb == 0
                    st["violations"] += lb > actual + 1e-9
                    st["lb"] += lb
                    st["actual"] += actual
    for which, name in ((4, "oracle B4"), (3, "robust B3")):
        st = stats[which]
        print(f"{name}: {int(st['objects'])} paired objects, q > 0 for {int(st['q_pos'])}, "
              f"bound zero despite q > 0 for {int(st['lb_zero_q_pos'])}, bound above the actual cost "
              f"for {int(st['violations'])}; bound recovers {100 * st['lb'] / st['actual']:.1f}% of the extra cost")


def main(results: str, out: str = None) -> None:
    R, F, meta, _ = load(Path(results))
    nets_of = {c: sorted({k[0] for k in objs}) for c, objs in R.items()}
    cells = decomposition(R, F, meta)
    if out:
        keys = ["cond", "t", "h", "pairs", "lam", "kap", "rho", "rho_true", "unc", "prot", "over", "over_unc0", "over_c30"]
        with open(out, "w") as fh:
            fh.write(",".join(keys) + "\n")
            for c in cells:
                fh.write(",".join(str(c[k]) for k in keys) + "\n")
    paired_samples(R, nets_of)
    replacement_bound(R, F, meta, nets_of)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
