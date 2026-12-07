#!/usr/bin/env python3
"""Paper analysis of a round-2 test run; no new simulation.

Usage: python scripts/analyze_paper.py <round-2 run dir> --out <dir>

Writes into --out:
  metrics.csv         per condition, rule, r and s: requested objects; certified,
                      rejected (proven infeasible) and unresolved counts; coverage;
                      violation rate among certified objects; correct-protection
                      coverage; loss in the fallback group; loss of the deployed
                      policy with fallback; share of failing r-domain combinations;
                      extra cost of the certified, fallback and whole groups
  cost_split.csv      worst-case rule (C3) against the oracle (C4) and the n
                      cheapest providers (C0), per object, on the objects where
                      both rules are certified with an optimal solve, s = 0, for
                      conditions whose candidate sets contain the true domain:
                      protection part (C4 - C0)/C0 and uncertainty part (C3 - C4)/C0
  h3_sensitivity.csv  the pre-registered H3 cells judged at 10% and at 12%
  solver_time.csv     solve time of the cheapest-certified rules
  tables.tex          LaTeX tables (booktabs)
  fig2_coverage, fig3_cost_split, fig4_margin, fig5_margin_rules (.pdf and .png)
  summary.md          the main numbers in readable form

Notation: r failed domains, s spare fragments, p = n - k. Rates are over objects,
but the independent unit is the network: every 95% interval resamples networks
with all their objects and rules (2000 resamples, seed 12345). Intervals are per
comparison, without multiplicity adjustment. fig5 is exploratory.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BOOT = 2000
SEED = 12345
EPS = 1e-9
TRUTH_GROUPS = ("E1", "E2", "E4")

# colours from the validated reference palette (categorical slots 1, 2, 3, 4 and red)
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#d0d0d0"


# labels

def label(cond: str) -> str:
    """Readable name of a condition id such as E2_skw_a50 or E3_skw_w15c."""
    m = re.match(r"E(\d)_(\w+?)(?:_(\w+))?$", cond)
    if not m:
        return cond
    group, a, b = m.groups()
    dist = {"bal": "balanced", "skw": "skewed"}
    if group == "1":
        return f"{dist.get(a, a)}, exact"
    if group == "4":
        variant = {"m128": "m = 128", "G16": "16 domains", "rs32": "RS(32,20)", "b80": "budget 0.8B"}.get(a, a)
        return f"skewed 50%, {variant}"
    code = b or ""
    if code.startswith("a"):
        info = f"{code[1:]}% ambiguous"
    elif code.startswith("u"):
        info = f"{code[1:]}% unknown"
    elif code.startswith("w"):
        info = f"{int(code[1:3])}% wrong, " + ("random" if code.endswith("r") else "concentrated")
    else:
        info = code
    return f"{dist.get(a, a)}, {info}"


def short(cond: str) -> str:
    """Compact two-line label for figure axes."""
    m = re.match(r"E(\d)_(\w+?)(?:_(\w+))?$", cond)
    if not m:
        return cond
    group, a, b = m.groups()
    dist = {"bal": "bal.", "skw": "skw."}.get(a, a)
    if group == "1":
        return f"{dist}\nexact"
    if group == "4":
        return "skw. 50%\n" + {"m128": "m=128", "G16": "16 dom.", "rs32": "RS(32,20)", "b80": "0.8B"}.get(a, a)
    code = b or ""
    if code.startswith("a"):
        return f"{dist}\n{code[1:]}% amb."
    if code.startswith("u"):
        return f"{dist}\n{code[1:]}% unk."
    if code.startswith("w"):
        return f"{dist} {int(code[1:3])}%\n" + ("rand." if code.endswith("r") else "conc.")
    return cond


def rule_of(policy: str):
    """('B3', r, s) for a cheapest-certified rule name such as B3.t1s2."""
    m = re.match(r"(B[1-4])\.t([12])s(\d+)$", policy)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


# loading

def load_condition(path: Path) -> dict:
    """Per-policy arrays for the cheapest-certified rules of one condition file."""
    cols = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("mode") != "cap":
                continue
            r = int(rec["t"])
            c = cols[rec["policy"]]
            c["net"].append(rec["net"])
            c["session"].append(rec["session"])
            c["selected"].append(bool(rec["selected"]) and bool(rec["valid"]))
            c["claimed"].append(bool(rec["claimed"]))
            c["status1"].append(-1 if rec["status1"] is None else int(rec["status1"]))
            c["cost"].append(float(rec["cost"]))
            c["c0"].append(float(rec["cheap_n"]))
            c["fail"].append(bool(rec[f"any_fail{r}"]))
            c["combo"].append(float(rec[f"frac_fail{r}"]))
            c["ms"].append(1e3 * (float(rec.get("time1") or 0) + float(rec.get("time2") or 0)))
            c["m"].append(int(rec["m"]))
            c["group"].append(rec.get("group", ""))
    return {p: {k: np.asarray(v) for k, v in c.items()} for p, c in cols.items()}


# statistics

class NetBoot:
    """Network-cluster bootstrap of ratios of sums."""

    def __init__(self, nets: np.ndarray, rng: np.random.Generator):
        self.ids = np.unique(nets)
        self.pos = np.searchsorted(self.ids, nets)
        self.idx = rng.integers(0, len(self.ids), size=(BOOT, len(self.ids)))

    def per_net(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.pos, weights=values.astype(float), minlength=len(self.ids))

    def ratio(self, num: np.ndarray, den: np.ndarray):
        """Estimate and 95% interval of sum(num) / sum(den)."""
        n_tot, d_tot = num.sum(), den.sum()
        if d_tot == 0:
            return float("nan"), float("nan"), float("nan")
        pn, pd = self.per_net(num), self.per_net(den)
        bn, bd = pn[self.idx].sum(axis=1), pd[self.idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = bn / bd
        b = b[np.isfinite(b)]
        lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (float("nan"), float("nan")))
        return float(n_tot / d_tot), float(lo), float(hi)


def metrics_for(arr: dict, boot: NetBoot) -> dict:
    n = len(arr["net"])
    sel = arr["selected"]
    cert = arr["claimed"] & sel
    rejected = ~cert & (arr["status1"] == 2)
    unresolved = ~cert & ~rejected
    fail = arr["fail"] & sel
    fb = sel & ~cert
    rel = np.where(arr["c0"] > 0, arr["cost"] / np.where(arr["c0"] > 0, arr["c0"], 1) - 1, np.nan)
    one = np.ones(n)
    out = {"requested": n, "certified": int(cert.sum()), "rejected": int(rejected.sum()),
           "unresolved": int(unresolved.sum()), "not_stored": int((~sel).sum())}
    for name, num, den in (("coverage", cert, one), ("violation", cert & fail, cert),
                           ("correct", cert & ~fail, one), ("fallback_loss", fb & fail, fb),
                           ("deploy_loss", fail, sel)):
        est, lo, hi = boot.ratio(num.astype(float), den.astype(float))
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = est, lo, hi
    est, lo, hi = boot.ratio(np.where(sel, arr["combo"], 0.0), sel.astype(float))
    out["combo_fail"], out["combo_fail_lo"], out["combo_fail_hi"] = est, lo, hi
    for name, mask in (("cost_cert", cert), ("cost_fallback", fb), ("cost_all", sel)):
        est, lo, hi = boot.ratio(np.where(mask, rel, 0.0), mask.astype(float))
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = est, lo, hi
    return out


def cost_split(b3: dict, b4: dict, rng: np.random.Generator) -> dict:
    """Per-object decomposition of the worst-case rule's extra cost against the oracle."""
    key3 = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(b3["net"], b3["session"]))}
    key4 = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(b4["net"], b4["session"]))}
    nets, prot, unc, tot = [], [], [], []
    nest_violations = 0
    for key in sorted(set(key3) & set(key4)):
        i, j = key3[key], key4[key]
        ok = (b3["claimed"][i] and b3["selected"][i] and b3["status1"][i] == 0
              and b4["claimed"][j] and b4["selected"][j] and b4["status1"][j] == 0)
        if not ok:
            continue
        c0, c3, c4 = b3["c0"][i], b3["cost"][i], b4["cost"][j]
        if not (c0 - EPS <= c4 <= c3 + EPS):
            nest_violations += 1
        nets.append(key[0])
        prot.append((c4 - c0) / c0)
        unc.append((c3 - c4) / c0)
        tot.append((c3 - c0) / c0)
    out = {"requested": len(key3), "paired": len(nets), "nest_violations": nest_violations}
    if not nets:
        return out
    boot = NetBoot(np.asarray(nets), rng)
    ones = np.ones(len(nets))
    for name, vals in (("protection", prot), ("uncertainty", unc), ("total", tot)):
        est, lo, hi = boot.ratio(np.asarray(vals), ones)
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = est, lo, hi
    return out


# output helpers

def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def pct(x, digits=1) -> str:
    return "--" if x is None or x != x else f"{100 * x:.{digits}f}"


def ci(row, name, digits=1) -> str:
    lo, hi = row.get(f"{name}_lo"), row.get(f"{name}_hi")
    if lo is None or lo != lo:
        return pct(row.get(name), digits)
    return f"{pct(row[name], digits)} [{pct(lo, digits)}, {pct(hi, digits)}]"


def tex_escape(text: str) -> str:
    return text.replace("%", r"\%").replace("_", r"\_")


def tex_label(cond: str) -> str:
    return tex_escape(short(cond).replace("\n", " "))


def tex_cell(cell: str) -> str:
    """'E2_skw_a50, B1.t1s0' -> 'skw. 50% amb., B1 (1,0)' for the pre-registration table."""
    parts = [x.strip() for x in cell.split(",")]
    if len(parts) == 2 and rule_of(parts[1]):
        rule, r, s_ = rule_of(parts[1])
        return f"{tex_label(parts[0])}, {rule} ({r},{s_})"
    return tex_escape(cell)


def tex_ci(row, name) -> str:
    lo, hi = row.get(f"{name}_lo"), row.get(f"{name}_hi")
    if lo is None or lo != lo:
        return pct(row.get(name))
    return f"{pct(row[name])}\\,[{pct(lo)},\\,{pct(hi)}]"


# figures

def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=2.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")


def fig_coverage(metrics: dict, conds: list, out: Path, plt) -> None:
    """Share of requested objects: certified and protected, certified but violated, not certified."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    rules = ("B1", "B2", "B3")
    for ax, r in zip(axes, (1, 2)):
        style(ax)
        xs, labels = [], []
        for ci_, cond in enumerate(conds):
            for ri, rule in enumerate(rules):
                m = metrics.get((cond, rule, r, 0))
                if m is None:
                    continue
                x = ci_ * 4 + ri
                held, viol = 100 * m["correct"], 100 * (m["coverage"] - m["correct"])
                rest = 100 - held - viol
                ax.bar(x, held, width=0.8, color=BLUE, edgecolor="white", linewidth=0.8)
                ax.bar(x, viol, bottom=held, width=0.8, color=RED, hatch="////",
                       edgecolor="white", linewidth=0.8)
                ax.bar(x, rest, bottom=held + viol, width=0.8, color=NEUTRAL,
                       edgecolor="white", linewidth=0.8)
                ax.text(x, -2.5, rule[1], ha="center", va="top", fontsize=5.5, color=INK2)
            xs.append(ci_ * 4 + 1)
            labels.append(short(cond))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=6.3, color=INK)
        ax.tick_params(axis="x", length=0, pad=9)
        ax.set_ylim(0, 100)
        ax.set_title(f"r = {r}, s = 0", fontsize=8, color=INK)
    axes[0].set_ylabel("requested objects (%)", fontsize=7.5, color=INK)
    fig.text(0.5, -0.04, "bars in each group: rules B1, B2, B3 (digit under the bar)", ha="center",
             fontsize=6, color=INK2)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=BLUE, label="certified, protected"),
               Patch(facecolor=RED, hatch="////", edgecolor="white", label="certified, violated"),
               Patch(facecolor=NEUTRAL, label="not certified (fallback)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out, "fig2_coverage")
    plt.close(fig)


def fig_cost_split(splits: dict, conds: list, out: Path, plt) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.9))
    for ax, r in zip(axes, (1, 2)):
        style(ax)
        xs, labels = [], []
        for i, cond in enumerate(conds):
            sp = splits.get((cond, r))
            if not sp or "protection" not in sp:
                continue
            for off, part, colour in ((-0.21, "protection", BLUE), (0.21, "uncertainty", ORANGE)):
                v = 100 * sp[part]
                err = [[v - 100 * sp[f"{part}_lo"]], [100 * sp[f"{part}_hi"] - v]]
                ax.bar(i + off, v, width=0.38, color=colour, edgecolor="white", linewidth=0.8)
                ax.errorbar(i + off, v, yerr=err, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
            if sp["paired"] < sp["requested"]:
                top = 100 * max(sp["protection_hi"], sp["uncertainty_hi"])
                ax.text(i, top * 1.04, f"n={sp['paired']}", ha="center", va="bottom", fontsize=5.5, color=INK2)
            xs.append(i)
            labels.append(short(cond))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=6.2, color=INK)
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"r = {r}, s = 0", fontsize=8, color=INK)
        ax.set_ylabel("extra cost (points of $C_0$)", fontsize=7, color=INK)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=BLUE, label="protection: $C_4 - C_0$"),
                        Patch(facecolor=ORANGE, label="uncertainty: $C_3 - C_4$")],
               loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, out, "fig3_cost_split")
    plt.close(fig)


def fig_margin(metrics: dict, conds: list, reference: str, out: Path, plt) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    colours = (BLUE, ORANGE, AQUA, YELLOW)
    markers = ("o", "s", "^", "D")
    panels = (("violation", "violated among certified (%)"), ("coverage", "coverage (%)"),
              ("cost_cert", "extra cost, certified (%)"))
    for ax, (key, title) in zip(axes, panels):
        style(ax)
        series = [(reference, "#9c9c9c", "x", "--")] + [(c, col, mk, "-") for c, col, mk in zip(conds, colours, markers)]
        for cond, colour, marker, ls in series:
            ss = [s for s in range(5) if (cond, "B3", 1, s) in metrics]
            ys = [100 * metrics[(cond, "B3", 1, s)][key] for s in ss]
            ax.plot(ss, ys, color=colour, marker=marker, markersize=4, linewidth=1.4, linestyle=ls,
                    label=label(cond))
        ax.set_xticks(range(5))
        ax.set_xlabel("spare fragments s", fontsize=7, color=INK)
        ax.set_title(title, fontsize=7.5, color=INK)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, out, "fig4_margin")
    plt.close(fig)


def fig_margin_rules(metrics: dict, conds: list, out: Path, plt) -> None:
    """Exploratory: extra cost against violation for B1, B2, B3 as s grows (r = 1)."""
    fig, axes = plt.subplots(1, len(conds), figsize=(3.5 * len(conds), 2.4), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        style(ax)
        for rule, colour, marker in (("B1", BLUE, "o"), ("B2", ORANGE, "s"), ("B3", AQUA, "^")):
            pts = [(s, metrics[(cond, rule, 1, s)]) for s in range(5) if (cond, rule, 1, s) in metrics]
            pts = [(s, m) for s, m in pts if m["certified"] > 0]
            xs = [100 * m["cost_cert"] for _, m in pts]
            ys = [100 * m["violation"] for _, m in pts]
            ax.plot(xs, ys, color=colour, marker=marker, markersize=4, linewidth=1.4, label=rule)
            offset = {"B1": (4, 2), "B2": (6, -2), "B3": (0, 5)}[rule]
            for (s, _), x, y in zip(pts, xs, ys):
                if rule == "B2" and s in (0, 1):
                    continue
                ax.annotate(f"{s}", (x, y), textcoords="offset points", xytext=offset, fontsize=5.5,
                            color=INK2, ha="center" if rule == "B3" else "left")
        ax.set_xlabel("extra cost of certified objects (% of $C_0$)", fontsize=7, color=INK)
        ax.set_ylabel("violated among certified (%)", fontsize=7, color=INK)
        ax.set_title(label(cond) + " (exploratory; numbers are s)", fontsize=7.5, color=INK)
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig5_margin_rules")
    plt.close(fig)


# main

FIG2_CONDS = ["E2_bal_a50", "E2_skw_a25", "E2_skw_a50", "E2_skw_u10", "E4_m128", "E4_rs32"]
FIG3_CONDS = ["E2_bal_a25", "E2_bal_a50", "E2_bal_u10", "E2_skw_a25", "E2_skw_a50", "E2_skw_u10",
              "E4_m128", "E4_G16", "E4_rs32"]
FIG4_CONDS = ["E3_skw_w05r", "E3_skw_w05c", "E3_skw_w15r", "E3_skw_w15c"]
FIG4_REF = "E2_skw_a25"
FIG5_CONDS = ["E2_skw_a50", "E4_m128"]
TABLE_CELLS = [("E2_skw_a50", "B1", 1, 0), ("E2_skw_a50", "B2", 1, 0), ("E2_skw_a50", "B3", 1, 0),
               ("E2_skw_a50", "B3", 1, 4), ("E2_skw_a50", "B3", 2, 0), ("E2_skw_a50", "B3", 2, 1),
               ("E2_skw_a50", "B3", 2, 2), ("E4_rs32", "B3", 2, 0), ("E4_rs32", "B3", 2, 1),
               ("E3_skw_w15r", "B3", 1, 0), ("E3_skw_w15r", "B3", 1, 2), ("E3_skw_w15r", "B3", 1, 4),
               ("E3_skw_w15c", "B3", 1, 0), ("E3_skw_w15c", "B3", 1, 2), ("E3_skw_w15c", "B3", 1, 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="round-2 run directory (for example results/dot2/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(run.glob("*.jsonl.gz"))
    if not files:
        sys.exit(f"no *.jsonl.gz in {run}")
    rng = np.random.default_rng(SEED)

    metrics, splits, groups, solve = {}, {}, {}, defaultdict(list)
    for f in files:
        data = load_condition(f)
        if not data:
            continue
        cond = f.name[:-len(".jsonl.gz")]
        nets = next(iter(data.values()))["net"]
        boot = NetBoot(nets, rng)
        for policy, arr in data.items():
            rule = rule_of(policy)
            if rule is None:
                continue
            metrics[(cond,) + rule] = metrics_for(arr, NetBoot(arr["net"], rng)) if not np.array_equal(arr["net"], nets) else metrics_for(arr, boot)
            groups[cond] = str(arr["group"][0]) if len(arr["group"]) else ""
            for m, ms in zip(arr["m"], arr["ms"]):
                solve[(int(m), rule[1])].append(ms)
        if groups.get(cond) in TRUTH_GROUPS:
            for r in (1, 2):
                b3, b4 = data.get(f"B3.t{r}s0"), data.get(f"B4.t{r}s0")
                if b3 is not None and b4 is not None:
                    splits[(cond, r)] = cost_split(b3, b4, rng)
        print(f"{cond}: {len(data)} rules", file=sys.stderr, flush=True)

    rows = []
    for (cond, rule, r, s), m in sorted(metrics.items()):
        rows.append({"cond": cond, "label": label(cond), "rule": rule, "r": r, "s": s, **m})
    write_csv(out / "metrics.csv", rows)
    rows = [{"cond": c, "label": label(c), "r": r, **sp} for (c, r), sp in sorted(splits.items())]
    write_csv(out / "cost_split.csv", rows)
    rows = []
    for (m, r), v in sorted(solve.items()):
        a = np.asarray(v)
        rows.append({"m": m, "r": r, "solves": len(a), "median_ms": float(np.median(a)),
                     "mean_ms": float(a.mean()), "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())})
    write_csv(out / "solver_time.csv", rows)
    solver_rows = rows

    h3 = []
    score = run / "score.json"
    if score.exists():
        for row in json.loads(score.read_text())["rows"]:
            if row["id"] == "H3":
                upper = row["ci"][1]
                h3.append({"cell": row["cell"], "estimate": row["estimate"], "lower": row["ci"][0],
                           "upper": upper, "pass_at_12": upper <= 0.12, "pass_at_10": upper <= 0.10})
        write_csv(out / "h3_sensitivity.csv", h3)

    # LaTeX tables
    tex = ["% generated by scripts/analyze_paper.py; do not edit by hand", ""]
    tex += [r"\begin{table}[t]", r"\centering", r"\caption{Extra cost of the worst-case rule split on the same objects:"
            r" protection $(C_4-C_0)/C_0$ and uncertainty $(C_3-C_4)/C_0$, in percentage points, $s=0$,"
            r" 95\% network-bootstrap intervals.}", r"\label{tab:costsplit}", r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lcrll}", r"\toprule", r"Condition & $r$ & $n$ & Protection & Uncertainty \\", r"\midrule"]
    for cond in FIG3_CONDS + ["E4_b80"]:
        for r in (1, 2):
            sp = splits.get((cond, r))
            if not sp or "protection" not in sp:
                continue
            tex.append(f"{tex_label(cond)} & {r} & {sp['paired']} & {tex_ci(sp, 'protection')} & "
                       f"{tex_ci(sp, 'uncertainty')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex += [r"\begin{table*}[t]", r"\centering", r"\caption{Certificate coverage, violation among certified objects,"
            r" and the deployed policy with fallback (rates in \%; cost in \% of $C_0$).}", r"\label{tab:coverage}",
            r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccccccc}", r"\toprule",
            r"Condition & Rule & $(r,s)$ & Coverage & Violated & Correct & Fallback loss & Deployed loss & "
            r"Cost cert./fallback \\", r"\midrule"]
    for cond, rule, r, s in TABLE_CELLS:
        m = metrics.get((cond, rule, r, s))
        if m is None:
            continue
        tex.append(f"{tex_label(cond)} & {rule} & ({r},{s}) & {pct(m['coverage'])} & {pct(m['violation'])} & "
                   f"{pct(m['correct'])} & {pct(m['fallback_loss'])} & {pct(m['deploy_loss'])} & "
                   f"{pct(m['cost_cert'])} / {pct(m['cost_fallback'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    if score.exists():
        rows_ = json.loads(score.read_text())["rows"]
        tex += [r"\begin{table*}[t]", r"\centering", r"\caption{Pre-registered criteria on the test seeds (\%)."
                r" H3 is also judged at the original 10\% threshold.}", r"\label{tab:prereg}", r"\footnotesize",
                r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular}{llll}", r"\toprule", r"Crit. & Cell & Estimate [95\% CI] & Pass \\", r"\midrule"]
        for row in rows_:
            est = row["estimate"]
            if "ci" in row:
                val = f"{100 * est:.1f}\\,[{100 * row['ci'][0]:.1f},\\,{100 * row['ci'][1]:.1f}]"
            else:
                val = str(est)
            verdict = "yes" if row["pass"] else "no"
            if row["id"] == "H3":
                verdict += "; 10\\%: " + ("yes" if row["ci"][1] <= 0.10 else "no")
            tex.append(f"{row['id']} & {tex_cell(row['cell'])} & {val} & {verdict} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (out / "tables.tex").write_text("\n".join(tex))

    # summary
    lines = ["# Paper analysis of the round-2 test run", "",
             f"Run: {run}. Rates over objects; 95% intervals resample networks ({BOOT} resamples, seed {SEED}).", "",
             "## Cost split on the same objects (s = 0)", "",
             "| condition | r | paired / requested | nesting violations | protection (pp) | uncertainty (pp) |",
             "|---|---|---|---|---|---|"]
    for (cond, r), sp in sorted(splits.items()):
        if "protection" in sp:
            lines.append(f"| {label(cond)} | {r} | {sp['paired']} / {sp['requested']} | {sp['nest_violations']} | "
                         f"{ci(sp, 'protection', 2)} | {ci(sp, 'uncertainty', 2)} |")
    lines += ["", "## Coverage, violation and the deployed policy", "",
              "| condition | rule | r, s | coverage | violated (certified) | correct | fallback loss | deployed loss | "
              "failing combinations | cost certified / fallback |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cond, rule, r, s in TABLE_CELLS:
        m = metrics.get((cond, rule, r, s))
        if m:
            lines.append(f"| {label(cond)} | {rule} | {r}, {s} | {ci(m, 'coverage')} | {ci(m, 'violation')} | "
                         f"{pct(m['correct'])} | {pct(m['fallback_loss'])} | {ci(m, 'deploy_loss')} | "
                         f"{pct(m['combo_fail'])} | {pct(m['cost_cert'])} / {pct(m['cost_fallback'])} |")
    if h3:
        lines += ["", "## H3 at both thresholds", "", "| cell | estimate | upper bound | 12% | 10% |", "|---|---|---|---|---|"]
        for row in h3:
            lines.append(f"| {row['cell']} | {pct(row['estimate'], 2)} | {pct(row['upper'], 2)} | "
                         f"{'pass' if row['pass_at_12'] else 'fail'} | {'pass' if row['pass_at_10'] else 'fail'} |")
    lines += ["", "## Solve time of the cheapest-certified rules (ms)", "", "| m | r | solves | median | mean | p99 | max |",
              "|---|---|---|---|---|---|---|"]
    for row in solver_rows:
        lines.append(f"| {row['m']} | {row['r']} | {row['solves']} | {row['median_ms']:.1f} | {row['mean_ms']:.1f} | "
                     f"{row['p99_ms']:.0f} | {row['max_ms']:.0f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                             "axes.edgecolor": INK2, "text.color": INK})
        fig_coverage(metrics, [c for c in FIG2_CONDS if (c, "B3", 1, 0) in metrics], out, plt)
        fig_cost_split(splits, [c for c in FIG3_CONDS if (c, 1) in splits], out, plt)
        fig_margin(metrics, [c for c in FIG4_CONDS if (c, "B3", 1, 0) in metrics], FIG4_REF, out, plt)
        fig_margin_rules(metrics, [c for c in FIG5_CONDS if (c, "B1", 1, 0) in metrics], out, plt)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
