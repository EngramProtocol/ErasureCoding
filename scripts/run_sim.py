#!/usr/bin/env python3
"""Run a grid of simulated placement sessions.

For every condition in the grid and every network seed, the script draws
`--sessions` observations of the same network, runs every policy on each
observation (paired design), evaluates the selections against the true
domains and writes one JSON line per (session, policy).

Output directory:
  <condition>.jsonl.gz          records ordered by (network, session, policy); gzip
                                without timestamp, so equal content gives equal bytes
  <condition>.objects.jsonl.gz  one line per object with features computed before
                                any optimisation (only for conditions with "features")
  run_meta.json                 arguments, grid, library versions, git commit, timing
  manifest.sha256               checksums in `sha256sum -c` format

Optional condition keys (round 6), with their defaults:
  generator     "v1"       observation channel of rounds 1 to 5; "nested" uses
                           ecp.generator.observe_nested (ambiguity levels nest)
  structure     "uniform"  nested generator: "uniform" or "dominant" distractors
  order         "random"   nested generator: "random" or "cheap_first"
  cost_model    "uniform"  "uniform" or "big_cheap" (see ecp.generator.make_network)
  networks, sessions       override --networks and --sessions for this condition
  free_resolve  false      when a cap rule finds no set within the budget, solve the
                           same cap problem without the budget: status 2 proves a
                           structural limit, an optimum above B a budget limit
  features      false      write <condition>.objects.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from ecp.evaluate import evaluate  # noqa: E402
from ecp.generator import (COST_MODELS, ORDERS, STRUCTURES, budget, make_network,  # noqa: E402
                           observe, observe_nested)
from ecp.model import exposure, membership, one_hot, scenarios  # noqa: E402
from ecp.policies import cheapest_within, parse_policy, risk_matrix, risk_scale, select  # noqa: E402

SEED_BASE = {"dev": 1000, "test": 2000, "r6": 3000}   # seed sets never overlap
DIST_CODE = {"balanced": 0, "skewed": 1}
COND_KEYS = ("m", "G", "n", "k", "dist", "budget_pct", "amb", "full_unknown",
             "wrong", "wrong_mode", "policies", "time_limit")
OPTIONAL = {"generator": "v1", "structure": "uniform", "order": "random",
            "cost_model": "uniform", "networks": None, "sessions": None,
            "free_resolve": False, "features": False}
FEATURE_DRAWS = 32   # random tie-breaks of the cheapest set per object


def expand_policies(spec) -> list:
    """A policy list may mix names with {"rules": [...], "t": [...], "s": [...]} blocks."""
    names = []
    for item in spec:
        if isinstance(item, str):
            names.append(item)
        else:
            for base in item["rules"]:
                for t in item["t"]:
                    for s in item["s"]:
                        names.append(f"{base}.t{t}s{s}")
    return names


def load_grid(path: str) -> list:
    with open(path) as fh:
        grid = json.load(fh)
    defaults = grid.get("defaults", {})
    conds = []
    for c in grid["conditions"]:
        cond = dict(OPTIONAL)
        cond.update(defaults)
        cond.update(c)
        missing = [key for key in COND_KEYS if key not in cond]
        if missing:
            raise ValueError(f"condition {c.get('name')} misses {missing}")
        if cond["generator"] not in ("v1", "nested"):
            raise ValueError(f"condition {cond['name']}: unknown generator {cond['generator']!r}")
        if cond["structure"] not in STRUCTURES or cond["order"] not in ORDERS:
            raise ValueError(f"condition {cond['name']}: unknown structure or order")
        if cond["cost_model"] not in COST_MODELS:
            raise ValueError(f"condition {cond['name']}: unknown cost model {cond['cost_model']!r}")
        if cond["generator"] == "nested" and (float(cond["full_unknown"]) or float(cond["wrong"])):
            raise ValueError(f"condition {cond['name']}: the nested generator has no unknown "
                             "or misdescribed providers")
        if cond["generator"] == "v1" and (cond["structure"] != "uniform" or cond["order"] != "random"):
            raise ValueError(f"condition {cond['name']}: structure and order need the nested generator")
        cond["policies"] = expand_policies(cond["policies"])
        for p in cond["policies"]:
            parse_policy(p)
        if len(set(cond["policies"])) != len(cond["policies"]):
            raise ValueError(f"condition {cond['name']} lists a policy twice")
        conds.append(cond)
    names = [c["name"] for c in conds]
    if len(set(names)) != len(names):
        raise ValueError("condition names must be unique")
    return conds


def cheapest_draws(cost: np.ndarray, n: int, rng: np.random.Generator, draws: int) -> np.ndarray:
    """`draws` sets of the n cheapest providers, ties at the threshold cost broken uniformly."""
    order = np.argsort(cost, kind="stable")
    thr = cost[order[n - 1]]
    below = np.flatnonzero(cost < thr)
    tied = np.flatnonzero(cost == thr)
    out = np.empty((draws, n), dtype=int)
    for d in range(draws):
        out[d] = np.concatenate([below, rng.choice(tied, size=n - len(below), replace=False)])
    return out


def worst_counts(member: np.ndarray, sets: np.ndarray, t: int) -> np.ndarray:
    """worst_loss for every row of `sets` (indices into the rows of `member`)."""
    X = member[sets].astype(bool)                      # (draws, n, G)
    best = np.zeros(len(sets), dtype=int)
    for T in scenarios(member.shape[1], t):
        best = np.maximum(best, X[:, :, list(T)].any(axis=2).sum(axis=1))
    return best


def object_features(net, obs, n: int, rng) -> dict:
    """Features of one object computed before any optimisation: exposure and
    worst-case counts of the cheapest set (with random tie-breaking), under the
    candidate sets and under the true domains."""
    G = net.G
    d = np.array([len(Di) for Di in obs.D])
    wrong = np.array([int(net.g[i]) not in obs.D[i] for i in range(len(obs.D))])
    cheap = cheapest_draws(net.cost, n, rng, FEATURE_DRAWS)
    cand, true = membership(obs.D, G), one_hot(net.g, G)
    big = int(np.bincount(net.g, minlength=G).argmax())
    lists_big = np.array([big in Di for Di in obs.D])
    out = {"n_amb": int(obs.n_ambiguous), "n_wrong": int(obs.n_wrong),
           "mean_d": float(d.mean()), "amb_cheap": float((d[cheap] > 1).sum(axis=1).mean()),
           "wrong_cheap": float(wrong[cheap].sum(axis=1).mean()),
           # providers whose candidate set lists the largest domain, all and misdescribed only
           "big_listed": int(lists_big.sum()), "wrong_big_listed": int((lists_big & wrong).sum())}
    for t in (1, 2):
        if t > G - 1:
            continue
        phi = np.array([exposure(int(x), G, t) for x in d])
        Lc, Lt = worst_counts(cand, cheap, t), worst_counts(true, cheap, t)
        out[f"expo{t}_cheap"] = float(phi[cheap].sum(axis=1).mean())
        out[f"expo{t}_min"] = float(np.sort(phi)[:n].sum())     # budget-free necessary condition
        out[f"Lobs{t}_cheap"] = float(Lc.mean())
        out[f"Lobs{t}_cheap_min"] = int(Lc.min())
        out[f"Ltrue{t}_cheap"] = float(Lt.mean())
        out[f"Ltrue{t}_cheap_min"] = int(Lt.min())
    return out


def run_task(task):
    """One condition on one network: all sessions, all policies.
    Returns (condition name, network index, records, object features)."""
    cond, net_idx, base, sessions = task
    m, G, n, k = int(cond["m"]), int(cond["G"]), int(cond["n"]), int(cond["k"])
    net_seq = np.random.SeedSequence([base, net_idx, m, G, DIST_CODE[cond["dist"]]])
    net = make_network(np.random.default_rng(net_seq), m, G, cond["dist"],
                       cost_model=cond.get("cost_model", "uniform"))
    B = budget(net.cost, n, int(cond["budget_pct"]))
    cheap_n = float(np.sort(net.cost)[:n].sum())
    thr = float(np.sort(net.cost)[n - 1])
    slots = n - int((net.cost < thr).sum())          # cheapest-set places left for providers at cost thr
    nested = cond.get("generator", "v1") == "nested"
    records, objects = [], []
    for s in range(sessions):
        obs_rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 1]))
        if nested:
            obs = observe_nested(obs_rng, net, amb=float(cond["amb"]),
                                 structure=cond.get("structure", "uniform"),
                                 order=cond.get("order", "random"))
        else:
            obs = observe(obs_rng, net, amb=float(cond["amb"]),
                          full_unknown=float(cond["full_unknown"]),
                          wrong=float(cond["wrong"]), wrong_mode=cond["wrong_mode"])
        if cond.get("features"):
            frng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 3]))
            feat = {"cond": cond["name"], "net": net_idx, "session": s, "C0": cheap_n, "budget": B}
            feat.update(object_features(net, obs, n, frng))
            objects.append(feat)
        cache = {}   # min-max results of this observation, shared by policies with the same model and t
        for policy in cond["policies"]:
            spec = parse_policy(policy)
            rec = {"cond": cond["name"], "group": cond.get("group", ""), "net": net_idx,
                   "session": s, "policy": policy, "mode": spec.mode, "kind": spec.kind,
                   "t": spec.t, "s": spec.s, "m": m, "G": G, "n": n, "k": k,
                   "budget": B, "cheap_n": cheap_n, "obs_ambiguous": obs.n_ambiguous,
                   "obs_unknown": obs.n_unknown, "obs_wrong": obs.n_wrong}
            try:
                rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 2]))
                x, info = select(policy, net.g, obs.D, obs.label, net.cost, n, B, G, k=k,
                                 rng=rng, time_limit=float(cond["time_limit"]), cache=cache)
                rec.update(info.as_dict())
                rec["selected"] = x is not None
                if x is not None:
                    rec.update(evaluate(x, net.g, obs.D, net.cost, n, k, B, G))
                    S = np.flatnonzero(x)
                    rec["sel"] = S.tolist()
                    # providers taken outside the cheapest set, ties resolved in the set's favour
                    kept = int((net.cost[S] < thr).sum()) + min(int((net.cost[S] == thr).sum()), slots)
                    rec["outside_cheap"] = n - kept
                if spec.mode == "cap" and rec.get("claimed") is False and cond.get("free_resolve"):
                    W = risk_matrix(spec.kind, spec.t, net.g, obs.D, obs.label, G)
                    xf, fi = cheapest_within(W, net.cost, n, math.inf, n - k - spec.s,
                                             scale=risk_scale(spec.kind, obs.D),
                                             time_limit=float(cond["time_limit"]))
                    rec["free_status"] = fi.status1   # 2: no set meets the cap at any budget
                    rec["free_time"] = fi.time1
                    rec["free_cost"] = None if xf is None else float(net.cost @ xf)
            except Exception as exc:  # keep the run alive, report the failure
                rec["selected"] = False
                rec["error"] = f"{type(exc).__name__}: {exc}"
            records.append(rec)
    return cond["name"], net_idx, records, objects


def _quiet_worker():
    """Send C-level stdout of the solver to /dev/null inside worker processes."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _git_tags() -> list:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "tag", "--points-at", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.split()
    except Exception:
        return []


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_gz(path: Path):
    """gzip writer without file name or timestamp in the header."""
    raw = open(path, "wb")
    return raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, help="JSON grid of conditions")
    ap.add_argument("--seed-set", choices=sorted(SEED_BASE), required=True)
    ap.add_argument("--networks", type=int, default=20)
    ap.add_argument("--sessions", type=int, default=50)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition names")
    ap.add_argument("--out", required=True, help="output directory (must be new or empty)")
    args = ap.parse_args()

    conds = load_grid(args.grid)
    if args.only:
        wanted = set(args.only)
        conds = [c for c in conds if c["name"] in wanted]
        missing = wanted - {c["name"] for c in conds}
        if missing:
            sys.exit(f"unknown condition names: {sorted(missing)}")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)

    base = SEED_BASE[args.seed_set]
    meta = {
        "args": vars(args), "conditions": conds, "seed_base": base,
        "git_commit": _git_commit(), "git_tags": _git_tags(),
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tasks = [(c, i, base, int(c.get("sessions") or args.sessions))
             for c in conds for i in range(int(c.get("networks") or args.networks))]
    t0 = time.time()
    errors = 0
    current, files = None, []

    def close(fs):
        for raw, gz in fs:
            gz.close()
            raw.close()

    with Pool(args.workers, initializer=_quiet_worker) as pool:
        for done, (name, net_idx, recs, objs) in enumerate(pool.imap(run_task, tasks, chunksize=1), 1):
            if name != current:
                close(files)
                files = [open_gz(out / f"{name}.jsonl.gz")]
                if objs:
                    files.append(open_gz(out / f"{name}.objects.jsonl.gz"))
                current = name
            for rec in recs:
                errors += "error" in rec
                files[0][1].write((json.dumps(rec, sort_keys=True) + "\n").encode())
            for obj in objs:
                files[1][1].write((json.dumps(obj, sort_keys=True) + "\n").encode())
            print(f"[{done}/{len(tasks)}] {name} net={net_idx} "
                  f"elapsed={time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    close(files)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    meta["records_with_error"] = errors
    with open(out / "run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)

    files = sorted(p for p in out.iterdir() if p.name.endswith(".jsonl.gz") or p.name == "run_meta.json")
    with open(out / "manifest.sha256", "w") as fh:
        for p in files:
            fh.write(f"{_sha256(p)}  {p.name}\n")
    print(f"done in {meta['elapsed_s']} s, records with error: {errors}, output: {out}",
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
