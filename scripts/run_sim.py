#!/usr/bin/env python3
"""Run a grid of simulated placement sessions.

For every condition in the grid and every network seed, the script draws
`--sessions` observations of the same network, runs every policy on each
observation (paired design), evaluates the selections against the true
domains and writes one JSON line per (session, policy).

Output directory:
  <condition>.jsonl   records sorted by (network, session, policy)
  run_meta.json       arguments, grid, library versions, git commit, timing
  manifest.sha256     checksums in `sha256sum -c` format
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from ecp.generator import budget, make_network, observe  # noqa: E402
from ecp.policies import POLICIES, select  # noqa: E402

SEED_BASE = {"dev": 1000, "test": 2000}   # development and test seeds never overlap
DIST_CODE = {"balanced": 0, "skewed": 1}
COND_KEYS = ("m", "G", "n", "k", "dist", "budget_pct", "amb", "full_unknown",
             "wrong", "wrong_mode", "policies", "time_limit")


def load_grid(path: str) -> list:
    with open(path) as fh:
        grid = json.load(fh)
    defaults = grid.get("defaults", {})
    conds = []
    for c in grid["conditions"]:
        cond = dict(defaults)
        cond.update(c)
        missing = [key for key in COND_KEYS if key not in cond]
        if missing:
            raise ValueError(f"condition {c.get('name')} misses {missing}")
        unknown = [p for p in cond["policies"] if p not in POLICIES]
        if unknown:
            raise ValueError(f"unknown policies {unknown}")
        conds.append(cond)
    names = [c["name"] for c in conds]
    if len(set(names)) != len(names):
        raise ValueError("condition names must be unique")
    return conds


def run_task(task):
    """One condition on one network: all sessions, all policies."""
    cond, net_idx, base, sessions = task
    m, G, n, k = int(cond["m"]), int(cond["G"]), int(cond["n"]), int(cond["k"])
    net_seq = np.random.SeedSequence([base, net_idx, m, G, DIST_CODE[cond["dist"]]])
    net = make_network(np.random.default_rng(net_seq), m, G, cond["dist"])
    B = budget(net.cost, n, int(cond["budget_pct"]))
    order = {p: j for j, p in enumerate(cond["policies"])}
    records = []
    for s in range(sessions):
        obs_rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 1]))
        obs = observe(obs_rng, net, amb=float(cond["amb"]),
                      full_unknown=float(cond["full_unknown"]),
                      wrong=float(cond["wrong"]), wrong_mode=cond["wrong_mode"])
        for policy in cond["policies"]:
            rec = {"cond": cond["name"], "group": cond.get("group", ""), "net": net_idx,
                   "session": s, "policy": policy, "kind": POLICIES[policy][0],
                   "t": POLICIES[policy][1], "m": m, "G": G, "n": n, "k": k,
                   "budget": B, "obs_ambiguous": obs.n_ambiguous,
                   "obs_unknown": obs.n_unknown, "obs_wrong": obs.n_wrong}
            try:
                rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 2]))
                x, info = select(policy, net.g, obs.D, obs.label, net.cost, n, B, G,
                                 rng=rng, time_limit=float(cond["time_limit"]))
                rec.update(info.as_dict())
                rec["selected"] = x is not None
                if x is not None:
                    rec.update(evaluate(x, net.g, obs.D, net.cost, n, k, B, G))
            except Exception as exc:  # keep the run alive, report the failure
                rec["selected"] = False
                rec["error"] = f"{type(exc).__name__}: {exc}"
            records.append(rec)
    records.sort(key=lambda r: (r["session"], order[r["policy"]]))
    return cond["name"], net_idx, records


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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        "git_commit": _git_commit(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tasks = [(c, i, base, args.sessions) for c in conds for i in range(args.networks)]
    collected = {c["name"]: {} for c in conds}
    t0 = time.time()
    with Pool(args.workers, initializer=_quiet_worker) as pool:
        for done, (name, net_idx, recs) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            collected[name][net_idx] = recs
            print(f"[{done}/{len(tasks)}] {name} net={net_idx} "
                  f"elapsed={time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    errors = 0
    for name, per_net in collected.items():
        with open(out / f"{name}.jsonl", "w") as fh:
            for net_idx in sorted(per_net):
                for rec in per_net[net_idx]:
                    errors += "error" in rec
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    meta["records_with_error"] = errors
    with open(out / "run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)

    files = sorted(p for p in out.iterdir() if p.suffix == ".jsonl" or p.name == "run_meta.json")
    with open(out / "manifest.sha256", "w") as fh:
        for p in files:
            fh.write(f"{_sha256(p)}  {p.name}\n")
    print(f"done in {meta['elapsed_s']} s, records with error: {errors}, output: {out}",
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
