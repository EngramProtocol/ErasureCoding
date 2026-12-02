#!/usr/bin/env python3
"""Round 3 (E5): run placements through a prototype of the storage path.

Every provider of a simulated network is a separate process on this machine
(127.0.0.1, one port each), and the true domains decide which processes fail
together. Placements come from the same selector and the same seeds as
scripts/run_sim.py, so with "seed_set": "test" they are the round-2 test
placements; --records checks this against a round-2 run directory.

Experiments (configs/e5.json):
  codec   decode one payload from every k-subset of its n fragments
  outage  store every object, then crash each single domain and each pair of
          domains in turn (SIGKILL) and retrieve every object; each retrieval
          is compared with the prediction from the true domains
  faults  one crashed domain plus f faulty holders per object (corrupt,
          wrong_index, duplicate), retrieved with and without verification
  perf    payloads of 256 KiB to 4 MiB with no outage, a crashed domain or a
          paused domain (SIGSTOP), lazy and eager retrieval

Output directory (must be new or empty):
  codec.json            result of the codec check
  objects.jsonl.gz      one line per stored object: placement, model metrics, timings
  retrievals.jsonl.gz   one line per retrieval
  run_meta.json         configuration, versions, git commit, timing and totals
  manifest.sha256       checksums in `sha256sum -c` format
  provider_logs/        only if a provider wrote to stderr
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import platform
import shutil
import signal
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import zfec  # noqa: E402

import run_sim  # noqa: E402  seed recipes, git helpers and the gzip writer of the simulation
from ecp.evaluate import evaluate  # noqa: E402
from ecp.generator import budget, make_network, observe  # noqa: E402
from ecp.policies import parse_policy, select  # noqa: E402
from ecp.proto import codec  # noqa: E402
from ecp.proto.client import STRATEGIES, Client, make_object  # noqa: E402
from ecp.proto.fleet import Fleet  # noqa: E402

PARTS = ("codec", "outage", "faults", "perf")
FAULT_MODES = ("corrupt", "wrong_index", "duplicate", "missing")
OUTAGES = ("none", "crash", "hang")
COND_DEFAULTS = ("budget_pct", "amb", "full_unknown", "wrong", "wrong_mode", "time_limit")
EVAL_KEYS = ("valid", "cost", "loss1", "loss2", "any_fail1", "any_fail2", "L1", "L2",
             "cert1", "cert2", "wrong_selected")


def load_config(path: str):
    with open(path) as fh:
        cfg = json.load(fh)
    d = cfg["defaults"]
    if cfg["seed_set"] not in run_sim.SEED_BASE:
        raise ValueError(f"unknown seed_set {cfg['seed_set']!r}")
    conds = {}
    for c in cfg["outage"]["conditions"]:
        cond = {key: d[key] for key in COND_DEFAULTS}
        cond.update(c)
        if cond["dist"] not in run_sim.DIST_CODE:
            raise ValueError(f"unknown distribution in {cond['name']}")
        for p in cond["policies"]:
            parse_policy(p)
        if len(set(cond["policies"])) != len(cond["policies"]):
            raise ValueError(f"condition {cond['name']} lists a policy twice")
        conds[cond["name"]] = cond
    fc = cfg.get("faults")
    if fc:
        if fc["condition"] not in conds or not set(fc["policies"]) <= set(conds[fc["condition"]]["policies"]):
            raise ValueError("faults must use a condition and policies of the outage experiment")
        if not set(fc["modes"]) <= set(FAULT_MODES):
            raise ValueError(f"fault modes must be among {FAULT_MODES}")
    pc = cfg.get("perf")
    if pc:
        if pc["condition"] not in conds:
            raise ValueError("perf must use a condition of the outage experiment")
        parse_policy(pc["policy"])
        if not set(pc["outages"]) <= set(OUTAGES) or not set(pc["strategies"]) <= set(STRATEGIES):
            raise ValueError("unknown outage or strategy in perf")
    return cfg, conds


def payload(base: int, net_idx: int, session: int, size: int) -> bytes:
    rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, session, size, 3]))
    return rng.bytes(size)


def network(cfg: dict, base: int, dist: str, net_idx: int):
    d = cfg["defaults"]
    seq = np.random.SeedSequence([base, net_idx, d["m"], d["G"], run_sim.DIST_CODE[dist]])
    return make_network(np.random.default_rng(seq), d["m"], d["G"], dist)


def placements(cfg: dict, cond: dict, base: int, net, net_idx: int, session: int, policies) -> list:
    """(policy, selected providers or None, SolveInfo, evaluation), as in run_sim.run_task."""
    d = cfg["defaults"]
    n, k, G = d["n"], d["k"], d["G"]
    B = budget(net.cost, n, int(cond["budget_pct"]))
    obs = observe(np.random.default_rng(np.random.SeedSequence([base, net_idx, session, 1])), net,
                  amb=float(cond["amb"]), full_unknown=float(cond["full_unknown"]),
                  wrong=float(cond["wrong"]), wrong_mode=cond["wrong_mode"])
    cache = {}
    out = []
    for policy in policies:
        rng = np.random.default_rng(np.random.SeedSequence([base, net_idx, session, 2]))
        x, info = select(policy, net.g, obs.D, obs.label, net.cost, n, B, G, k=k, rng=rng,
                         time_limit=float(cond["time_limit"]), cache=cache)
        if x is None:
            out.append((policy, None, info, None))
        else:
            out.append((policy, np.flatnonzero(x).tolist(), info,
                        evaluate(x, net.g, obs.D, net.cost, n, k, B, G)))
    return out


def load_records(path, names) -> dict:
    """Selected sets of a round-2 run, keyed by (condition, network, session, policy)."""
    sel = {}
    for name in names:
        f = Path(path) / f"{name}.jsonl.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "sel" in r:
                    sel[(r["cond"], r["net"], r["session"], r["policy"])] = r["sel"]
    return sel


def run_codec(cfg: dict, base: int) -> dict:
    d = cfg["defaults"]
    k, n, size = d["k"], d["n"], int(cfg["codec"]["size"])
    data = payload(base, 999, 0, size)
    t0 = time.perf_counter()
    frags = codec.encode(data, k, n)
    enc_ms = 1e3 * (time.perf_counter() - t0)
    total = good = 0
    t1 = time.perf_counter()
    for sub in itertools.combinations(range(n), k):
        total += 1
        good += codec.decode([frags[i] for i in sub], sub, k, n, size) == data
    dec_s = time.perf_counter() - t1
    return {"size": size, "k": k, "n": n, "subsets": total, "decoded_ok": good,
            "encode_ms": enc_ms, "decode_s": dec_s, "decode_mean_ms": 1e3 * dec_s / total}


class Runner:
    def __init__(self, cfg, conds, base, fleet, client, obj_out, ret_out, records, t0):
        self.cfg, self.conds, self.base = cfg, conds, base
        d = cfg["defaults"]
        self.m, self.G, self.n, self.k = d["m"], d["G"], d["n"], d["k"]
        self.fleet, self.client = fleet, client
        self.obj_out, self.ret_out = obj_out, ret_out
        self.records = records
        self.t0 = t0
        self.totals = Counter()

    def log(self, msg: str) -> None:
        print(f"[{time.time() - self.t0:7.0f}s] {msg}", file=sys.stderr, flush=True)

    def store(self, exp, cond_name, net, net_idx, session, policy, pidx, sel, info, ev, size, decoys):
        obj = f"{cond_name}.n{net_idx}.s{session}.{policy}.{size}"
        man, frags, proofs, tm = make_object(obj, payload(self.base, net_idx, session, size),
                                             self.k, self.n, sel)
        up = self.client.upload(man, frags, proofs, decoys=decoys)
        counts = np.bincount(net.g[np.array(sel)], minlength=self.G)
        solve = info.as_dict()
        rec = {"exp": exp, "cond": cond_name, "net": net_idx, "session": session, "policy": policy,
               "size": size, "obj": obj, "sel": sel, "true_counts": counts.tolist(),
               "decoys": decoys, "chunk": man.chunk, "root": man.root, "sha256": man.sha256,
               **{key: solve[key] for key in ("claimed", "fallback", "cap", "risk", "status1", "status2")},
               **tm, **up}
        rec.update({key: ev[key] for key in EVAL_KEYS})
        key = (cond_name, net_idx, session, policy)
        rec["sim_sel_match"] = (self.records[key] == sel) if self.records and key in self.records else None
        self.obj_out.write((json.dumps(rec, sort_keys=True) + "\n").encode())
        self.totals["objects"] += 1
        if rec["sim_sel_match"] is not None:
            self.totals["sel_compared"] += 1
            self.totals["sel_matched"] += rec["sim_sel_match"]
        return {"man": man, "cond": cond_name, "net": net_idx, "session": session,
                "policy": policy, "pidx": pidx, "size": size, "holders": list(sel), "counts": counts}

    def retrieve(self, exp, o, scenario, strategy="lazy", verify=True, predicted=None):
        res = self.client.retrieve(o["man"], strategy, verify)
        rec = {"exp": exp, "cond": o["cond"], "net": o["net"], "session": o["session"],
               "policy": o["policy"], "size": o["size"], "obj": o["man"].obj,
               "strategy": strategy, "verify": verify, "predicted_ok": predicted, **scenario, **res}
        self.ret_out.write((json.dumps(rec, sort_keys=True) + "\n").encode())
        self.totals[f"retrievals_{exp}"] += 1
        if predicted is not None:
            self.totals["predicted"] += 1
            self.totals["disagree"] += rec["ok"] != predicted
        self.totals[f"outcome_{rec['outcome']}"] += 1
        return rec

    def domain(self, net, down) -> list:
        return [i for i in range(self.m) if int(net.g[i]) in down]

    def run_network(self, dist: str, net_idx: int, do_outage: bool, do_faults: bool) -> None:
        cfg = self.cfg
        size = int(cfg["outage"]["size"])
        fc = cfg.get("faults") if do_faults else None
        net = network(cfg, self.base, dist, net_idx)
        objs = []
        for name, cond in self.conds.items():
            if cond["dist"] != dist:
                continue
            if not do_outage and not (fc and name == fc["condition"]):
                continue
            for s in range(cfg["sessions"]):
                for pidx, (policy, sel, info, ev) in enumerate(
                        placements(cfg, cond, self.base, net, net_idx, s, cond["policies"])):
                    if sel is None:
                        self.totals["not_selected"] += 1
                        continue
                    decoys = bool(fc) and name == fc["condition"] and policy in fc["policies"]
                    objs.append(self.store("outage", name, net, net_idx, s, policy, pidx, sel, info,
                                           ev, size, decoys))
        self.log(f"{dist} network {net_idx}: stored {len(objs)} objects")
        if do_outage:
            tol = self.n - self.k
            for t in cfg["outage"]["t"]:
                for down in itertools.combinations(range(self.G), t):
                    ids = self.domain(net, down)
                    self.fleet.crash(ids)
                    for o in objs:
                        lost = int(o["counts"][list(down)].sum())
                        self.retrieve("outage", o, {"outage": "crash", "down": list(down), "lost": lost,
                                                    "mode": None, "f": 0, "faulty": [], "rep": 0},
                                      predicted=lost <= tol)
                    self.fleet.restart(ids)
            self.log(f"{dist} network {net_idx}: outage scenarios done")
        fault_objs = [o for o in objs if fc and o["cond"] == fc["condition"]
                      and o["policy"] in fc["policies"]]
        if fault_objs:
            self.run_faults(net, net_idx, fault_objs)
            self.log(f"{dist} network {net_idx}: fault scenarios done")
        self.fleet.clear()

    def run_faults(self, net, net_idx: int, objs: list) -> None:
        fc = self.cfg["faults"]
        tol = self.n - self.k
        for d in range(self.G):
            ids = self.domain(net, [d])
            self.fleet.crash(ids)
            for mi, mode in enumerate(fc["modes"]):
                for f in fc["f"]:
                    plan, chosen = {}, {}
                    for o in objs:
                        alive = [p for p in o["holders"] if int(net.g[p]) != d]
                        rng = np.random.default_rng(np.random.SeedSequence(
                            [self.base, net_idx, o["session"], o["pidx"], d, mi, f, 4]))
                        faulty = sorted(int(p) for p in rng.choice(alive, size=min(f, len(alive)),
                                                                   replace=False))
                        chosen[o["man"].obj] = faulty
                        for p in faulty:
                            plan.setdefault(p, {})[o["man"].obj] = mode
                    for p, objects in plan.items():
                        self.fleet.set_modes(p, objects)
                    for verify in fc["verify"]:
                        for o in objs:
                            lost = int(o["counts"][d])
                            faulty = chosen[o["man"].obj]
                            predicted = (lost + len(faulty) <= tol) if verify else None
                            self.retrieve("faults", o, {"outage": "crash", "down": [d], "lost": lost,
                                                        "mode": mode, "f": len(faulty),
                                                        "faulty": faulty, "rep": 0},
                                          verify=bool(verify), predicted=predicted)
                    for p in plan:
                        self.fleet.set_modes(p, {})
            self.fleet.restart(ids)

    def run_perf(self) -> None:
        pc = self.cfg["perf"]
        cond = self.conds[pc["condition"]]
        net_idx, dom = int(pc["net"]), int(pc["domain"])
        net = network(self.cfg, self.base, cond["dist"], net_idx)
        chosen = []
        for s in range(int(pc["objects"])):
            (policy, sel, info, ev), = placements(self.cfg, cond, self.base, net, net_idx, s, [pc["policy"]])
            if sel is not None:
                chosen.append((s, sel, info, ev))
        ids = self.domain(net, [dom])
        tol = self.n - self.k
        for size in pc["sizes"]:
            objs = [self.store("perf", pc["condition"], net, net_idx, s, pc["policy"], 0, sel, info,
                               ev, int(size), False) for s, sel, info, ev in chosen]
            for _ in range(int(pc.get("warmup", 0))):
                self.client.retrieve(objs[0]["man"])
            for outage in pc["outages"]:
                if outage == "crash":
                    self.fleet.crash(ids)
                elif outage == "hang":
                    self.fleet.pause(ids)
                for strategy in pc["strategies"]:
                    for rep in range(int(pc["reps"])):
                        for o in objs:
                            lost = 0 if outage == "none" else int(o["counts"][dom])
                            self.retrieve("perf", o, {"outage": outage,
                                                      "down": [] if outage == "none" else [dom],
                                                      "lost": lost, "mode": None, "f": 0,
                                                      "faulty": [], "rep": rep},
                                          strategy=strategy, predicted=lost <= tol)
                if outage == "crash":
                    self.fleet.restart(ids)
                elif outage == "hang":
                    self.fleet.resume(ids)
            self.fleet.clear()
            self.log(f"perf: size {size} done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output directory (must be new or empty)")
    ap.add_argument("--records", default=None, help="round-2 run directory to compare placements with")
    ap.add_argument("--base-port", type=int, default=None, help="overrides base_port of the config")
    ap.add_argument("--data-dir", default=None,
                    help="where providers keep fragments (default: a temporary directory removed at the end)")
    ap.add_argument("--only", nargs="*", choices=PARTS, default=None, help="run only these experiments")
    args = ap.parse_args()

    cfg, conds = load_config(args.config)
    parts = set(args.only or PARTS)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    d = cfg["defaults"]
    base = run_sim.SEED_BASE[cfg["seed_set"]]
    base_port = args.base_port if args.base_port is not None else int(cfg["base_port"])
    records = load_records(args.records, list(conds)) if args.records else None
    meta = {"args": vars(args), "config": cfg, "seed_base": base, "base_port": base_port,
            "parts": sorted(parts), "git_commit": run_sim._git_commit(), "git_tags": run_sim._git_tags(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "zfec": getattr(zfec, "__version__", "unknown"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "records_loaded": None if records is None else len(records)}
    t0 = time.time()
    if "codec" in parts:
        res = run_codec(cfg, base)
        with open(out / "codec.json", "w") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
        print(f"codec: {res['decoded_ok']}/{res['subsets']} subsets decoded, "
              f"{res['decode_s']:.1f} s", file=sys.stderr, flush=True)

    totals = Counter()
    if parts & {"outage", "faults", "perf"}:
        data_dir = Path(args.data_dir) if args.data_dir else Path(tempfile.mkdtemp(prefix="ecp_proto_"))
        log_dir = out / "provider_logs"
        fleet = Fleet(d["m"], base_port, data_dir, log_dir=log_dir)
        client = None
        obj_raw, obj_gz = run_sim.open_gz(out / "objects.jsonl.gz")
        ret_raw, ret_gz = run_sim.open_gz(out / "retrievals.jsonl.gz")
        try:
            fleet.start()
            client = Client(fleet.endpoints(), timeout=float(cfg["timeout_s"]))
            runner = Runner(cfg, conds, base, fleet, client, obj_gz, ret_gz, records, t0)
            runner.log(f"{d['m']} providers up on ports {base_port}-{base_port + d['m'] - 1}")
            if parts & {"outage", "faults"}:
                for dist in sorted({c["dist"] for c in conds.values()}):
                    for net_idx in range(int(cfg["networks"])):
                        runner.run_network(dist, net_idx, "outage" in parts, "faults" in parts)
            if "perf" in parts and cfg.get("perf"):
                runner.run_perf()
            totals = runner.totals
        finally:
            for gz, raw in ((obj_gz, obj_raw), (ret_gz, ret_raw)):
                gz.close()
                raw.close()
            if client is not None:
                client.close()
            fleet.close()
            if not args.data_dir:
                shutil.rmtree(data_dir, ignore_errors=True)
            if log_dir.exists():
                for f in log_dir.iterdir():
                    if f.stat().st_size == 0:
                        f.unlink()
                if not any(log_dir.iterdir()):
                    log_dir.rmdir()

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    meta["totals"] = dict(totals)
    with open(out / "run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.sha256")
    with open(out / "manifest.sha256", "w") as fh:
        for p in files:
            fh.write(f"{run_sim._sha256(p)}  {p.name}\n")
    print(f"done in {meta['elapsed_s']} s; retrievals compared with the prediction: "
          f"{totals.get('predicted', 0)}, disagreements: {totals.get('disagree', 0)}, "
          f"wrong payloads accepted: {totals.get('outcome_hash_mismatch', 0)}; output: {out}",
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
