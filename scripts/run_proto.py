#!/usr/bin/env python3
"""Prototype runs (round 3, E5, and round 5, E5b): placements through a real storage path.

Every provider of a simulated network is a separate process on this machine
(127.0.0.1, one port each), and the true domains decide which processes fail
together. Placements come from the same selector and the same seeds as
scripts/run_sim.py, so with "seed_set": "test" they are the round-2 test
placements; --records checks this against a round-2 run directory.

Experiments (configs/e5.json, configs/e5b.json):
  codec        decode one payload from every k-subset of its n fragments
  outage       store every object, then crash each single domain and each pair
               of domains in turn (SIGKILL) and retrieve every object; each
               retrieval is compared with the prediction from the true domains
  faults       one crashed domain plus f faulty holders per object (corrupt,
               wrong_index, duplicate), retrieved with and without verification
  integrity    as faults, with the clients of the section: merkle (proof and
               holder check, then payload hash), merkle with foreign fragments
               accepted, hash (payload hash only, with subset search) and no
               check (index from the manifest or as announced)
  perf         payloads of 256 KiB to 4 MiB with no outage, a crashed domain or
               a paused domain (SIGSTOP), lazy and eager retrieval, with byte
               counters on both sides
  latency      as perf, with a wide-area link emulated by the providers (a delay
               per true domain added before every fragment response, standing for
               the round trip of request and response; jitter; a send rate limit)
               and several placements under the same read schedules
  persistence  crash a domain, restart it (fragments kept on disk: temporary
               unavailability), then wipe its fragments (permanent loss) and
               restart again

Object names repeat across experiments when a later experiment stores the
same object again; (exp, obj) identifies an object record.

Output directory (must be new or empty):
  codec.json            result of the codec check
  objects.jsonl.gz      one line per stored object: placement, model metrics, timings,
                        manifest digest and padding
  retrievals.jsonl.gz   one line per retrieval
  groups.jsonl          provider-side and client-side byte counts per retrieval group
  run_meta.json         configuration, machine, versions, git commit, timing and totals
  manifest.sha256       checksums in `sha256sum -c` format
  provider_logs/        only if a provider wrote to stderr
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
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
from ecp.proto.client import CHECKS, INDEX_SOURCES, STRATEGIES, Client, make_object  # noqa: E402
from ecp.proto.fleet import Fleet  # noqa: E402

PARTS = ("codec", "outage", "faults", "integrity", "perf", "latency", "persistence")
FLEET_PARTS = set(PARTS) - {"codec"}
FAULT_MODES = ("corrupt", "wrong_index", "duplicate", "missing")
OUTAGES = ("none", "crash", "hang")
COND_DEFAULTS = ("budget_pct", "amb", "full_unknown", "wrong", "wrong_mode", "time_limit")
EVAL_KEYS = ("valid", "cost", "loss1", "loss2", "any_fail1", "any_fail2", "L1", "L2",
             "cert1", "cert2", "wrong_selected")


def clients_of(section: dict) -> list:
    """Clients of a faults or integrity section. Round-3 configs give "verify"
    instead: true is the merkle client, false the client without checks that
    takes the announced index."""
    if "clients" in section:
        out = []
        for c in section["clients"]:
            spec = {"name": c.get("name", c.get("check", "merkle")), "check": c.get("check", "merkle"),
                    "foreign": c.get("foreign", "reject"), "index": c.get("index", "manifest")}
            if (spec["check"] not in CHECKS or spec["foreign"] not in ("reject", "accept")
                    or spec["index"] not in INDEX_SOURCES):
                raise ValueError(f"bad client {c}")
            out.append(spec)
        if len({c["name"] for c in out}) != len(out):
            raise ValueError("client names must be distinct")
        return out
    return [{"name": "merkle" if v else "none", "check": "merkle" if v else "none", "foreign": "reject",
             "index": "announced"} for v in section.get("verify", [True])]


def load_config(path: str):
    with open(path) as fh:
        cfg = json.load(fh)
    d = cfg["defaults"]
    if cfg["seed_set"] not in run_sim.SEED_BASE:
        raise ValueError(f"unknown seed_set {cfg['seed_set']!r}")
    conds = {}
    for c in cfg.get("conditions", []) + cfg.get("outage", {}).get("conditions", []):
        cond = {key: d[key] for key in COND_DEFAULTS}
        cond.update(c)
        if cond["dist"] not in run_sim.DIST_CODE:
            raise ValueError(f"unknown distribution in {cond['name']}")
        for p in cond["policies"]:
            parse_policy(p)
        if len(set(cond["policies"])) != len(cond["policies"]) or cond["name"] in conds:
            raise ValueError(f"condition {cond['name']} is defined twice or lists a policy twice")
        conds[cond["name"]] = cond
    for key in ("faults", "integrity"):
        fc = cfg.get(key)
        if fc:
            if fc["condition"] not in conds or not set(fc["policies"]) <= set(conds[fc["condition"]]["policies"]):
                raise ValueError(f"{key} must use a defined condition and its policies")
            if not set(fc["modes"]) <= set(FAULT_MODES):
                raise ValueError(f"fault modes must be among {FAULT_MODES}")
            clients_of(fc)
    for key in ("perf", "latency", "persistence"):
        pc = cfg.get(key)
        if not pc:
            continue
        if pc["condition"] not in conds:
            raise ValueError(f"{key} must use a defined condition")
        for pol in ([pc["policy"]] if "policy" in pc else pc["policies"]):
            parse_policy(pol)
        if not set(pc.get("outages", [])) <= set(OUTAGES) or not set(pc.get("strategies", [])) <= set(STRATEGIES):
            raise ValueError(f"unknown outage or strategy in {key}")
    if cfg.get("outage", {}).get("t") and cfg.get("integrity") and \
            int(cfg["integrity"].get("size", cfg["outage"]["size"])) != int(cfg["outage"]["size"]):
        raise ValueError("integrity reuses the objects of the outage experiment: use the same size")
    lc = cfg.get("latency")
    if lc and len(lc["rtt_ms_by_domain"]) != d["G"]:
        raise ValueError("latency needs one round-trip time per domain")
    return cfg, conds


def machine_info(data_dir: Path) -> dict:
    """CPU, memory, disk and library builds of the machine running the providers."""
    info = {"platform": platform.platform(), "machine": platform.machine(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "zfec": getattr(zfec, "__version__", "unknown"),
            "zfec_extension": next((p.name for p in sorted(Path(zfec.__file__).parent.glob("_fec*"))
                                    if p.suffix in (".so", ".pyd")), None)}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                info["mem_total_kb"] = int(line.split()[1])
                break
    except OSError:
        pass
    try:
        target = str(Path(data_dir).resolve())
        best = None
        for line in Path("/proc/mounts").read_text().splitlines():
            dev, mnt, fstype = line.split()[:3]
            mnt = mnt.replace("\\040", " ")
            inside = target == mnt or target.startswith(mnt.rstrip("/") + "/")
            if inside and (best is None or len(mnt) > len(best[1])):
                best = (dev, mnt, fstype)
        if best:
            info["data_dir_device"], info["data_dir_mount"], info["data_dir_fs"] = best
            name = Path(best[0]).name.rstrip("0123456789")
            if name.startswith("nvme"):
                name = Path(best[0]).name.split("p")[0]
            rot = Path(f"/sys/block/{name}/queue/rotational")
            if rot.exists():
                info["data_dir_rotational"] = rot.read_text().strip() == "1"
        st = os.statvfs(data_dir)
        info["data_dir_free_gb"] = round(st.f_bavail * st.f_frsize / 2**30, 1)
    except (OSError, ValueError):
        pass
    return info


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
        self.p = self.n - self.k
        self.fleet, self.client = fleet, client
        self.obj_out, self.ret_out = obj_out, ret_out
        self.records = records
        self.t0 = t0
        self.totals = Counter()
        self.groups = []

    def log(self, msg: str) -> None:
        print(f"[{time.time() - self.t0:7.0f}s] {msg}", file=sys.stderr, flush=True)

    def store(self, exp, cond_name, net, net_idx, session, policy, pidx, sel, info, ev, size, decoys,
              keep=False, client=None):
        obj = f"{cond_name}.n{net_idx}.s{session}.{policy}.{size}"
        man, frags, proofs, tm = make_object(obj, payload(self.base, net_idx, session, size),
                                             self.k, self.n, sel)
        up = (client or self.client).upload(man, frags, proofs, decoys=decoys)
        counts = np.bincount(net.g[np.array(sel)], minlength=self.G)
        solve = info.as_dict()
        rec = {"exp": exp, "cond": cond_name, "net": net_idx, "session": session, "policy": policy,
               "size": size, "obj": obj, "sel": sel, "true_counts": counts.tolist(),
               "decoys": decoys, "chunk": man.chunk, "padding": man.chunk * self.k - size,
               "root": man.root, "sha256": man.sha256, "manifest_digest": man.digest(),
               "codec": man.codec, "commitment": man.commitment,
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
        o = {"man": man, "cond": cond_name, "net": net_idx, "session": session,
             "policy": policy, "pidx": pidx, "size": size, "holders": list(sel), "counts": counts}
        if keep:
            o["frags"], o["proofs"] = frags, proofs
        return o

    def retrieve(self, exp, o, scenario, strategy="lazy", client_spec=None, predicted=None,
                 guaranteed=None, client=None):
        spec = client_spec or {"name": "merkle", "check": "merkle", "foreign": "reject", "index": "announced"}
        res = (client or self.client).retrieve(o["man"], strategy, spec["check"], spec["foreign"],
                                               index=spec.get("index", "manifest"))
        rec = {"exp": exp, "cond": o["cond"], "net": o["net"], "session": o["session"],
               "policy": o["policy"], "size": o["size"], "obj": o["man"].obj, "strategy": strategy,
               "client": spec["name"], "verify": spec["check"] == "merkle",
               "predicted_ok": predicted, "guaranteed_ok": guaranteed, **scenario, **res}
        self.ret_out.write((json.dumps(rec, sort_keys=True) + "\n").encode())
        self.totals[f"retrievals_{exp}"] += 1
        if predicted is not None:
            self.totals["predicted"] += 1
            self.totals["disagree"] += rec["ok"] != predicted
        if guaranteed:
            self.totals["guaranteed"] += 1
            self.totals["guarantee_missed"] += not rec["ok"]
        self.totals[f"outcome_{rec['outcome']}"] += 1
        return rec

    def domain(self, net, down) -> list:
        return [i for i in range(self.m) if int(net.g[i]) in down]

    def group_start(self, ids) -> None:
        self.fleet.reset_stats(ids)

    def group_end(self, ids, info: dict, recs: list, settle_s: float) -> None:
        time.sleep(settle_s)   # responses of cancelled requests may still be on their way
        stats = self.fleet.stats(ids)
        row = {**info, "retrievals": len(recs),
               "payload_bytes": int(sum(r["size"] for r in recs)),
               "client_body_bytes": int(sum(r["bytes"] for r in recs)),
               "client_wire_in": int(sum(r["wire_in"] for r in recs)),
               "client_wire_out": int(sum(r["wire_out"] for r in recs)),
               **{f"server_{key}": value for key, value in stats.items()}}
        self.groups.append(row)

    def run_network(self, dist: str, net_idx: int, parts: set) -> None:
        cfg = self.cfg
        size = int(cfg.get("outage", {}).get("size", cfg.get("integrity", {}).get("size", 262144)))
        do_outage = "outage" in parts and bool(cfg.get("outage", {}).get("t"))
        sections = [(key, cfg[key]) for key in ("faults", "integrity") if key in parts and cfg.get(key)]
        label = "outage" if do_outage else sections[0][0] if sections else None
        net = network(cfg, self.base, dist, net_idx)
        objs = []
        for name, cond in self.conds.items():
            if cond["dist"] != dist:
                continue
            # policies to store, in the order of the condition: the index in that list
            # seeds the choice of faulty holders, as in round 3
            want = set(cond["policies"]) if do_outage else set()
            for _, sec in sections:
                if sec["condition"] == name:
                    want |= set(sec["policies"])
            policies = [pol for pol in cond["policies"] if pol in want]
            if not policies:
                continue
            for s in range(cfg["sessions"]):
                for policy, sel, info, ev in placements(cfg, cond, self.base, net, net_idx, s, policies):
                    if sel is None:
                        self.totals["not_selected"] += 1
                        continue
                    pidx = cond["policies"].index(policy)
                    decoys = any(name == sec["condition"] and policy in sec["policies"] for _, sec in sections)
                    objs.append(self.store(label, name, net, net_idx, s, policy, pidx, sel, info,
                                           ev, size, decoys))
        if not objs:
            return
        self.log(f"{dist} network {net_idx}: stored {len(objs)} objects")
        if do_outage:
            for r in cfg["outage"]["t"]:
                for down in itertools.combinations(range(self.G), r):
                    ids = self.domain(net, down)
                    self.fleet.crash(ids)
                    for o in objs:
                        lost = int(o["counts"][list(down)].sum())
                        self.retrieve("outage", o, {"outage": "crash", "down": list(down), "lost": lost,
                                                    "mode": None, "f": 0, "faulty": [], "rep": 0},
                                      predicted=lost <= self.p)
                    self.fleet.restart(ids)
            self.log(f"{dist} network {net_idx}: outage scenarios done")
        for key, sec in sections:
            fobjs = [o for o in objs if o["cond"] == sec["condition"] and o["policy"] in sec["policies"]]
            if fobjs:
                self.run_faults(net, net_idx, fobjs, sec, key)
                self.log(f"{dist} network {net_idx}: {key} scenarios done")
        self.fleet.clear()

    def run_faults(self, net, net_idx: int, objs: list, sec: dict, exp: str) -> None:
        clients = clients_of(sec)
        for d in range(self.G):
            ids = self.domain(net, [d])
            self.fleet.crash(ids)
            for mi, mode in enumerate(sec["modes"]):
                for f in sec["f"]:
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
                    for spec in clients:
                        for o in objs:
                            lost = int(o["counts"][d])
                            faulty = chosen[o["man"].obj]
                            guaranteed = lost + len(faulty) <= self.p
                            exact = spec["check"] == "merkle" and spec["foreign"] == "reject"
                            self.retrieve(exp, o, {"outage": "crash", "down": [d], "lost": lost, "mode": mode,
                                                   "f": len(faulty), "faulty": faulty, "rep": 0},
                                          client_spec=spec, predicted=guaranteed if exact else None,
                                          guaranteed=guaranteed if spec["check"] != "none" else None)
                    for p in plan:
                        self.fleet.set_modes(p, {})
            self.fleet.restart(ids)

    def _outage_loop(self, exp, objs, ids, dom, outages, strategies, reps, client, info, settle_s):
        """Retrieve objs under each outage and read schedule; one byte-count group per pair.
        Counters of crashed or paused providers are left out of the group."""
        alive_all = list(range(self.m))
        for outage in outages:
            alive = alive_all if outage == "none" else [i for i in alive_all if i not in set(ids)]
            if outage == "crash":
                self.fleet.crash(ids)
            elif outage == "hang":
                self.fleet.pause(ids)
            for strategy in strategies:
                self.group_start(alive)
                recs = []
                for rep in range(reps):
                    for o in objs:
                        lost = 0 if outage == "none" else int(o["counts"][dom])
                        recs.append(self.retrieve(exp, o, {"outage": outage,
                                                           "down": [] if outage == "none" else [dom],
                                                           "lost": lost, "mode": None, "f": 0, "faulty": [],
                                                           "rep": rep},
                                                  strategy=strategy, predicted=lost <= self.p, client=client))
                self.group_end(alive, {"exp": exp, **info, "outage": outage, "strategy": strategy}, recs,
                               settle_s)
            if outage == "crash":
                self.fleet.restart(ids)
            elif outage == "hang":
                self.fleet.resume(ids)
                time.sleep(settle_s)   # let the resumed providers answer the requests queued while paused

    def _chosen(self, cond, net, net_idx, policies, count):
        out = []
        for s in range(int(count)):
            for pidx, (policy, sel, info, ev) in enumerate(
                    placements(self.cfg, cond, self.base, net, net_idx, s, policies)):
                if sel is not None:
                    out.append((s, pidx, policy, sel, info, ev))
        return out

    def run_perf(self) -> None:
        pc = self.cfg["perf"]
        cond = self.conds[pc["condition"]]
        net_idx, dom = int(pc["net"]), int(pc["domain"])
        net = network(self.cfg, self.base, cond["dist"], net_idx)
        chosen = self._chosen(cond, net, net_idx, [pc["policy"]], pc["objects"])
        ids = self.domain(net, [dom])
        for size in pc["sizes"]:
            objs = [self.store("perf", pc["condition"], net, net_idx, s, policy, pidx, sel, info, ev,
                               int(size), False) for s, pidx, policy, sel, info, ev in chosen]
            for _ in range(int(pc.get("warmup", 0)) if objs else 0):
                self.client.retrieve(objs[0]["man"])
            self._outage_loop("perf", objs, ids, dom, pc["outages"], pc["strategies"], int(pc["reps"]),
                              self.client, {"size": int(size), "policy": pc["policy"]},
                              float(pc.get("settle_s", 0.3)))
            self.fleet.clear()
            self.log(f"perf: size {size} done")

    def run_latency(self) -> None:
        lc = self.cfg["latency"]
        cond = self.conds[lc["condition"]]
        net_idx, dom, size = int(lc["net"]), int(lc["domain"]), int(lc["size"])
        net = network(self.cfg, self.base, cond["dist"], net_idx)
        rate = float(lc["rate_mbps"]) * 1e6 / 8
        jitter = float(lc.get("jitter_ms", 0.0))
        rtt = [float(x) for x in lc["rtt_ms_by_domain"]]
        for i in range(self.m):
            self.fleet.set_net(i, delay_ms=rtt[int(net.g[i])], jitter_ms=jitter, rate_bps=rate)
        settle_s = (max(rtt) + jitter) / 1e3 + float(lc.get("settle_s", 0.3))
        client = Client(self.fleet.endpoints(), timeout=float(lc["timeout_s"]))
        try:
            chosen = self._chosen(cond, net, net_idx, lc["policies"], lc["objects"])
            objs = [self.store("latency", lc["condition"], net, net_idx, s, policy, pidx, sel, info, ev, size,
                               False, client=client) for s, pidx, policy, sel, info, ev in chosen]
            for _ in range(int(lc.get("warmup", 0)) if objs else 0):
                client.retrieve(objs[0]["man"])
            ids = self.domain(net, [dom])
            for policy in lc["policies"]:
                pobjs = [o for o in objs if o["policy"] == policy]
                self._outage_loop("latency", pobjs, ids, dom, lc["outages"], lc["strategies"], int(lc["reps"]),
                                  client, {"size": size, "policy": policy}, settle_s)
                self.log(f"latency: {policy} done")
        finally:
            client.close()
            for i in range(self.m):
                self.fleet.set_net(i)
            self.fleet.clear()

    def run_persistence(self) -> None:
        pc = self.cfg["persistence"]
        cond = self.conds[pc["condition"]]
        net_idx, size = int(pc["net"]), int(pc.get("size", 262144))
        net = network(self.cfg, self.base, cond["dist"], net_idx)
        chosen = self._chosen(cond, net, net_idx, pc["policies"], pc["sessions"])
        objs = [self.store("persistence", pc["condition"], net, net_idx, s, policy, pidx, sel, info, ev, size,
                           False, keep=True) for s, pidx, policy, sel, info, ev in chosen]
        for d in pc["domains"]:
            ids = self.domain(net, [d])
            for phase in ("crash", "after_restart", "wipe", "after_wipe_restart"):
                if phase == "crash":
                    self.fleet.crash(ids)
                elif phase == "after_restart":
                    self.fleet.restart(ids)
                elif phase == "wipe":
                    self.fleet.wipe(ids)
                else:
                    self.fleet.crash(ids)
                    self.fleet.restart(ids)
                for o in objs:
                    lost = 0 if phase == "after_restart" else int(o["counts"][d])
                    self.retrieve("persistence", o, {"outage": phase, "down": [d], "lost": lost, "mode": None,
                                                     "f": 0, "faulty": [], "rep": 0, "phase": phase},
                                  predicted=lost <= self.p)
            for o in objs:   # put the wiped fragments back before the next domain
                self.client.upload(o["man"], o["frags"], o["proofs"], only=ids)
        self.fleet.clear()
        self.log("persistence done")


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
    parts = {p for p in (args.only or PARTS) if p == "codec" and "codec" in cfg or p != "codec" and cfg.get(p)}
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    d = cfg["defaults"]
    base = run_sim.SEED_BASE[cfg["seed_set"]]
    base_port = args.base_port if args.base_port is not None else int(cfg["base_port"])
    records = load_records(args.records, list(conds)) if args.records else None
    data_dir = Path(args.data_dir) if args.data_dir else Path(tempfile.mkdtemp(prefix="ecp_proto_"))
    meta = {"args": vars(args), "config": cfg, "seed_base": base, "base_port": base_port,
            "parts": sorted(parts), "git_commit": run_sim._git_commit(), "git_tags": run_sim._git_tags(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "zfec": getattr(zfec, "__version__", "unknown"), "machine": machine_info(data_dir),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "records_loaded": None if records is None else len(records)}
    t0 = time.time()
    if "codec" in parts:
        res = run_codec(cfg, base)
        with open(out / "codec.json", "w") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
        print(f"codec: {res['decoded_ok']}/{res['subsets']} subsets decoded, "
              f"{res['decode_s']:.1f} s", file=sys.stderr, flush=True)

    totals = Counter()
    groups = []
    if parts & FLEET_PARTS:
        log_dir = out / "provider_logs"
        fleet = Fleet(d["m"], base_port, data_dir, log_dir=log_dir)
        client = None
        obj_raw, obj_gz = run_sim.open_gz(out / "objects.jsonl.gz")
        ret_raw, ret_gz = run_sim.open_gz(out / "retrievals.jsonl.gz")
        runner = None
        try:
            fleet.start()
            client = Client(fleet.endpoints(), timeout=float(cfg["timeout_s"]))
            runner = Runner(cfg, conds, base, fleet, client, obj_gz, ret_gz, records, t0)
            runner.log(f"{d['m']} providers up on ports {base_port}-{base_port + d['m'] - 1}")
            if parts & {"outage", "faults", "integrity"}:
                for dist in sorted({c["dist"] for c in conds.values()}):
                    for net_idx in range(int(cfg["networks"])):
                        runner.run_network(dist, net_idx, parts)
            if "perf" in parts:
                runner.run_perf()
            if "latency" in parts:
                runner.run_latency()
            if "persistence" in parts:
                runner.run_persistence()
        finally:
            if runner is not None:
                totals, groups = runner.totals, runner.groups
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
    if not args.data_dir and data_dir.exists():
        shutil.rmtree(data_dir, ignore_errors=True)
    if groups:
        with open(out / "groups.jsonl", "w") as fh:
            for row in groups:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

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
          f"{totals.get('predicted', 0)}, disagreements: {totals.get('disagree', 0)}; "
          f"within the guarantee: {totals.get('guaranteed', 0)}, failed among them: "
          f"{totals.get('guarantee_missed', 0)}; payload hash failures after valid proofs: "
          f"{totals.get('outcome_hash_mismatch', 0)}; wrong payloads returned by the client without "
          f"checks: {totals.get('outcome_silent_corruption', 0)}; output: {out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
