"""Providers a placement must take outside the cheapest set (ties resolved in the
placement's favour): n - (|S ∩ cheaper| + min(|S ∩ tied|, slots left))."""
import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from ecp.generator import make_network
TEST = Path(sys.argv[2])
meta = json.loads((TEST / "run_meta.json").read_text()); base = meta["seed_base"]
DIST = {"balanced": 0, "skewed": 1}
out = defaultdict(list)
for c in meta["conditions"]:
    if not c["name"].startswith(("E1", "E2", "E4")):
        continue
    m, G, n = c["m"], c["G"], c["n"]
    nets = {}
    for l in gzip.open(TEST / f"{c['name']}.jsonl.gz", "rt"):
        r = json.loads(l)
        if r["policy"] not in ("B3.t1s0", "B4.t1s0", "B3.t2s0", "B4.t2s0") or not r.get("claimed"):
            continue
        if r["net"] not in nets:
            seq = np.random.SeedSequence([base, r["net"], m, G, DIST[c["dist"]]])
            nets[r["net"]] = make_network(np.random.default_rng(seq), m, G, c["dist"]).cost
        cost = nets[r["net"]]
        thr = np.sort(cost)[n - 1]
        S = np.array(r["sel"])
        lw = int((cost[S] < thr).sum()); tied = int((cost[S] == thr).sum())
        slots = n - int((cost < thr).sum())
        out[(c["name"], r["policy"])].append(n - (lw + min(tied, slots)))
for c in dict.fromkeys(k[0] for k in out):
    print(f"{c:12s} " + "  ".join(f"{p}: {np.mean(out[(c,p)]):4.2f}" for p in ("B4.t1s0","B3.t1s0","B4.t2s0","B3.t2s0")))
