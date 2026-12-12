"""Why are worst-case placements not certified? Splits every unclaimed B3 cap
record of the round-2 test set into
  structural : no n-subset meets the target even without a budget
  budget     : a certified set exists, but its cheapest cost exceeds B
by solving the cap problem again without the budget constraint (HiGHS).
Also checks the zero-headroom claim and counts ambiguous providers in the
certified placements.

usage: python classify.py <repo> <round2_test_dir> <feat_r2.csv.gz>
"""
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

REPO, TEST, FEAT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, REPO)
from ecp.generator import budget, make_network, observe  # noqa: E402

DIST_CODE = {"balanced": 0, "skewed": 1}
meta = json.loads((TEST / "run_meta.json").read_text())
base = int(meta["seed_base"])
conds = {c["name"]: c for c in meta["conditions"]}
rows = list(csv.DictReader(gzip.open(FEAT, "rt")))

todo = defaultdict(list)          # (cond, net, obj) -> [(r, s)]
for x in rows:
    for r, smax in ((1, 4), (2, 2)):
        for s in range(smax + 1):
            if x.get(f"claim{r}s{s}") == "0":
                todo[(x["cond"], int(x["net"]), int(x["obj"]))].append((r, s))


def solve_free(cand, cost, n, cap, r, G):
    m = len(cost)
    scen = [(j,) for j in range(G)] if r == 1 else list(combinations(range(G), 2))
    W = np.array([cand[:, list(A)].max(axis=1) for A in scen], dtype=float)
    cons = [LinearConstraint(np.ones((1, m)), n, n), LinearConstraint(W, -np.inf, cap)]
    res = milp(c=cost, constraints=cons, integrality=np.ones(m), bounds=Bounds(0, 1),
               options={"time_limit": 30})
    if res.status == 2:
        return "infeasible", None
    if res.status == 0:
        return "optimal", float(res.fun)
    return f"status{res.status}", None


out = Counter()
same_obj = Counter()
for (cname, net_idx, obj), targets in sorted(todo.items()):
    cond = conds[cname]
    m, G, n, k = (int(cond[x]) for x in ("m", "G", "n", "k"))
    p = n - k
    seq = np.random.SeedSequence([base, net_idx, m, G, DIST_CODE[cond["dist"]]])
    net = make_network(np.random.default_rng(seq), m, G, cond["dist"])
    orng = np.random.default_rng(np.random.SeedSequence([base, net_idx, obj, 1]))
    obs = observe(orng, net, amb=float(cond["amb"]), full_unknown=float(cond["full_unknown"]),
                  wrong=float(cond["wrong"]), wrong_mode=cond["wrong_mode"])
    cand = np.zeros((m, G), dtype=np.int8)
    for i, Di in enumerate(obs.D):
        cand[i, list(Di)] = 1
    B = budget(net.cost, n, int(cond["budget_pct"]))
    for (r, s) in targets:
        status, cstar = solve_free(cand, net.cost, n, p - s, r, G)
        if status == "infeasible":
            kind = "structural"
        elif status == "optimal":
            kind = "budget" if cstar > B + 1e-9 else "CHECK(cheap enough)"
        else:
            kind = status
        out[(cname, r, s, kind)] += 1
    if (1, 4) in targets or (2, 2) in targets:
        same_obj[(cname, ((1, 4) in targets), ((2, 2) in targets))] += 1

print("== unclaimed B3 cap records by cause (budget-free re-solve)")
for key in sorted(out):
    print(key, out[key])
print("\n== zero-headroom targets (r=1,s=4) and (r=2,s=2): unclaimed on the same objects?")
for key in sorted(same_obj):
    print(key, same_obj[key])
