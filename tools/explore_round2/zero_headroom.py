"""Zero headroom on the round-2 test set: with RS(16,10) and G = 8, the targets
(t = 1, s = 4) and (t = 2, s = 2) can only be certified with n/G = 2 exactly
described providers in every domain (zero-headroom corollary). For every such
condition this prints the number of objects in which some domain has fewer than
two providers with a single candidate, to be compared with the structural count
of classify.py, and, for the conditions without misdescribed or unknown
providers, the exact probability under the generator.

usage: python zero_headroom.py <repo> <round2_test_dir>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from ecp.generator import make_network, observe  # noqa: E402

TEST = Path(sys.argv[2])
DIST = {"balanced": 0, "skewed": 1}


def p_short(sizes, ambiguous, need):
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


meta = json.loads((TEST / "run_meta.json").read_text())
base = meta["seed_base"]
print(f"{'condition':12s} objects with a domain short of 2 exact providers   exact probability")
for c in meta["conditions"]:
    if not (c["G"] == 8 and c["n"] == 16 and c["k"] == 10):
        continue
    short, total, sizes = 0, 0, None
    for net_idx in range(meta["args"]["networks"]):
        seq = np.random.SeedSequence([base, net_idx, c["m"], c["G"], DIST[c["dist"]]])
        net = make_network(np.random.default_rng(seq), c["m"], c["G"], c["dist"])
        sizes = np.bincount(net.g, minlength=c["G"]).tolist()
        for s in range(meta["args"]["sessions"]):
            obs = observe(np.random.default_rng(np.random.SeedSequence([base, net_idx, s, 1])), net,
                          amb=c["amb"], full_unknown=c["full_unknown"], wrong=c["wrong"],
                          wrong_mode=c["wrong_mode"])
            exact = np.zeros(c["G"], dtype=int)
            for Di in obs.D:
                if len(Di) == 1:
                    exact[next(iter(Di))] += 1
            short += bool((exact < 2).any())
            total += 1
    pred = ""
    if not c["wrong"] and not c["full_unknown"]:
        pred = f"{p_short(sizes, int(round(c['amb'] * c['m'])), 2):.4f}"
    print(f"{c['name']:12s} {short:5d} of {total}{'':30s}{pred}")
