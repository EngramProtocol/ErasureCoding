"""Round 6, exploratory: corollary 3b object by object.

At zero headroom (n - k - s = n*t/G) an object is structurally uncertifiable, that is
no set of n providers is certified even without the budget, if and only if some domain
keeps fewer than n/G exactly described providers. The script regenerates every
observation of the nested conditions with G = 8 from the r6 seeds and compares the rule
with the budget-free status that the run recorded.

    python tools/explore_round6/zero_headroom.py results/dot6/main
"""
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from run_sim import DIST_CODE, SEED_BASE, load_grid  # noqa: E402
from ecp.generator import make_network, observe_nested  # noqa: E402


def main(results: str) -> None:
    base = SEED_BASE["r6"]
    total = agree = 0
    for c in load_grid(os.path.join(ROOT, "configs", "dot6.json")):
        if c.get("generator") != "nested" or int(c["G"]) != 8:
            continue
        n, k, G, m = int(c["n"]), int(c["k"]), int(c["G"]), int(c["m"])
        targets = [(t, s) for t in (1, 2) for s in (0, 1, 2) if (n - k) - s == n * t // G and (n * t) % G == 0]
        if not targets:
            continue
        status = {}
        with gzip.open(os.path.join(results, c["name"] + ".jsonl.gz"), "rt") as fh:
            for line in fh:
                r = json.loads(line)
                status[(r["net"], r["session"], r["policy"])] = (r["claimed"] is False and r.get("free_status") == 2)
        nets = 1 + max(key[0] for key in status)
        sessions = 1 + max(key[1] for key in status)
        rule = {}
        for net_idx in range(nets):
            net = make_network(np.random.default_rng(np.random.SeedSequence([base, net_idx, m, G, DIST_CODE[c["dist"]]])),
                               m, G, c["dist"], cost_model=c.get("cost_model", "uniform"))
            for sess in range(sessions):
                obs = observe_nested(np.random.default_rng(np.random.SeedSequence([base, net_idx, sess, 1])), net,
                                     amb=float(c["amb"]), structure=c.get("structure", "uniform"),
                                     order=c.get("order", "random"))
                exact = np.zeros(G, int)
                for i, D in enumerate(obs.D):
                    if len(D) == 1 and int(net.g[i]) in D:
                        exact[int(net.g[i])] += 1
                rule[(net_idx, sess)] = bool((exact < n // G).any())
        for t, s in targets:
            pairs = [(rule[key], status[(key[0], key[1], f"B3.t{t}s{s}")]) for key in rule]
            ok = sum(a == b for a, b in pairs)
            total += len(pairs)
            agree += ok
            print(f"{c['name']:16s} t={t} s={s}: rule and solver agree on {ok}/{len(pairs)} objects; "
                  f"structurally uncertifiable {sum(b for _, b in pairs)}")
    print(f"all zero-headroom targets: {agree}/{total}")


if __name__ == "__main__":
    main(sys.argv[1])
