"""Metrics for one selection, computed against the true domains.

Every domain (and every pair of domains) is failed in turn with equal weight.
This is an evaluation distribution, not an estimate of real failure frequency.
"""

from __future__ import annotations

import numpy as np

from .model import certified, exposure, membership, one_hot, worst_loss


def evaluate(x: np.ndarray, g: np.ndarray, D, cost: np.ndarray,
             n: int, k: int, budget: float, G: int) -> dict:
    S = np.flatnonzero(np.asarray(x) == 1)
    tol = n - k
    sel_cost = float(cost[S].sum())
    valid = bool(len(S) == n and sel_cost <= budget + 1e-9)

    true_sel = one_hot(g[S], G)
    counts = true_sel.sum(axis=0).astype(int)
    iu = np.triu_indices(G, 1)
    pairs = (counts[:, None] + counts[None, :])[iu]
    loss1 = int(counts.max()) if len(S) else 0
    loss2 = int(pairs.max()) if len(S) else 0
    fail1 = counts > tol
    fail2 = pairs > tol

    obs_sel = membership(D, G)[S]
    L1 = worst_loss(obs_sel, 1)
    L2 = worst_loss(obs_sel, 2)
    cert1 = certified(L1, n, k)
    cert2 = certified(L2, n, k)
    big = int(np.bincount(np.asarray(g, dtype=int), minlength=G).argmax())
    sizes = [len(D[i]) for i in S]

    return {
        "valid": valid,
        "cost": sel_cost,
        "loss1": loss1,                       # most fragments lost when one domain fails
        "margin1": tol - loss1,               # spare fragments after the worst single failure
        "frac_fail1": float(fail1.mean()),    # share of domains whose failure makes the object undecodable
        "any_fail1": bool(fail1.any()),
        "loss2": loss2,
        "margin2": tol - loss2,
        "frac_fail2": float(fail2.mean()),    # share of domain pairs whose joint failure makes it undecodable
        "any_fail2": bool(fail2.any()),
        "L1": L1,                             # certified worst case from the observation, one domain
        "L2": L2,                             # same, two domains
        "cert1": bool(cert1),
        "cert2": bool(cert2),
        "viol1": bool(cert1 and loss1 > tol), # certificate issued but violated by the true domains
        "viol2": bool(cert2 and loss2 > tol),
        "wrong_selected": int(sum(1 for i in S if int(g[i]) not in D[i])),
        # misdescribed selected providers whose true domain is the largest domain
        "wrong_big": int(sum(1 for i in S if int(g[i]) not in D[i] and int(g[i]) == big)),
        "amb_selected": int(sum(1 for d in sizes if d > 1)),   # selected providers with |D[i]| > 1
        # selected providers whose candidate set lists the largest domain, all and misdescribed only
        "big_listed": int(sum(1 for i in S if big in D[i])),
        "wrong_big_listed": int(sum(1 for i in S if big in D[i] and int(g[i]) not in D[i])),
        "expo1": float(sum(exposure(d, G, 1) for d in sizes)),  # averaging bound, one domain
        "expo2": float(sum(exposure(d, G, 2) for d in sizes)) if G >= 2 else None,
    }
