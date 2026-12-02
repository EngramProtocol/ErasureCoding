"""Synthetic networks and observation channels.

The generator knows each provider's true domain. Policies only receive what an
observation exposes: candidate sets D[i], a declared label drawn from D[i],
costs and the budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DISTRIBUTIONS = ("balanced", "skewed")
WRONG_MODES = ("random", "concentrated")


@dataclass(frozen=True)
class Network:
    g: np.ndarray      # true domain of each provider
    cost: np.ndarray   # cost of storing one fragment at each provider (simulated units)
    G: int             # number of domains


@dataclass(frozen=True)
class Observation:
    D: tuple           # frozenset of candidate domains per provider
    label: np.ndarray  # declared single label per provider, drawn from D[i]
    n_ambiguous: int   # providers given extra candidate domains
    n_unknown: int     # providers with D[i] = all domains
    n_wrong: int       # providers whose D[i] excludes the true domain


def make_network(rng: np.random.Generator, m: int, G: int, dist: str) -> Network:
    """balanced: providers spread evenly over domains.
    skewed: domain 0 holds half of the providers, the rest are spread evenly."""
    if dist == "balanced":
        g = np.arange(m) % G
    elif dist == "skewed":
        big = m // 2
        g = np.concatenate([np.zeros(big, dtype=int), 1 + (np.arange(m - big) % (G - 1))])
    else:
        raise ValueError(f"unknown distribution {dist!r}")
    g = rng.permutation(g).astype(int)
    cost = rng.integers(1, 6, size=m).astype(float)
    return Network(g=g, cost=cost, G=G)


def observe(rng: np.random.Generator, net: Network, amb: float = 0.0,
            full_unknown: float = 0.0, wrong: float = 0.0,
            wrong_mode: str = "random") -> Observation:
    """Draw one observation of the network.

    amb           fraction of providers that get 1 or 2 random distractor domains
                  (candidate set of size 2 or 3, always containing the true domain)
    full_unknown  fraction of providers with D[i] = all domains
    wrong         fraction of providers whose D[i] is replaced by a set of the same
                  size that excludes the true domain; providers with D[i] = all
                  domains are never chosen. "random" draws them from the whole
                  network, "concentrated" only from the largest true domain.
    """
    if wrong_mode not in WRONG_MODES:
        raise ValueError(f"unknown wrong_mode {wrong_mode!r}")
    m, G = len(net.g), net.G
    D = [{int(net.g[i])} for i in range(m)]

    n_amb = int(round(amb * m))
    for i in rng.choice(m, size=n_amb, replace=False):
        size = int(rng.integers(2, 4))
        others = [d for d in range(G) if d != net.g[i]]
        D[i].update(int(x) for x in rng.choice(others, size=min(size, G) - 1, replace=False))

    n_unknown = int(round(full_unknown * m))
    for i in rng.choice(m, size=n_unknown, replace=False):
        D[i] = set(range(G))

    n_wrong = 0
    target = int(round(wrong * m))
    if target:
        eligible = [i for i in range(m) if len(D[i]) < G]
        if wrong_mode == "concentrated":
            vals, counts = np.unique(net.g, return_counts=True)
            big = int(vals[np.argmax(counts)])
            pool = [i for i in eligible if net.g[i] == big]
        else:
            pool = eligible
        take = min(target, len(pool))
        for i in rng.choice(np.array(pool, dtype=int), size=take, replace=False):
            others = [d for d in range(G) if d != net.g[i]]
            D[i] = {int(x) for x in rng.choice(others, size=len(D[i]), replace=False)}
        n_wrong = take

    D = tuple(frozenset(s) for s in D)
    label = np.array([int(rng.choice(sorted(Di))) for Di in D], dtype=int)
    return Observation(D=D, label=label, n_ambiguous=n_amb, n_unknown=n_unknown, n_wrong=n_wrong)


def budget(cost: np.ndarray, n: int, pct: int = 100) -> float:
    """B = ceil(n * mean cost), scaled by pct percent and rounded up, but never
    below the cost of the n cheapest providers."""
    full = math.ceil(n * float(np.mean(cost)) - 1e-9)
    scaled = -(-full * int(pct) // 100)
    floor = float(np.sort(cost)[:n].sum())
    return float(max(scaled, floor))
