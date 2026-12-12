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
COST_MODELS = ("uniform", "big_cheap")
STRUCTURES = ("uniform", "dominant")
ORDERS = ("random", "cheap_first")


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


def make_network(rng: np.random.Generator, m: int, G: int, dist: str,
                 cost_model: str = "uniform") -> Network:
    """balanced: providers spread evenly over domains.
    skewed: domain 0 holds half of the providers, the rest are spread evenly.

    cost_model "uniform": integer costs drawn uniformly from 1 to 5.
    cost_model "big_cheap": the same draws, then halved and rounded up for the
    providers of the largest true domain (1 to 3 there). Both models consume
    the same random numbers, so a network keeps its domains and its other
    costs when only the cost model changes."""
    if cost_model not in COST_MODELS:
        raise ValueError(f"unknown cost model {cost_model!r}")
    if dist == "balanced":
        g = np.arange(m) % G
    elif dist == "skewed":
        big = m // 2
        g = np.concatenate([np.zeros(big, dtype=int), 1 + (np.arange(m - big) % (G - 1))])
    else:
        raise ValueError(f"unknown distribution {dist!r}")
    g = rng.permutation(g).astype(int)
    cost = rng.integers(1, 6, size=m).astype(float)
    if cost_model == "big_cheap":
        big_dom = domain_ranking(g, G)[0]
        cost[g == big_dom] = np.ceil(cost[g == big_dom] / 2.0)
    return Network(g=g, cost=cost, G=G)


def domain_ranking(g: np.ndarray, G: int) -> list:
    """Domains ordered by number of providers, largest first, ties by index."""
    counts = np.bincount(np.asarray(g, dtype=int), minlength=G)
    return sorted(range(G), key=lambda d: (-int(counts[d]), d))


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


def observe_nested(rng: np.random.Generator, net: Network, amb: float = 0.0,
                   structure: str = "uniform", order: str = "random") -> Observation:
    """Observation channel of round 6, built so that ambiguity levels nest.

    All random numbers are drawn before amb, structure and order are used:
    a provider order, a candidate-set size (2 or 3) and a random domain order
    per provider, and a uniform number for the declared label. The first
    round(amb * m) providers of the ranking become ambiguous, so for a fixed
    generator state a higher amb only adds candidates (D[i] grows or stays the
    same), and the two structures give the same ambiguous providers with the
    same set sizes.

    structure "uniform"   distractors follow the provider's random domain order
    structure "dominant"  distractors are the largest true domains other than
                          the provider's own (ties broken by domain index)
    order "random"        ambiguous providers follow a random permutation
    order "cheap_first"   the cheapest providers become ambiguous first (random
                          tie-breaking): ambiguity correlated with low cost
    The true domain is always kept, so no provider is misdescribed.
    """
    if structure not in STRUCTURES:
        raise ValueError(f"unknown structure {structure!r}")
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    if not 0.0 <= amb <= 1.0:
        raise ValueError("amb must lie in [0, 1]")
    m, G = len(net.g), net.G
    perm = rng.permutation(m)
    sizes = rng.integers(2, 4, size=m)
    keys = rng.random((m, G))
    u = rng.random(m)
    tie = rng.random(m)
    if order == "random":
        ranked = perm
    else:
        ranked = np.lexsort((tie, net.cost))
    n_amb = int(round(amb * m))
    rank = domain_ranking(net.g, G)
    D = [{int(net.g[i])} for i in range(m)]
    for i in ranked[:n_amb]:
        own = int(net.g[i])
        size = min(int(sizes[i]), G)
        if structure == "uniform":
            others = [int(d) for d in np.argsort(keys[i], kind="stable") if int(d) != own]
        else:
            others = [d for d in rank if d != own]
        D[i].update(others[:size - 1])
    D = tuple(frozenset(s) for s in D)
    label = np.array([sorted(Di)[min(int(u[i] * len(Di)), len(Di) - 1)] for i, Di in enumerate(D)],
                     dtype=int)
    return Observation(D=D, label=label, n_ambiguous=n_amb, n_unknown=0, n_wrong=0)


def budget(cost: np.ndarray, n: int, pct: int = 100) -> float:
    """B = ceil(n * mean cost), scaled by pct percent and rounded up, but never
    below the cost of the n cheapest providers."""
    full = math.ceil(n * float(np.mean(cost)) - 1e-9)
    scaled = -(-full * int(pct) // 100)
    floor = float(np.sort(cost)[:n].sum())
    return float(max(scaled, floor))
