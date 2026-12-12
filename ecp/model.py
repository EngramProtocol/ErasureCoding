"""Worst-case fragment loss and decodability certificates.

Notation:
  G      number of failure domains at one level, indexed 0..G-1
  D[i]   observed candidate domains of provider i (non-empty frozenset)
  g[i]   true domain of provider i, known only to the generator and the evaluator
  S      selected providers, each holding one fragment with a distinct index
  n, k   fragments per object and valid fragments needed to decode it

When the domains in T fail, provider i loses its fragment iff g[i] is in T. If
g[i] is only known to lie in D[i], every selected provider whose D[i] meets T
can be among the losses, so

    loss_t(S) = max over |T| = t of |{ i in S : D[i] and T intersect }|

is the exact worst case when the true domains are assigned independently
within the candidate sets. loss_t(S) <= n - k certifies that the object stays
decodable after any t domains fail, provided g[i] is in D[i] for every selected
provider and the code is MDS. With one-hot rows (true domains) the same
function gives the realised loss.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np


def membership(D, G: int) -> np.ndarray:
    """Boolean matrix M with M[i, d] = (d in D[i])."""
    M = np.zeros((len(D), G), dtype=bool)
    for i, Di in enumerate(D):
        M[i, sorted(Di)] = True
    return M


def one_hot(values, G: int) -> np.ndarray:
    """Boolean matrix with a single True per row at the given domain."""
    values = np.asarray(values, dtype=int)
    M = np.zeros((len(values), G), dtype=bool)
    M[np.arange(len(values)), values] = True
    return M


def scenarios(G: int, t: int) -> list:
    """All sets of t distinct failed domains, as sorted tuples."""
    if t < 1 or t > G:
        raise ValueError("t must be between 1 and G")
    return list(combinations(range(G), t))


def exposures(M_sel: np.ndarray) -> np.ndarray:
    """L_d(S): number of selected providers that may lie in domain d."""
    return M_sel.sum(axis=0).astype(int)


def worst_loss(M_sel: np.ndarray, t: int) -> int:
    """Largest number of selected providers that can lose their fragment when
    any t domains fail. M_sel holds the rows of the selected providers."""
    if M_sel.shape[0] == 0:
        return 0
    X = M_sel.astype(bool)
    best = 0
    for T in scenarios(X.shape[1], t):
        best = max(best, int(X[:, list(T)].any(axis=1).sum()))
    return best


def exposure(d: int, G: int, t: int) -> float:
    """Share of the t-subsets of G domains that meet a candidate set of size d,
    1 - C(G - d, t) / C(G, t). Averaging the scenario counts over all t-subsets
    gives worst_loss(S, t) >= sum of exposure(|D[i]|) over S."""
    if not 1 <= t <= G or not 0 <= d <= G:
        raise ValueError("need 1 <= t <= G and 0 <= d <= G")
    return 1.0 - math.comb(G - d, t) / math.comb(G, t)


def certified(worst: int, n: int, k: int) -> bool:
    """Decodability certificate: at least k fragments survive the worst case."""
    return worst <= n - k
