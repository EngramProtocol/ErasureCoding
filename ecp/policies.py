"""Selection policies.

Information models: how much provider i counts toward a failure scenario T
(a set of t failed domains), as seen by the policy.

  B1  declared label   1 if the declared label is in T
  B2  expected count   |D[i] ∩ T| / |D[i]|
  B3  worst case       1 if D[i] meets T
  B4  true domain      1 if g[i] is in T (reference only)

B0 draws a random feasible set. The counts are used by two decision rules.

min-max (names B1 to B4, B2t2, B3t2)
    stage 1 minimises the largest count over all scenarios of t domains;
    stage 2 minimises cost without giving up the stage-1 optimum.

cap (names B1.t1s0 to B4.t2s4)
    the cheapest set within the budget whose count stays at most n - k - s in
    every scenario of t domains. If no set meets the cap, the rule makes no
    claim (claimed = False) and returns its min-max set instead.

A claimed B3 cap set is certified: if every candidate set contains the true
domain, the object survives any t failed domains with s fragments to spare,
and it stays decodable when up to s selected providers are misdescribed.

All problems are solved as integer programs with HiGHS through SciPy. B2
weights are scaled by lcm(|D[i]|) so that every coefficient is an integer.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, replace
from functools import reduce
from math import gcd
from typing import Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .model import membership, one_hot, scenarios

KINDS = {"B1": "label", "B2": "soft", "B3": "robust", "B4": "oracle"}
_CAP = re.compile(r"(B[1-4])\.t([12])s(\d+)$")
_MINMAX = re.compile(r"(B[1-4])(?:t([12]))?$")


@dataclass(frozen=True)
class Spec:
    mode: str   # "random", "minmax" or "cap"
    kind: str   # "random", "label", "soft", "robust" or "oracle"
    t: int      # number of simultaneous failed domains the policy plans for
    s: int = 0  # margin, cap rules only


def parse_policy(name: str) -> Spec:
    """B0, B1..B4 and B2t2/B3t2 (min-max), or B<j>.t<t>s<s> (cap rule)."""
    if name == "B0":
        return Spec("random", "random", 1, 0)
    m = _CAP.match(name)
    if m:
        return Spec("cap", KINDS[m.group(1)], int(m.group(2)), int(m.group(3)))
    m = _MINMAX.match(name)
    if m:
        return Spec("minmax", KINDS[m.group(1)], int(m.group(2) or 1), 0)
    raise ValueError(f"unknown policy {name!r}")


def risk_matrix(kind: str, t: int, g, D, label, G: int) -> np.ndarray:
    """Row r is a failure scenario T of t domains; entry (r, i) is how much
    provider i contributes to the fragments lost in T, as seen by the policy."""
    if kind == "label":
        M = one_hot(label, G).astype(float)
    elif kind == "oracle":
        M = one_hot(g, G).astype(float)
    elif kind in ("soft", "robust"):
        M = membership(D, G).astype(float)
    else:
        raise ValueError(f"unknown policy kind {kind!r}")
    scen = scenarios(G, t)
    W = np.zeros((len(scen), M.shape[0]))
    sizes = M.sum(axis=1)
    for r, T in enumerate(scen):
        hits = M[:, list(T)].sum(axis=1)
        if kind == "soft":
            W[r] = hits / sizes
        elif kind == "robust":
            W[r] = (hits > 0).astype(float)
        else:
            W[r] = hits
    return W


@dataclass
class SolveInfo:
    status1: Optional[int] = None     # SciPy milp status of the main problem: 0 optimal, 1 limit reached, 2 infeasible
    status2: Optional[int] = None     # min-max stage 2, or the min-max fallback of a cap rule
    risk: Optional[float] = None      # largest count over scenarios for the returned set, recomputed exactly
    risk_bound: Optional[float] = None
    risk_gap: Optional[float] = None
    time1: float = 0.0
    time2: float = 0.0
    fallback: bool = False            # min-max: stage-1 set kept; cap: no set met the cap, min-max set returned
    claimed: Optional[bool] = None    # cap rules: a set within the cap was found
    cap: Optional[int] = None         # cap rules: n - k - s
    tries: Optional[int] = None       # B0 only: sampling attempts

    def as_dict(self) -> dict:
        return asdict(self)


def _num(v) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else v


def risk_scale(kind: str, D) -> int:
    """Factor that makes the policy's weights integral. B2 weights are
    multiples of 1/lcm(|D[i]|); all other policies use 0/1 weights."""
    if kind != "soft":
        return 1
    return reduce(lambda a, b: a * b // gcd(a, b), sorted({len(Di) for Di in D}), 1)


def _integral(W: np.ndarray, scale: int) -> np.ndarray:
    Wi = np.rint(W * scale)
    if not np.allclose(Wi, W * scale, atol=1e-9):
        raise ValueError("W * scale must be integral")
    return Wi


def two_stage(W: np.ndarray, cost: np.ndarray, n: int, budget: float,
              scale: int = 1, time_limit: float = 5.0):
    """Min-max rule. Returns (x or None, SolveInfo).

    W * scale must be integral; the problem is solved on the scaled weights with
    an integer risk variable, so both stages are exact, and the risk is
    reported in the original units. time_limit is the total for both stages;
    stage 2 gets the remainder, with a floor of 0.5 s. A missing solution after
    a time limit is reported through the status codes and is not the same as
    proven infeasibility (status 2).
    """
    Wi = _integral(W, scale)
    R, m = Wi.shape
    A = np.zeros((R + 2, m + 1))
    A[0, :m] = 1.0
    A[1, :m] = cost
    A[2:, :m] = Wi
    A[2:, m] = -1.0
    lo = np.concatenate(([float(n), -np.inf], np.full(R, -np.inf)))
    hi = np.concatenate(([float(n), float(budget)], np.zeros(R)))
    cons = LinearConstraint(A, lo, hi)
    integrality = np.ones(m + 1)
    t_max = float(Wi.sum(axis=1).max()) if R else 0.0
    info = SolveInfo()

    c1 = np.zeros(m + 1)
    c1[m] = 1.0
    start = time.perf_counter()
    r1 = milp(c1, constraints=cons, integrality=integrality,
              bounds=Bounds(np.zeros(m + 1), np.concatenate((np.ones(m), [t_max]))),
              options={"time_limit": float(time_limit)})
    info.time1 = time.perf_counter() - start
    info.status1 = int(r1.status)
    if r1.x is None:
        return None, info
    x1 = np.round(r1.x[:m]).astype(int)
    cap = float((Wi @ x1).max())          # exact worst-scenario value of the stage-1 selection
    info.risk = cap / scale
    bound = _num(getattr(r1, "mip_dual_bound", None))
    info.risk_bound = None if bound is None else bound / scale
    info.risk_gap = _num(getattr(r1, "mip_gap", None))

    start = time.perf_counter()
    r2 = milp(np.concatenate((cost, [0.0])), constraints=cons, integrality=integrality,
              bounds=Bounds(np.zeros(m + 1), np.concatenate((np.ones(m), [cap]))),
              options={"time_limit": float(max(0.5, time_limit - info.time1))})
    info.time2 = time.perf_counter() - start
    info.status2 = int(r2.status)
    x = x1
    if r2.x is not None:
        x2 = np.round(r2.x[:m]).astype(int)
        if (int(x2.sum()) == n and float(cost @ x2) <= budget + 1e-9
                and float((Wi @ x2).max()) <= cap):
            x = x2
    info.fallback = x is x1
    return x, info


def cheapest_within(W: np.ndarray, cost: np.ndarray, n: int, budget: float,
                    cap: int, scale: int = 1, time_limit: float = 5.0):
    """Cap rule: cheapest n-subset within the budget with W x <= cap in every
    scenario. Returns (x or None, SolveInfo); None means that no set within the
    cap was found (status 2 proves that none exists)."""
    Wi = _integral(W, scale)
    R, m = Wi.shape
    info = SolveInfo(cap=int(cap))
    A = np.vstack([np.ones(m), cost, Wi])
    lo = np.concatenate(([float(n), -np.inf], np.full(R, -np.inf)))
    hi = np.concatenate(([float(n), float(budget)], np.full(R, float(cap) * scale)))
    start = time.perf_counter()
    r = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(m),
             bounds=Bounds(np.zeros(m), np.ones(m)), options={"time_limit": float(time_limit)})
    info.time1 = time.perf_counter() - start
    info.status1 = int(r.status)
    if r.x is None:
        return None, info
    x = np.round(r.x).astype(int)
    if not (int(x.sum()) == n and float(cost @ x) <= budget + 1e-9
            and float((Wi @ x).max()) <= float(cap) * scale):
        return None, info
    info.risk = float((Wi @ x).max()) / scale
    return x, info


def random_selection(rng: np.random.Generator, cost: np.ndarray, n: int,
                     budget: float, max_tries: int = 10_000):
    """B0: uniform n-subsets until one fits the budget. After max_tries the
    session is reported as a sampling failure, not as a retrieval failure."""
    m = len(cost)
    info = SolveInfo()
    for attempt in range(1, max_tries + 1):
        S = rng.choice(m, size=n, replace=False)
        if float(cost[S].sum()) <= budget + 1e-9:
            x = np.zeros(m, dtype=int)
            x[S] = 1
            info.tries = attempt
            return x, info
    info.tries = max_tries
    return None, info


def select(policy: str, g, D, label, cost, n: int, budget: float, G: int,
           k: Optional[int] = None, rng: Optional[np.random.Generator] = None,
           time_limit: float = 5.0, cache: Optional[dict] = None):
    """Run one policy on one observation. Returns (x or None, SolveInfo).

    cache, if given, must belong to a single observation. It keeps the min-max
    result per (information model, t), so the min-max policies and the
    fallbacks of all cap rules with the same model and t solve it only once.
    """
    spec = parse_policy(policy)
    if spec.mode == "random":
        if rng is None:
            raise ValueError("B0 needs a random generator")
        return random_selection(rng, cost, n, budget)
    W = risk_matrix(spec.kind, spec.t, g, D, label, G)
    scale = risk_scale(spec.kind, D)

    def minmax():
        key = (spec.kind, spec.t)
        if cache is not None and key in cache:
            x_mm, info_mm = cache[key]
            return x_mm, replace(info_mm, time1=0.0, time2=0.0)
        x_mm, info_mm = two_stage(W, cost, n, budget, scale=scale, time_limit=time_limit)
        if cache is not None:
            cache[key] = (x_mm, info_mm)
        return x_mm, info_mm

    if spec.mode == "minmax":
        return minmax()
    if k is None:
        raise ValueError("cap rules need k")
    x, info = cheapest_within(W, cost, n, budget, n - k - spec.s, scale=scale,
                              time_limit=time_limit)
    if x is not None:
        info.claimed = True
        return x, info
    info.claimed = False
    info.fallback = True
    x, fb = minmax()
    info.status2 = fb.status1
    info.time2 = fb.time1 + fb.time2
    info.risk = fb.risk
    return x, info
