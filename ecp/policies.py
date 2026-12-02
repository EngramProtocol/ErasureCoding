"""Selection policies.

B0    random feasible set
B1    declared label: each provider counts only toward its declared domain
B2    expected count: each provider counts 1/|D[i]| toward every candidate domain
B3    worst case: each provider counts fully toward every candidate domain
B4    oracle: true domains, used only as a reference
B2t2, B3t2   the same information as B2 and B3, optimised for any two
             simultaneous domain failures instead of one

B1 to B4 and the t2 variants solve the same two-stage MILP:
  stage 1  minimise t subject to sum x = n, cost.x <= B, W x <= t
  stage 2  minimise cost.x subject to the same constraints and t <= t*
Rows of W are failure scenarios (single domains or domain pairs), columns are
providers. Stage 2 never trades risk for cost; no weighted mix of the two
objectives is used. B2 weights are scaled by lcm(|D[i]|) so that both stages
are pure integer programs and the stage-1 optimum is carried over exactly.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from functools import reduce
from math import gcd
from typing import Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .model import membership, one_hot, scenarios

POLICIES = {
    "B0": ("random", 1),
    "B1": ("label", 1),
    "B2": ("soft", 1),
    "B3": ("robust", 1),
    "B4": ("oracle", 1),
    "B2t2": ("soft", 2),
    "B3t2": ("robust", 2),
}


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
    status1: Optional[int] = None     # SciPy milp status, stage 1: 0 optimal, 1 limit reached, 2 infeasible
    status2: Optional[int] = None     # same for stage 2
    risk: Optional[float] = None      # worst-scenario value of the stage-1 selection, recomputed exactly
    risk_bound: Optional[float] = None
    risk_gap: Optional[float] = None
    time1: float = 0.0
    time2: float = 0.0
    fallback: bool = False            # stage 2 gave no usable solution, stage-1 selection kept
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


def two_stage(W: np.ndarray, cost: np.ndarray, n: int, budget: float,
              scale: int = 1, time_limit: float = 5.0):
    """Solve the two-stage MILP. Returns (x or None, SolveInfo).

    W * scale must be integral; the problem is solved on the scaled weights with
    an integer risk variable, so both stages are exact, and the risk is
    reported in the original units. time_limit is the total for both stages;
    stage 2 gets the remainder, with a floor of 0.5 s. A missing solution after
    a time limit is reported through the status codes and is not the same as
    proven infeasibility (status 2).
    """
    Wi = np.rint(W * scale)
    if not np.allclose(Wi, W * scale, atol=1e-9):
        raise ValueError("W * scale must be integral")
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
           rng: Optional[np.random.Generator] = None, time_limit: float = 5.0):
    """Run one policy on one observation. Returns (x or None, SolveInfo)."""
    kind, t = POLICIES[policy]
    if kind == "random":
        if rng is None:
            raise ValueError("B0 needs a random generator")
        return random_selection(rng, cost, n, budget)
    W = risk_matrix(kind, t, g, D, label, G)
    return two_stage(W, cost, n, budget, scale=risk_scale(kind, D), time_limit=time_limit)
