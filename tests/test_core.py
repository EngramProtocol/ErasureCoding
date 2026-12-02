"""Correctness checks on small instances, verified by exhaustive enumeration.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from ecp.evaluate import evaluate
from ecp.generator import budget, make_network, observe
from ecp.model import exposures, membership, scenarios, worst_loss
from ecp.policies import (cheapest_within, parse_policy, random_selection, risk_matrix,
                          risk_scale, select, two_stage)

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("label", "soft", "robust", "oracle")
_saved_stdout = None


def setUpModule():
    # Some HiGHS builds print debug lines on the C-level stdout; unittest reports on stderr.
    global _saved_stdout
    sys.stdout.flush()
    _saved_stdout = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)


def tearDownModule():
    sys.stdout.flush()
    os.dup2(_saved_stdout, 1)
    os.close(_saved_stdout)


def random_instance(rng, m=9, G=4, n=5, max_size=3, truthful=True):
    """Small instance: true domains, candidate sets of size 1..max_size, labels, costs."""
    g = rng.integers(0, G, size=m)
    D = []
    for i in range(m):
        size = int(rng.integers(1, max_size + 1))
        others = [d for d in range(G) if d != g[i]]
        extra = set(int(x) for x in rng.choice(others, size=size - 1, replace=False))
        if truthful:
            D.append(frozenset({int(g[i])} | extra))
        else:
            D.append(frozenset(extra) if extra else frozenset({int(g[i])}))
    label = np.array([int(rng.choice(sorted(Di))) for Di in D])
    cost = rng.integers(1, 6, size=m).astype(float)
    B = float(math.ceil(n * cost.mean()))
    B = max(B, float(np.sort(cost)[:n].sum()))
    return g, D, label, cost, B


def brute_force(W, cost, n, B):
    """Smallest worst-scenario value over feasible n-subsets, then the cheapest
    subset attaining it."""
    m = W.shape[1]
    best_risk, best_cost = math.inf, math.inf
    feasible = []
    for S in itertools.combinations(range(m), n):
        S = list(S)
        c = float(cost[S].sum())
        if c > B + 1e-9:
            continue
        r = float(W[:, S].sum(axis=1).max())
        feasible.append((r, c))
        best_risk = min(best_risk, r)
    for r, c in feasible:
        if r <= best_risk + 1e-9:
            best_cost = min(best_cost, c)
    return best_risk, best_cost


def all_assignments(S, D):
    return itertools.product(*[sorted(D[i]) for i in S])


class TestTenProviderExample(unittest.TestCase):
    """Example with 10 providers and domains A, B, C (0, 1, 2), RS(6,4)."""

    D = [frozenset(s) for s in ({0}, {0}, {0, 1}, {0, 1}, {0, 2}, {0, 2}, {1}, {1}, {2}, {2})]
    g = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])
    label = np.array([0, 0, 1, 1, 2, 2, 1, 1, 2, 2])
    cost = np.ones(10)

    def test_worst_case_policy_picks_the_safe_set(self):
        x, info = select("B3", self.g, self.D, self.label, self.cost, 6, 6.0, 3)
        self.assertEqual(sorted(np.flatnonzero(x).tolist()), [0, 1, 6, 7, 8, 9])
        self.assertEqual(round(info.risk), 2)
        res = evaluate(x, self.g, self.D, self.cost, 6, 4, 6.0, 3)
        self.assertEqual(res["loss1"], 2)
        self.assertTrue(res["cert1"])
        self.assertFalse(res["any_fail1"])

    def test_tied_optima_per_policy(self):
        # number of 6-sets attaining each policy's optimum, and how many of them are safe
        expected = {"label": (36, 1), "soft": (13, 1), "robust": (1, 1)}
        for kind, (n_opt, n_safe) in expected.items():
            W = risk_matrix(kind, 1, self.g, self.D, self.label, 3)
            vals = {S: W[:, list(S)].sum(axis=1).max() for S in itertools.combinations(range(10), 6)}
            best = min(vals.values())
            opt = [S for S, v in vals.items() if v <= best + 1e-9]
            safe = [S for S in opt if np.bincount(self.g[list(S)], minlength=3).max() <= 2]
            self.assertEqual((len(opt), len(safe)), (n_opt, n_safe), kind)

    def test_label_balanced_set_loses_everything(self):
        x = np.zeros(10, dtype=int)
        x[:6] = 1
        res = evaluate(x, self.g, self.D, self.cost, 6, 4, 6.0, 3)
        self.assertEqual(res["loss1"], 6)
        self.assertTrue(res["any_fail1"])
        self.assertFalse(res["cert1"])


class TestMilpAgainstEnumeration(unittest.TestCase):
    def test_two_stage_matches_brute_force(self):
        rng = np.random.default_rng(1)
        n, G = 5, 4
        for case in range(60):
            g, D, label, cost, B = random_instance(rng, G=G, n=n)
            for kind in KINDS:
                for t in (1, 2):
                    W = risk_matrix(kind, t, g, D, label, G)
                    x, info = two_stage(W, cost, n, B, scale=risk_scale(kind, D))
                    self.assertIsNotNone(x, (case, kind, t))
                    self.assertEqual(int(x.sum()), n)
                    self.assertLessEqual(float(cost[x == 1].sum()), B + 1e-9)
                    best_risk, best_cost = brute_force(W, cost, n, B)
                    risk = float((W @ x).max())
                    self.assertAlmostEqual(risk, best_risk, places=6, msg=(case, kind, t))
                    self.assertAlmostEqual(float(cost[x == 1].sum()), best_cost, places=6, msg=(case, kind, t))
                    self.assertEqual(info.status1, 0)
                    self.assertEqual(info.status2, 0)


class TestWorstCase(unittest.TestCase):
    def test_exact_over_all_assignments(self):
        rng = np.random.default_rng(2)
        G, n = 4, 5
        for case in range(120):
            _, D, _, _, _ = random_instance(rng, m=n, G=G, n=n)
            S = list(range(n))
            M = membership(D, G)
            for t in (1, 2):
                realised = 0
                for assign in all_assignments(S, D):
                    counts = np.bincount(np.array(assign), minlength=G)
                    realised = max(realised, max(int(sum(counts[list(T)])) for T in scenarios(G, t)))
                self.assertEqual(worst_loss(M[S], t), realised, (case, t))

    def test_certificate_is_sound(self):
        rng = np.random.default_rng(3)
        G, n, k = 4, 5, 3
        checked = 0
        for _ in range(200):
            _, D, _, _, _ = random_instance(rng, m=n, G=G, n=n)
            S = list(range(n))
            for t in (1, 2):
                if worst_loss(membership(D, G)[S], t) > n - k:
                    continue
                checked += 1
                for assign in all_assignments(S, D):
                    counts = np.bincount(np.array(assign), minlength=G)
                    for T in scenarios(G, t):
                        self.assertGreaterEqual(n - int(sum(counts[list(T)])), k)
        self.assertGreater(checked, 0)

    def test_monotone_when_candidate_sets_grow(self):
        rng = np.random.default_rng(4)
        G, n = 4, 5
        for case in range(60):
            g, D, label, cost, B = random_instance(rng, G=G, n=n, max_size=2)
            grown = list(D)
            for i in rng.choice(len(D), size=3, replace=False):
                missing = [d for d in range(G) if d not in grown[i]]
                if missing:
                    grown[i] = frozenset(grown[i] | {int(rng.choice(missing))})
            for t in (1, 2):
                _, before = select("B3" if t == 1 else "B3t2", g, D, label, cost, n, B, G)
                _, after = select("B3" if t == 1 else "B3t2", g, grown, label, cost, n, B, G)
                self.assertGreaterEqual(round(after.risk), round(before.risk), (case, t))

    def test_full_ignorance_gives_n(self):
        G, n = 8, 16
        D = [frozenset(range(G))] * n
        M = membership(D, G)
        self.assertEqual(worst_loss(M, 1), n)
        self.assertEqual(worst_loss(M, 2), n)

    def test_wrong_sets_add_at_most_f(self):
        rng = np.random.default_rng(5)
        G, n = 4, 5
        for _ in range(200):
            g, D, _, _, _ = random_instance(rng, m=n, G=G, n=n, truthful=False)
            S = list(range(n))
            f = sum(1 for i in S if g[i] not in D[i])
            counts = np.bincount(g[S], minlength=G)
            M = membership(D, G)[S]
            for t in (1, 2):
                realised = max(int(sum(counts[list(T)])) for T in scenarios(G, t))
                self.assertLessEqual(realised, worst_loss(M, t) + f)

    def test_pair_worst_case_below_sum_of_two_largest(self):
        rng = np.random.default_rng(6)
        for _ in range(200):
            _, D, _, _, _ = random_instance(rng, m=8, G=6, n=8)
            M = membership(D, 6)
            L = np.sort(exposures(M))[::-1]
            self.assertLessEqual(worst_loss(M, 2), int(L[0] + L[1]))


class TestGenerator(unittest.TestCase):
    def test_truth_is_a_candidate_without_misspecification(self):
        rng = np.random.default_rng(7)
        net = make_network(rng, 64, 8, "balanced")
        obs = observe(rng, net, amb=0.5)
        self.assertTrue(all(int(net.g[i]) in obs.D[i] for i in range(64)))
        sizes = [len(Di) for Di in obs.D]
        self.assertEqual(sum(s > 1 for s in sizes), obs.n_ambiguous)
        self.assertTrue(all(s in (1, 2, 3) for s in sizes))
        self.assertTrue(all(int(obs.label[i]) in obs.D[i] for i in range(64)))

    def test_full_unknown(self):
        rng = np.random.default_rng(8)
        net = make_network(rng, 64, 8, "skewed")
        obs = observe(rng, net, full_unknown=0.1)
        self.assertEqual(sum(len(Di) == 8 for Di in obs.D), obs.n_unknown)
        self.assertEqual(obs.n_unknown, 6)

    def test_misspecification(self):
        for mode in ("random", "concentrated"):
            rng = np.random.default_rng(9)
            net = make_network(rng, 64, 8, "skewed")
            obs = observe(rng, net, amb=0.25, wrong=0.15, wrong_mode=mode)
            wrong = [i for i in range(64) if int(net.g[i]) not in obs.D[i]]
            self.assertEqual(len(wrong), obs.n_wrong)
            self.assertEqual(obs.n_wrong, 10)
            self.assertTrue(all(int(obs.label[i]) in obs.D[i] for i in range(64)))
            if mode == "concentrated":
                self.assertEqual({int(net.g[i]) for i in wrong}, {0})

    def test_concentrated_capped_by_pool(self):
        rng = np.random.default_rng(10)
        net = make_network(rng, 64, 8, "balanced")
        obs = observe(rng, net, wrong=0.15, wrong_mode="concentrated")
        self.assertEqual(obs.n_wrong, 8)

    def test_skewed_distribution(self):
        net = make_network(np.random.default_rng(11), 64, 8, "skewed")
        counts = np.bincount(net.g, minlength=8)
        self.assertEqual(counts[0], 32)
        self.assertLessEqual(counts[1:].max() - counts[1:].min(), 1)

    def test_budget(self):
        rng = np.random.default_rng(12)
        for _ in range(100):
            cost = rng.integers(1, 6, size=64).astype(float)
            full = budget(cost, 16, 100)
            low = budget(cost, 16, 80)
            self.assertEqual(full, max(math.ceil(16 * cost.mean() - 1e-9), np.sort(cost)[:16].sum()))
            self.assertLessEqual(low, full)
            self.assertGreaterEqual(low, np.sort(cost)[:16].sum())

    def test_random_policy_respects_budget(self):
        rng = np.random.default_rng(13)
        cost = rng.integers(1, 6, size=64).astype(float)
        B = budget(cost, 16, 100)
        for _ in range(50):
            x, info = random_selection(rng, cost, 16, B)
            self.assertIsNotNone(x)
            self.assertEqual(int(x.sum()), 16)
            self.assertLessEqual(float(cost[x == 1].sum()), B)


class TestCapRules(unittest.TestCase):
    def test_parse_policy(self):
        self.assertEqual(parse_policy("B0").mode, "random")
        self.assertEqual(parse_policy("B3"), parse_policy("B3t1"))
        spec = parse_policy("B2.t2s3")
        self.assertEqual((spec.mode, spec.kind, spec.t, spec.s), ("cap", "soft", 2, 3))
        spec = parse_policy("B3t2")
        self.assertEqual((spec.mode, spec.kind, spec.t), ("minmax", "robust", 2))
        for bad in ("B5", "B3.t3s0", "B3.t1", "X"):
            with self.assertRaises(ValueError):
                parse_policy(bad)

    def test_cheapest_within_matches_brute_force(self):
        rng = np.random.default_rng(14)
        n, k, G = 5, 3, 4
        infeasible_seen = 0
        for case in range(40):
            g, D, label, cost, B = random_instance(rng, G=G, n=n)
            for kind in KINDS:
                for t in (1, 2):
                    W = risk_matrix(kind, t, g, D, label, G)
                    for s in (0, 1, 2):
                        cap = n - k - s
                        best = math.inf
                        for S in itertools.combinations(range(len(cost)), n):
                            S = list(S)
                            if cost[S].sum() <= B + 1e-9 and W[:, S].sum(axis=1).max() <= cap + 1e-9:
                                best = min(best, float(cost[S].sum()))
                        x, info = cheapest_within(W, cost, n, B, cap, scale=risk_scale(kind, D))
                        if best == math.inf:
                            infeasible_seen += 1
                            self.assertIsNone(x, (case, kind, t, s))
                            self.assertEqual(info.status1, 2)
                        else:
                            self.assertIsNotNone(x, (case, kind, t, s))
                            self.assertAlmostEqual(float(cost @ x), best, places=6)
                            self.assertLessEqual(float((W @ x).max()), cap + 1e-9)
        self.assertGreater(infeasible_seen, 0)

    def test_unmet_cap_falls_back_to_minmax(self):
        # every provider may lie in domain 0, so no 3-set keeps the count of domain 0 at 1 or less
        D = [frozenset({0, d}) for d in (1, 2, 3, 1, 2, 3)]
        g = np.array([1, 2, 3, 1, 2, 3])
        label = np.array([1, 2, 3, 1, 2, 3])
        cost = np.ones(6)
        x, info = select("B3.t1s0", g, D, label, cost, 3, 3.0, 4, k=2)
        self.assertFalse(info.claimed)
        self.assertTrue(info.fallback)
        self.assertEqual(info.status1, 2)
        self.assertEqual(int(x.sum()), 3)
        x, info = select("B1.t1s0", g, D, label, cost, 3, 3.0, 4, k=2)
        self.assertTrue(info.claimed)

    def test_claimed_worst_case_sets_keep_the_margin(self):
        rng = np.random.default_rng(15)
        G, n, k = 4, 5, 2
        checked = 0
        for _ in range(60):
            g, D, label, cost, B = random_instance(rng, m=8, G=G, n=n)
            for t in (1, 2):
                for s in (0, 1):
                    x, info = select(f"B3.t{t}s{s}", g, D, label, cost, n, B, G, k=k)
                    if not info.claimed:
                        continue
                    checked += 1
                    S = list(np.flatnonzero(x))
                    for assign in all_assignments(S, D):
                        counts = np.bincount(np.array(assign), minlength=G)
                        for T in scenarios(G, t):
                            self.assertLessEqual(int(sum(counts[list(T)])), n - k - s)
        self.assertGreater(checked, 0)


class TestRunner(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location("run_sim", ROOT / "scripts" / "run_sim.py")
        run_sim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_sim)
        return run_sim

    def test_tasks_are_deterministic(self):
        run_sim = self._module()
        policies = ["B0", "B1", "B2", "B3", "B4", "B2t2", "B3t2",
                    {"rules": ["B1", "B2", "B3"], "t": [1, 2], "s": [0, 2]}, "B4.t1s0"]
        cond = {"name": "t", "m": 32, "G": 8, "n": 16, "k": 10, "dist": "skewed",
                "budget_pct": 100, "amb": 0.5, "full_unknown": 0.0, "wrong": 0.1,
                "wrong_mode": "random", "policies": run_sim.expand_policies(policies),
                "time_limit": 5.0}
        timing = {"time1", "time2"}
        first = run_sim.run_task((cond, 0, 1000, 3))[2]
        second = run_sim.run_task((cond, 0, 1000, 3))[2]
        strip = lambda recs: [{k: v for k, v in r.items() if k not in timing} for r in recs]
        self.assertEqual(strip(first), strip(second))
        self.assertTrue(all(r["selected"] and r["valid"] for r in first))
        self.assertEqual(len(first), 3 * len(cond["policies"]))
        self.assertTrue(all(len(r["sel"]) == 16 for r in first))

    def test_gzip_output_is_byte_stable(self):
        run_sim = self._module()
        import tempfile
        blobs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "x.jsonl.gz"
                raw, gz = run_sim.open_gz(path)
                gz.write(b'{"a": 1}\n')
                gz.close()
                raw.close()
                blobs.append(path.read_bytes())
        self.assertEqual(blobs[0], blobs[1])


if __name__ == "__main__":
    unittest.main()
