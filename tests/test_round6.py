"""Round 6: nested observation channel, cost models, the propositions of the
12 December note (checked by enumeration), the runner additions and the
round-6 analysis.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ecp.generator import domain_ranking, make_network, observe_nested
from ecp.model import exposure, membership, one_hot, worst_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_round6 as a6  # noqa: E402

_saved_stdout = None


def setUpModule():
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


def run_sim_module():
    spec = importlib.util.spec_from_file_location("run_sim", ROOT / "scripts" / "run_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_instance(rng, m, G, max_d):
    g = rng.integers(0, G, size=m)
    D = []
    for i in range(m):
        d = int(rng.integers(1, max_d + 1))
        others = [x for x in range(G) if x != g[i]]
        D.append(frozenset([int(g[i])] + [int(x) for x in rng.choice(others, size=d - 1, replace=False)]))
    return g, tuple(D)


class TestNestedGenerator(unittest.TestCase):
    def setUp(self):
        self.net = make_network(np.random.default_rng(5), 64, 8, "skewed")

    def obs(self, amb, **kw):
        return observe_nested(np.random.default_rng(17), self.net, amb=amb, **kw)

    def test_levels_nest_and_keep_the_truth(self):
        levels = [0.0, 0.25, 0.375, 0.5, 0.75, 1.0]
        views = [self.obs(a) for a in levels]
        for a, v in zip(levels, views):
            self.assertEqual(v.n_ambiguous, int(round(a * 64)))
            self.assertEqual(sum(len(D) > 1 for D in v.D), v.n_ambiguous)
            self.assertTrue(all(int(self.net.g[i]) in D for i, D in enumerate(v.D)))
            self.assertTrue(all(len(D) in (1, 2, 3) for D in v.D))
        for lo, hi in zip(views, views[1:]):
            self.assertTrue(all(a <= b for a, b in zip(lo.D, hi.D)))

    def test_structures_share_providers_and_sizes(self):
        u, d = self.obs(0.5), self.obs(0.5, structure="dominant")
        self.assertEqual([len(x) for x in u.D], [len(x) for x in d.D])
        rank = domain_ranking(self.net.g, 8)
        for i, D in enumerate(d.D):
            own = int(self.net.g[i])
            expected = {own} | set([x for x in rank if x != own][: len(D) - 1])
            self.assertEqual(set(D), expected)

    def test_cheapest_providers_become_ambiguous_first(self):
        v = self.obs(0.25, order="cheap_first")
        amb = np.array([len(D) > 1 for D in v.D])
        self.assertLessEqual(self.net.cost[amb].max(), self.net.cost[~amb].min())

    def test_labels_are_candidates(self):
        v = self.obs(0.5)
        for i, D in enumerate(v.D):
            self.assertIn(int(v.label[i]), D)
            if len(D) == 1:
                self.assertEqual(int(v.label[i]), int(self.net.g[i]))

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            self.obs(0.5, structure="clustered")
        with self.assertRaises(ValueError):
            self.obs(0.5, order="expensive_first")
        with self.assertRaises(ValueError):
            self.obs(1.5)


class TestCostModels(unittest.TestCase):
    def test_default_is_unchanged(self):
        a = make_network(np.random.default_rng(3), 64, 8, "skewed")
        b = make_network(np.random.default_rng(3), 64, 8, "skewed", cost_model="uniform")
        np.testing.assert_array_equal(a.g, b.g)
        np.testing.assert_array_equal(a.cost, b.cost)

    def test_big_domain_is_cheaper_and_the_rest_is_kept(self):
        for dist in ("skewed", "balanced"):
            a = make_network(np.random.default_rng(4), 64, 8, dist)
            b = make_network(np.random.default_rng(4), 64, 8, dist, cost_model="big_cheap")
            np.testing.assert_array_equal(a.g, b.g)
            big = domain_ranking(a.g, 8)[0]
            sel = a.g == big
            np.testing.assert_array_equal(b.cost[sel], np.ceil(a.cost[sel] / 2))
            np.testing.assert_array_equal(b.cost[~sel], a.cost[~sel])
            self.assertLessEqual(b.cost[sel].max(), 3)

    def test_unknown_cost_model(self):
        with self.assertRaises(ValueError):
            make_network(np.random.default_rng(0), 16, 4, "balanced", cost_model="free")


class TestPropositions(unittest.TestCase):
    """Enumeration checks of the propositions in the 12 December note."""

    def test_exposure_values(self):
        for G in (4, 8, 16):
            for d in range(1, G + 1):
                self.assertAlmostEqual(exposure(d, G, 1), d / G)
            self.assertAlmostEqual(exposure(2, G, 2) - exposure(1, G, 2),
                                   math.comb(G - 2, 1) / math.comb(G, 2))
            self.assertEqual(exposure(G, G, 2), 1.0)

    def test_exposure_bound(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            g, D = random_instance(rng, 8, 5, 3)
            M = membership(D, 5)
            for S in itertools.combinations(range(8), 4):
                for t in (1, 2):
                    bound = sum(exposure(len(D[i]), 5, t) for i in S)
                    self.assertGreaterEqual(worst_loss(M[list(S)], t), math.ceil(bound - 1e-9))

    def test_zero_headroom_needs_exact_balanced_sets(self):
        rng = np.random.default_rng(12)
        found = 0
        for _ in range(40):
            g, D = random_instance(rng, 9, 4, 2)
            M = membership(D, 4)
            for S in itertools.combinations(range(9), 4):
                for t, cap in ((1, 1), (2, 2)):        # cap = n * t / G with n = 4, G = 4
                    if worst_loss(M[list(S)], t) <= cap:
                        found += 1
                        self.assertTrue(all(len(D[i]) == 1 for i in S))
                        self.assertEqual(sorted(next(iter(D[i])) for i in S), [0, 1, 2, 3])
        self.assertGreater(found, 0)

    def test_replacement_bound(self):
        rng = np.random.default_rng(13)
        for _ in range(10):
            g, D = random_instance(rng, 8, 4, 3)
            M = membership(D, 4)
            subsets = list(itertools.combinations(range(8), 4))
            for S0 in subsets[::5]:
                for S in subsets:
                    for t in (1, 2):
                        moved = len(set(S0) - set(S))
                        self.assertGreaterEqual(moved, worst_loss(M[list(S0)], t) - worst_loss(M[list(S)], t))

    def test_exact_information_limit(self):
        g = np.repeat(np.arange(3), 3)               # 3 domains with 3 providers each
        M = one_hot(g, 3)
        for n in (2, 4, 5):
            for t in (1, 2):
                best = min(worst_loss(M[list(S)], t) for S in itertools.combinations(range(9), n))
                self.assertEqual(best, t * (n // 3) + min(t, n % 3))

    def test_dependence_on_several_domains_has_the_same_worst_case(self):
        rng = np.random.default_rng(14)
        for _ in range(5):
            g, D = random_instance(rng, 3, 4, 3)
            S = [0, 1, 2]
            # provider i may depend on any non-empty T_i within D_i and fails when T_i meets A
            choices = [[set(c) for r in range(1, len(D[i]) + 1) for c in itertools.combinations(sorted(D[i]), r)]
                       for i in S]
            for t in (1, 2):
                worst = 0
                for Ts in itertools.product(*choices):
                    for A in itertools.combinations(range(4), t):
                        worst = max(worst, sum(1 for T in Ts if T & set(A)))
                self.assertEqual(worst, worst_loss(membership(D, 4)[S], t))


class TestRunnerRound6(unittest.TestCase):
    def setUp(self):
        self.rs = run_sim_module()

    def cond(self, **kw):
        c = {"name": "x", "m": 48, "G": 8, "n": 16, "k": 10, "dist": "skewed", "budget_pct": 100,
             "amb": 0.5, "full_unknown": 0.0, "wrong": 0.0, "wrong_mode": "random",
             "generator": "nested", "structure": "uniform", "order": "random", "cost_model": "uniform",
             "free_resolve": True, "features": True, "time_limit": 5.0,
             "policies": self.rs.expand_policies(["B0", {"rules": ["B3"], "t": [1, 2], "s": [0, 1, 2]},
                                                  "B4.t1s0", "B4.t2s0"])}
        c.update(kw)
        return c

    def test_grids_load(self):
        main = self.rs.load_grid(str(ROOT / "configs" / "dot6.json"))
        scale = self.rs.load_grid(str(ROOT / "configs" / "dot6_scale.json"))
        self.assertEqual(len(main), 25)
        self.assertEqual(len(scale), 6)
        self.assertEqual(sum(c["generator"] == "v1" for c in main), 2)
        self.assertTrue(all(c["networks"] == 5 and c["sessions"] == 20 for c in scale))

    def test_grid_validation(self):
        bad = [{"generator": "nested", "wrong": 0.1}, {"generator": "v1", "structure": "dominant"},
               {"cost_model": "free"}, {"generator": "v2"}]
        for extra in bad:
            grid = {"defaults": {k: v for k, v in self.cond().items() if k != "name"},
                    "conditions": [dict({"name": "c"}, **extra)]}
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "g.json"
                p.write_text(json.dumps(grid))
                with self.assertRaises(ValueError):
                    self.rs.load_grid(str(p))

    def test_task_is_deterministic_and_complete(self):
        c = self.cond()
        timing = {"time1", "time2", "free_time"}
        a = self.rs.run_task((c, 0, 1000, 3))
        b = self.rs.run_task((c, 0, 1000, 3))
        strip = lambda recs: [{k: v for k, v in r.items() if k not in timing} for r in recs]
        self.assertEqual(strip(a[2]), strip(b[2]))
        self.assertEqual(a[3], b[3])
        self.assertEqual(len(a[3]), 3)
        self.assertFalse(any("error" in r for r in a[2]))
        for r in a[2]:
            if r["policy"].startswith("B3.") and r["claimed"] is False:
                self.assertIn(r["free_status"], (0, 2))
            if r.get("selected"):
                self.assertTrue(0 <= r["outside_cheap"] <= 16)

    def test_v1_records_do_not_change(self):
        base = self.cond(generator="v1", amb=0.25, wrong=0.1, features=False, free_resolve=False)
        old = {k: v for k, v in base.items()
               if k not in ("generator", "structure", "order", "cost_model", "free_resolve", "features")}
        timing = {"time1", "time2"}
        strip = lambda recs: [{k: v for k, v in r.items() if k not in timing} for r in recs]
        self.assertEqual(strip(self.rs.run_task((base, 1, 1000, 2))[2]),
                         strip(self.rs.run_task((old, 1, 1000, 2))[2]))

    def test_levels_are_monotone(self):
        lo = self.rs.run_task((self.cond(amb=0.25), 0, 1000, 4))
        hi = self.rs.run_task((self.cond(amb=0.5), 0, 1000, 4))
        key = lambda r: (r["session"], r["policy"])
        A = {key(r): r for r in lo[2]}
        for r in hi[2]:
            if not r["policy"].startswith("B3."):
                continue
            a = A[key(r)]
            if r["claimed"]:
                self.assertTrue(a["claimed"])
                self.assertLessEqual(a["cost"], r["cost"] + 1e-9)
        for fa, fb in zip(lo[3], hi[3]):
            self.assertLessEqual(fa["Lobs2_cheap"], fb["Lobs2_cheap"] + 1e-9)
            self.assertLessEqual(fa["expo2_cheap"], fb["expo2_cheap"] + 1e-9)


class TestAnalysisRound6(unittest.TestCase):
    def test_bootstrap_mean_and_ratio(self):
        boot = a6.Boot([0, 1, 2, 3])
        est, lo, hi, n = boot.mean([(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)])
        self.assertEqual((est, lo, hi, n), (1.0, 1.0, 1.0, 4))
        r = boot.ratio_diff({0: 1, 1: 1, 2: 1, 3: 1}, {0: 2, 1: 2, 2: 2, 3: 2},
                            {0: 1, 1: 1, 2: 1, 3: 1}, {0: 4, 1: 4, 2: 4, 3: 4})
        self.assertAlmostEqual(r[0], 0.25)

    def test_acceptance_rows_use_the_true_domain_loss(self):
        rec = lambda claimed_, loss1, viol1: {"claimed": claimed_, "loss1": loss1, "loss2": 0, "n": 16, "k": 10,
                                              "viol1": viol1, "cost": 21.0, "cheap_n": 20.0}
        # the B1 placement loses 7 > 6 fragments when one true domain fails, but its own
        # worst case over the candidate sets does not certify it, so viol1 is False
        R = {"c": {(0, 0): {"B1.t1s0": rec(True, 7, False)}, (0, 1): {"B1.t1s0": rec(True, 6, False)},
                   (0, 2): {"B1.t1s0": rec(False, 9, False)}}}
        row = [r for r in a6.acceptance_rows(R) if r["rule"] == "B1.t1s0"][0]
        self.assertAlmostEqual(row["claimed"], 2 / 3)
        self.assertAlmostEqual(row["broke"], 0.5)
        self.assertAlmostEqual(row["cost"], 5.0)

    def test_short_domain_probability_by_enumeration(self):
        sizes = [3, 3, 2]
        dom = np.repeat(np.arange(3), sizes)
        for amb in range(0, 9):
            short = 0
            subsets = list(itertools.combinations(range(8), amb))
            for A in subsets:
                exact = np.bincount(np.delete(dom, list(A)), minlength=3)
                short += bool((exact < 2).any())
            self.assertAlmostEqual(a6.p_some_domain_short(sizes, amb, 2), short / len(subsets))

    def test_end_to_end_on_a_small_grid(self):
        grid = json.loads((ROOT / "configs" / "dot6.json").read_text())
        keep = {"A_bal_00", "A_bal_25u", "A_bal_50u", "A_bal_50d", "B_bal_rs8", "B_bal_rs12", "D_skw_w15r"}
        grid["conditions"] = [c for c in grid["conditions"] if c["name"] in keep]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "g.json").write_text(json.dumps(grid))
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            subprocess.run([sys.executable, str(ROOT / "scripts" / "run_sim.py"), "--grid", str(d / "g.json"),
                            "--seed-set", "dev", "--networks", "2", "--sessions", "3", "--workers", "1",
                            "--out", str(d / "main")], check=True, capture_output=True, env=env)
            res = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_round6.py"),
                                  "--main", str(d / "main"), "--out", str(d / "an")],
                                 check=True, capture_output=True, text=True, env=env)
            crit = json.loads((d / "an" / "criteria_round6.json").read_text())
            failing = {k: v for k, v in crit["checks"].items() if v and k != "time_limit_records"}
            self.assertEqual(failing, {}, res.stdout)
            self.assertTrue((d / "an" / "summary_round6.md").exists())
            self.assertTrue((d / "main" / "A_bal_25u.objects.jsonl.gz").exists())


if __name__ == "__main__":
    unittest.main()
