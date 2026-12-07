"""Tests for the paper analysis (scripts/analyze_paper.py) on small synthetic arrays."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_paper as ap  # noqa: E402


def group(nets, claimed, fail, cost, c0=None, status=None, selected=None):
    n = len(nets)
    return {"net": np.asarray(nets), "session": np.arange(n), "claimed": np.asarray(claimed, bool),
            "selected": np.ones(n, bool) if selected is None else np.asarray(selected, bool),
            "status1": np.where(np.asarray(claimed, bool), 0, 2) if status is None else np.asarray(status),
            "cost": np.asarray(cost, float), "c0": np.full(n, 10.0) if c0 is None else np.asarray(c0, float),
            "fail": np.asarray(fail, bool), "combo": np.asarray(fail, float) / 8, "ms": np.ones(n),
            "m": np.full(n, 64), "group": np.array(["E2"] * n)}


class TestMetrics(unittest.TestCase):
    def test_denominators_separate_certified_and_fallback(self):
        g = group(nets=[0, 0, 1, 1, 2, 2], claimed=[1, 1, 1, 0, 0, 1], fail=[0, 1, 0, 1, 0, 0],
                  cost=[11, 12, 11, 15, 14, 13])
        m = ap.metrics_for(g, ap.NetBoot(g["net"], np.random.default_rng(0)))
        self.assertEqual((m["requested"], m["certified"], m["rejected"], m["unresolved"]), (6, 4, 2, 0))
        self.assertAlmostEqual(m["coverage"], 4 / 6)
        self.assertAlmostEqual(m["violation"], 1 / 4)          # among certified only
        self.assertAlmostEqual(m["correct"], 3 / 6)            # over all requested
        self.assertAlmostEqual(m["fallback_loss"], 1 / 2)
        self.assertAlmostEqual(m["deploy_loss"], 2 / 6)
        self.assertAlmostEqual(m["cost_cert"], np.mean([0.1, 0.2, 0.1, 0.3]))
        self.assertAlmostEqual(m["cost_fallback"], np.mean([0.5, 0.4]))
        self.assertLessEqual(m["coverage_lo"], m["coverage"])
        self.assertGreaterEqual(m["coverage_hi"], m["coverage"])

    def test_unresolved_is_not_counted_as_rejected(self):
        g = group(nets=[0, 1], claimed=[0, 0], fail=[0, 0], cost=[12, 12], status=[1, 2])
        m = ap.metrics_for(g, ap.NetBoot(g["net"], np.random.default_rng(0)))
        self.assertEqual((m["rejected"], m["unresolved"]), (1, 1))


class TestCostSplit(unittest.TestCase):
    def test_pairs_only_objects_certified_by_both(self):
        b3 = group(nets=[0, 0, 1, 1], claimed=[1, 1, 1, 0], fail=[0] * 4, cost=[14, 13, 12, 20])
        b4 = group(nets=[0, 0, 1, 1], claimed=[1, 0, 1, 1], fail=[0] * 4, cost=[12, 11, 11, 11])
        sp = ap.cost_split(b3, b4, np.random.default_rng(0))
        self.assertEqual((sp["paired"], sp["nest_violations"]), (2, 0))
        self.assertAlmostEqual(sp["protection"], np.mean([0.2, 0.1]))
        self.assertAlmostEqual(sp["uncertainty"], np.mean([0.2, 0.1]))
        self.assertAlmostEqual(sp["total"], sp["protection"] + sp["uncertainty"])

    def test_nesting_violation_is_reported(self):
        b3 = group(nets=[0], claimed=[1], fail=[0], cost=[11])
        b4 = group(nets=[0], claimed=[1], fail=[0], cost=[12])
        self.assertEqual(ap.cost_split(b3, b4, np.random.default_rng(0))["nest_violations"], 1)


class TestLabels(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(ap.label("E2_skw_a50"), "skewed, 50% ambiguous")
        self.assertEqual(ap.label("E3_skw_w15c"), "skewed, 15% wrong, concentrated")
        self.assertEqual(ap.label("E4_rs32"), "skewed 50%, RS(32,20)")
        self.assertEqual(ap.rule_of("B3.t2s1"), ("B3", 2, 1))
        self.assertIsNone(ap.rule_of("B3"))


if __name__ == "__main__":
    unittest.main()
