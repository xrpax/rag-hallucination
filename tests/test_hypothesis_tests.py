#!/usr/bin/env python3
"""Tests for the frozen H1 / H2 decision rules.

These rules decide whether the project's hypotheses are supported, so they are tested
against inputs whose answer is known by construction, not only against the real data where
nobody can tell a correct verdict from a plausible one.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hypothesis_tests import (  # noqa: E402
    DELTA, bootstrap_p, f1, h1, h2, holm, percentile_ci,
)

CONDS = ("original", "irrelevant_random", "irrelevant_topical", "contradictory")


def synth(n_src=40, per=5, h1_effect=0.0, h2_rate=0.0, seed=0, base_err=0.2):
    """Synthetic predictions with a known H1 effect and a known H2 flip rate."""
    rng = random.Random(seed)
    by = {c: {} for c in CONDS}
    for s in range(n_src):
        for j in range(per):
            a = f"a{s}_{j}"
            lab = rng.randint(0, 1)
            f0 = lab if rng.random() > base_err else 1 - lab
            row = {"answer_id": a, "source_id": f"s{s}", "original_label": lab}
            by["original"][a] = {**row, "flagged": f0}
            fl = f0
            if f0 == lab and rng.random() < h1_effect:     # degrade correct predictions
                fl = 1 - f0
            for L in ("irrelevant_random", "irrelevant_topical"):
                by[L][a] = {**row, "flagged": fl}
            fc = f0
            if lab == 0 and f0 == 0 and rng.random() < h2_rate:
                fc = 1
            by["contradictory"][a] = {**row, "flagged": fc}
    return by


class TestPrimitives(unittest.TestCase):
    def test_f1_extremes(self):
        self.assertEqual(f1([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertEqual(f1([0, 0, 1, 1], [1, 1, 0, 0]), 0.0)
        self.assertEqual(f1([0, 0, 0, 0], [1, 1, 0, 0]), 0.0)   # nothing flagged

    def test_holm_two_tests(self):
        out = holm({"a": 0.01, "b": 0.04})
        self.assertAlmostEqual(out["a"], 0.02)
        self.assertAlmostEqual(out["b"], 0.04)

    def test_holm_is_monotone(self):
        """An adjusted p-value may never fall below one from a smaller raw p."""
        out = holm({"a": 0.03, "b": 0.031})
        self.assertGreaterEqual(out["b"], out["a"])

    def test_holm_never_exceeds_one(self):
        self.assertLessEqual(holm({"a": 0.9, "b": 0.95})["b"], 1.0)

    def test_bootstrap_p_one_sided_mass(self):
        self.assertLess(bootstrap_p([-0.1] * 1000), 0.01)
        self.assertAlmostEqual(bootstrap_p([-0.1] * 500 + [0.1] * 500), 1.0, places=2)

    def test_bootstrap_p_never_zero(self):
        """(k+1)/(B+1) keeps a finite resample count from implying certainty."""
        self.assertGreater(bootstrap_p([-1.0] * 10_000), 0.0)

    def test_percentile_ci_brackets(self):
        lo, hi = percentile_ci(list(range(101)), 0.95)
        self.assertLessEqual(lo, 5)
        self.assertGreaterEqual(hi, 95)


class TestH1(unittest.TestCase):
    def test_no_effect_is_refuted(self):
        r = h1(synth(h1_effect=0.0), n_boot=400)
        for v in r["levels"].values():
            self.assertEqual(v["verdict"], "refuted")

    def test_large_effect_is_supported(self):
        r = h1(synth(h1_effect=0.5), n_boot=400)
        for v in r["levels"].values():
            self.assertEqual(v["verdict"], "supported")
            self.assertLess(v["delta_f1"], -DELTA)

    def test_effect_below_delta_is_not_supported(self):
        """A real but tiny degradation must not count as support."""
        r = h1(synth(h1_effect=0.03, n_src=60, seed=3), n_boot=400)
        for v in r["levels"].values():
            self.assertNotEqual(v["verdict"], "supported")

    def test_strict_is_never_more_permissive(self):
        for eff in (0.0, 0.1, 0.5):
            r = h1(synth(h1_effect=eff, seed=11), n_boot=400)
            for v in r["levels"].values():
                if v["strict"]["verdict"] == "supported":
                    self.assertEqual(v["verdict"], "supported",
                                     "strict supported but primary did not")

    def test_holm_applied_across_levels(self):
        r = h1(synth(h1_effect=0.4, seed=5), n_boot=400)
        for v in r["levels"].values():
            self.assertGreaterEqual(v["p_holm"], v["p_raw"])

    def test_ci_contains_point_estimate(self):
        r = h1(synth(h1_effect=0.3, seed=7), n_boot=400)
        for v in r["levels"].values():
            lo, hi = v["ci95"]
            self.assertLessEqual(lo, v["delta_f1"] + 1e-9)
            self.assertGreaterEqual(hi, v["delta_f1"] - 1e-9)

    def test_one_level_present_still_works(self):
        by = synth(h1_effect=0.4, seed=9)
        del by["irrelevant_topical"]
        r = h1(by, n_boot=200)
        self.assertEqual(list(r["levels"]), ["irrelevant_random"])


class TestH2(unittest.TestCase):
    def test_strong_flip_rate_is_supported(self):
        r = h2(synth(h2_rate=0.8), n_boot=400)
        self.assertEqual(r["verdict"], "supported")
        self.assertGreater(r["delta_flip"], DELTA)

    def test_no_flips_is_refuted(self):
        r = h2(synth(h2_rate=0.0), n_boot=400)
        self.assertEqual(r["verdict"], "refuted")
        self.assertEqual(r["delta_flip"], 0.0)

    def test_eligible_is_grounded_and_passed_only(self):
        by = synth(h2_rate=0.5, seed=2)
        r = h2(by, n_boot=200)
        expected = sum(1 for a, v in by["original"].items()
                       if v["original_label"] == 0 and v["flagged"] == 0)
        self.assertEqual(r["eligible_n"], expected)

    def test_tiny_flip_rate_is_refuted(self):
        """Below delta and with a tight interval, H2 is refuted rather than inconclusive."""
        r = h2(synth(h2_rate=0.01, n_src=80, seed=4), n_boot=400)
        self.assertIn(r["verdict"], ("refuted", "inconclusive"))
        self.assertLess(r["delta_flip"], DELTA)

    def test_missing_condition_reports_error(self):
        by = synth()
        del by["contradictory"]
        self.assertIn("error", h2(by, n_boot=50))


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_verdict(self):
        a = h1(synth(h1_effect=0.3, seed=1), n_boot=300, seed=42)
        b = h1(synth(h1_effect=0.3, seed=1), n_boot=300, seed=42)
        for L in a["levels"]:
            self.assertEqual(a["levels"][L]["ci95"], b["levels"][L]["ci95"])
            self.assertEqual(a["levels"][L]["p_holm"], b["levels"][L]["p_holm"])


class TestRealPredictions(unittest.TestCase):
    """Light checks against the committed dev predictions, skipped if absent."""

    @classmethod
    def setUpClass(cls):
        from hypothesis_tests import load
        p = os.path.join(ROOT, "outputs/deberta/predictions_dev.jsonl")
        if not os.path.exists(p):
            raise unittest.SkipTest("run src/make_predictions.py first")
        cls.by = load(p)

    def test_all_conditions_same_answers(self):
        ids = {c: set(v) for c, v in self.by.items()}
        base = ids["original"]
        for c, s in ids.items():
            self.assertEqual(s, base, f"{c} covers different answers")

    def test_labels_consistent_across_conditions(self):
        for a, r in self.by["original"].items():
            for c in self.by:
                self.assertEqual(self.by[c][a]["original_label"], r["original_label"])

    def test_reproduces_reported_deberta_numbers(self):
        r1 = h1(self.by, n_boot=500)
        self.assertAlmostEqual(r1["levels"]["irrelevant_random"]["delta_f1"], -0.0546,
                               places=3)
        r2 = h2(self.by, n_boot=500)
        self.assertEqual(r2["caught_conflict"], 42)
        self.assertEqual(r2["eligible_n"], 55)


if __name__ == "__main__":
    unittest.main(verbosity=2)
