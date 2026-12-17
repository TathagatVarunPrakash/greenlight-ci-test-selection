"""GreenLight tests. Run: PYTHONPATH=src python -m unittest discover -s tests"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greenlight.data import FEATURES, FORBIDDEN_FEATURES, generate_history, temporal_split
from greenlight.model import train_and_evaluate
from greenlight.selection import (
    evaluate_policy, greenlight_order, quarantine_list, select_greenlight,
)


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_history(n_commits=260, n_tests=220, seed=123)

    def test_determinism(self):
        again = generate_history(n_commits=260, n_tests=220, seed=123)
        self.assertTrue((self.df["failed"].to_numpy() == again["failed"].to_numpy()).all())
        self.assertAlmostEqual(self.df["test_recent_failure_rate"].sum(),
                               again["test_recent_failure_rate"].sum())

    def test_shape_and_failure_rate(self):
        self.assertEqual(len(self.df), 260 * 220)
        rate = self.df["failed"].mean()
        self.assertGreater(rate, 0.005)
        self.assertLess(rate, 0.10)  # failures are rare, as in real CI

    def test_covering_tests_fail_more(self):
        covering = self.df[self.df["covers_changed_file"] > 0]["failed"].mean()
        other = self.df[self.df["covers_changed_file"] == 0]["failed"].mean()
        self.assertGreater(covering, 2 * other)

    def test_no_leakage_features(self):
        self.assertTrue(FORBIDDEN_FEATURES.isdisjoint(FEATURES))
        self.assertNotIn("failed", FEATURES)
        for col in FEATURES:
            self.assertIn(col, self.df.columns)

    def test_history_features_use_past_only(self):
        # First commit has no history: estimates must be the priors.
        first = self.df[self.df["commit_id"] == 0]
        self.assertTrue((first["test_recent_failure_rate"] == 0.02).all())
        self.assertTrue((first["last_run_failed"] == 0).all())

    def test_temporal_split_no_overlap(self):
        train, test = temporal_split(self.df, train_frac=0.7)
        self.assertTrue(set(train["commit_id"]).isdisjoint(set(test["commit_id"])))
        self.assertLess(train["commit_id"].max(), test["commit_id"].min())
        self.assertEqual(len(train) + len(test), len(self.df))


class TestModelAndSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = generate_history(n_commits=320, n_tests=260, seed=42)
        cls.train, cls.test = temporal_split(df, train_frac=0.7)
        cls.result = train_and_evaluate(cls.train, cls.test, seed=42)
        cls.p = cls.result["test_predictions"]

    def test_probabilities_in_range_and_calibrated_sanity(self):
        self.assertTrue(((self.p >= 0) & (self.p <= 1)).all())
        # mean predicted probability should be in the same ballpark as
        # the actual failure rate (not off by an order of magnitude)
        actual = self.test["failed"].mean()
        self.assertGreater(self.p.mean(), actual / 3)
        self.assertLess(self.p.mean(), actual * 3)

    def test_model_beats_chance_pr_auc(self):
        best = self.result["models"][self.result["selected_model"]]["held_out"]
        self.assertGreater(best["roc_auc"], 0.70)
        self.assertGreater(best["pr_auc"], 2 * self.test["failed"].mean())

    def test_selection_respects_budget(self):
        group = self.test[self.test["commit_id"] == self.test["commit_id"].iloc[0]]
        p = self.p[:len(group)]
        for budget in (0.10, 0.20, 0.30):
            sel = select_greenlight(group, p, budget)
            used = group["duration_s"].to_numpy()[sel].sum()
            self.assertLessEqual(used, budget * group["duration_s"].sum() + 1e-9)

    def test_fallback_only_adds(self):
        group = self.test[self.test["commit_id"] == self.test["commit_id"].iloc[0]]
        p = self.p[:len(group)]
        plain = select_greenlight(group, p, 0.20, fallback=False)
        with_fb = select_greenlight(group, p, 0.20, fallback=True)
        self.assertTrue((with_fb | plain == with_fb).all())

    def test_recall_beats_random_and_heuristic(self):
        for budget in (0.10, 0.20):
            gl = evaluate_policy(self.test, self.p, budget, "greenlight")
            rnd = evaluate_policy(self.test, self.p, budget, "random")
            heur = evaluate_policy(self.test, self.p, budget, "changed_files")
            self.assertGreater(gl["failure_recall"], rnd["failure_recall"] + 0.15)
            self.assertGreater(gl["failure_recall"], heur["failure_recall"])

    def test_flaky_downweighting(self):
        # Two identical tests except flakiness: the stable one ranks first.
        group = self.test[self.test["commit_id"] == self.test["commit_id"].iloc[0]].copy()
        group = group.iloc[:2].copy()
        group["duration_s"] = [10.0, 10.0]
        group["test_flakiness_estimate"] = [0.0, 0.40]
        order = greenlight_order(group, np.array([0.20, 0.20]))
        self.assertEqual(order[0], 0)

    def test_quarantine_list(self):
        df = generate_history(n_commits=200, n_tests=200, seed=5)
        q = quarantine_list(df, min_runs=100, flake_threshold=0.03)
        for entry in q:
            self.assertGreaterEqual(entry["flakiness_estimate"], 0.03)
            self.assertGreaterEqual(entry["runs"], 100)


class TestCLI(unittest.TestCase):
    def test_select_on_sample(self):
        sample = ROOT / "examples" / "commit.json"
        self.assertTrue(sample.exists(), "examples/commit.json missing")
        proc = subprocess.run(
            [sys.executable, "-m", "greenlight.cli", "select",
             "--input", str(sample), "--budget", "0.2"],
            capture_output=True, text=True, cwd=ROOT,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        out = json.loads(proc.stdout)
        self.assertLessEqual(out["selected_time_s"], 0.2 * out["suite_time_s"] + 0.2)
        self.assertGreater(out["n_selected"], 0)
        for entry in out["selected"]:
            self.assertGreaterEqual(entry["p_fail"], 0)
            self.assertLessEqual(entry["p_fail"], 1)

    def test_generate_small(self):
        proc = subprocess.run(
            [sys.executable, "-m", "greenlight.cli", "generate",
             "--out", "/tmp/greenlight_sample_test.csv",
             "--commits", "10", "--tests", "30"],
            capture_output=True, text=True, cwd=ROOT,
            env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("300", proc.stdout)


if __name__ == "__main__":
    unittest.main()
