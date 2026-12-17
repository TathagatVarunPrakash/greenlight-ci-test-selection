"""Seeded synthetic CI-history generator for GreenLight.

IMPORTANT: all data produced here is SYNTHETIC. It imitates the structure of
a real CI system (modules, files, a test-coverage graph, commits, flaky
tests) so the modelling and selection policy can be built and evaluated
end-to-end, but it is not data from any real repository. See the README
model card for what real data would replace it.

Latent failure model (the "ground truth" the ML model must discover):
  P(test fails on commit) rises when
    * the commit changes files the test covers (strongest signal),
    * the commit changes other files in modules the test covers,
    * churn is large, the author is inexperienced, the module is risky,
  plus an independent flaky-failure term: flaky tests fail at their own
  flake rate regardless of the change.

Leakage discipline: every feature in FEATURES is knowable *before* the
tests run -- commit metadata, the coverage graph, and history statistics
computed only from earlier commits. The outcome (``failed``) and latent
quantities (``true_flake_rate``, module risk) are never features; a unit
test enforces this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Features available before running any test on a commit.
FEATURES = [
    # commit-level
    "n_files_changed",
    "log_churn_lines",
    "author_experience_years",
    "author_recent_failure_rate",
    "commit_hour",
    "is_weekend",
    # change <-> test overlap (from the coverage graph)
    "covers_changed_file",
    "n_changed_files_covered",
    "covers_changed_module",
    "frac_of_coverage_changed",
    # test history (past commits only)
    "test_recent_failure_rate",
    "test_failure_rate_all",
    "test_flakiness_estimate",
    "runs_since_last_failure",
    "last_run_failed",
    "module_recent_failure_rate",
    # test static properties
    "log_duration_s",
    "test_age_days",
    "coverage_size_files",
    "n_modules_covered",
]

# Columns that must never be used as features (outcome / latent truth).
FORBIDDEN_FEATURES = {"failed", "true_flake_rate", "module_risk", "is_flaky_true"}


def generate_history(
    n_commits: int = 700,
    n_tests: int = 500,
    n_modules: int = 24,
    files_per_module: int = 8,
    n_authors: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate one row per (commit, test) pair, in chronological order."""
    rng = np.random.default_rng(seed)
    n_files = n_modules * files_per_module
    file_module = np.repeat(np.arange(n_modules), files_per_module)

    # ---- latent codebase structure (never given to the model) ----
    module_risk = rng.beta(2.0, 5.0, size=n_modules)          # 0..1
    file_hotness = rng.gamma(1.5, 1.0, size=n_files)
    file_hotness /= file_hotness.mean()

    # ---- tests: coverage graph, duration, flakiness ----
    test_modules: list[np.ndarray] = []
    test_file_matrix = np.zeros((n_tests, n_files), dtype=bool)
    test_module_matrix = np.zeros((n_tests, n_modules), dtype=bool)
    for t in range(n_tests):
        k = int(rng.choice([1, 1, 2, 2, 3]))
        mods = rng.choice(n_modules, size=k, replace=False)
        test_modules.append(mods)
        test_module_matrix[t, mods] = True
        for m in mods:
            files = np.where(file_module == m)[0]
            covered = rng.choice(files, size=int(rng.integers(3, files_per_module + 1)),
                                 replace=False)
            test_file_matrix[t, covered] = True
    coverage_size = test_file_matrix.sum(axis=1)
    n_mods_covered = test_module_matrix.sum(axis=1)
    duration_s = np.clip(rng.lognormal(mean=np.log(8.0), sigma=0.9, size=n_tests),
                         0.5, 240.0)
    is_flaky = rng.random(n_tests) < 0.15
    true_flake_rate = np.where(is_flaky,
                               rng.uniform(0.03, 0.15, size=n_tests),
                               rng.uniform(0.0005, 0.008, size=n_tests))
    test_sensitivity = rng.uniform(0.5, 1.5, size=n_tests)
    test_birth_day = rng.uniform(-300, 0, size=n_tests)  # age at day 0

    # ---- authors ----
    author_exp = rng.uniform(0.2, 12.0, size=n_authors)

    # ---- running history state (past commits only) ----
    test_runs = np.zeros(n_tests)
    test_fails = np.zeros(n_tests)
    test_ema_fail = np.full(n_tests, 0.02)
    no_overlap_runs = np.zeros(n_tests)
    no_overlap_fails = np.zeros(n_tests)
    runs_since_fail = np.full(n_tests, 50.0)
    last_failed = np.zeros(n_tests)
    module_ema_fail = np.full(n_modules, 0.02)
    author_ema_fail = np.full(n_authors, 0.02)
    author_seen = np.zeros(n_authors, dtype=bool)

    rows: list[pd.DataFrame] = []
    for c in range(n_commits):
        day = c * 0.5
        author = int(rng.integers(0, n_authors))
        exp = author_exp[author] + day / 365.0
        # commit touches 1-3 modules, files weighted by hotness
        n_touch_mods = int(rng.choice([1, 1, 2, 2, 3]))
        touch_mods = rng.choice(n_modules, size=n_touch_mods, replace=False)
        cand_files = np.where(np.isin(file_module, touch_mods))[0]
        n_changed = int(np.clip(rng.poisson(5) + 1, 1, 14))
        probs = file_hotness[cand_files]
        probs = probs / probs.sum()
        changed_files = rng.choice(cand_files, size=min(n_changed, len(cand_files)),
                                   replace=False, p=probs)
        churn = int(np.clip(rng.lognormal(np.log(90 * len(changed_files)), 0.8), 5, 8000))
        hour = int(rng.integers(0, 24))
        is_weekend = int((int(day) % 7) >= 5)

        changed_vec = np.zeros(n_files, dtype=bool)
        changed_vec[changed_files] = True
        changed_mod_vec = np.zeros(n_modules, dtype=bool)
        changed_mod_vec[touch_mods] = True

        n_covered_changed = test_file_matrix[:, changed_files].sum(axis=1)
        covers_file = (n_covered_changed > 0).astype(float)
        covers_module = test_module_matrix[:, touch_mods].any(axis=1).astype(float)

        # ---- latent failure probability ----
        changed_risk = module_risk[touch_mods].max()
        churn_factor = np.clip(np.log1p(churn) / np.log1p(600), 0.4, 1.8)
        exp_factor = np.clip(1.6 - 0.09 * exp, 0.55, 1.6)
        p = np.full(n_tests, 0.0015)
        p += covers_file * test_sensitivity * (0.035 + 0.16 * changed_risk) \
            * churn_factor * exp_factor
        p += (covers_module - covers_file) * 0.012 * churn_factor
        p += true_flake_rate
        p = np.clip(p, 0.0005, 0.85)
        failed = (rng.random(n_tests) < p).astype(int)

        # ---- features from history state BEFORE this commit ----
        with np.errstate(invalid="ignore", divide="ignore"):
            fail_rate_all = np.where(test_runs > 0, test_fails / np.maximum(test_runs, 1), 0.02)
            flake_est = np.where(no_overlap_runs >= 20,
                                 no_overlap_fails / np.maximum(no_overlap_runs, 1), 0.01)
        module_recent = np.array([
            module_ema_fail[mods].max() for mods in test_modules
        ])

        rows.append(pd.DataFrame({
            "commit_id": c,
            "day": day,
            "test_id": np.arange(n_tests),
            "n_files_changed": len(changed_files),
            "log_churn_lines": np.log1p(churn),
            "author_experience_years": exp,
            "author_recent_failure_rate": author_ema_fail[author] if author_seen[author] else 0.02,
            "commit_hour": hour,
            "is_weekend": is_weekend,
            "covers_changed_file": covers_file,
            "n_changed_files_covered": n_covered_changed.astype(float),
            "covers_changed_module": covers_module,
            "frac_of_coverage_changed": n_covered_changed / np.maximum(coverage_size, 1),
            "test_recent_failure_rate": test_ema_fail.copy(),
            "test_failure_rate_all": fail_rate_all,
            "test_flakiness_estimate": flake_est,
            "runs_since_last_failure": np.clip(runs_since_fail, 0, 200),
            "last_run_failed": last_failed.copy(),
            "module_recent_failure_rate": module_recent,
            "log_duration_s": np.log(duration_s),
            "test_age_days": day - test_birth_day,
            "coverage_size_files": coverage_size.astype(float),
            "n_modules_covered": n_mods_covered.astype(float),
            "duration_s": duration_s,
            "failed": failed,
            # evaluation-only latent truth, never a feature
            "true_flake_rate": true_flake_rate,
            "is_flaky_true": is_flaky.astype(int),
        }))

        # ---- update history with this commit's outcomes ----
        test_runs += 1
        test_fails += failed
        test_ema_fail = 0.92 * test_ema_fail + 0.08 * failed
        no_overlap = covers_file == 0
        no_overlap_runs += no_overlap
        no_overlap_fails += no_overlap & (failed == 1)
        runs_since_fail = np.where(failed == 1, 0, runs_since_fail + 1)
        last_failed = failed.astype(float)
        for m in range(n_modules):
            covering = test_module_matrix[:, m]
            if covering.any():
                module_ema_fail[m] = 0.9 * module_ema_fail[m] + 0.1 * failed[covering].mean()
        author_ema_fail[author] = 0.85 * author_ema_fail[author] + 0.15 * failed.mean()
        author_seen[author] = True

    return pd.concat(rows, ignore_index=True)


def temporal_split(df: pd.DataFrame, train_frac: float = 0.7):
    """Split by commit time: train on earlier commits, test on later ones."""
    commits = np.sort(df["commit_id"].unique())
    cut = int(len(commits) * train_frac)
    train_ids, test_ids = set(commits[:cut]), set(commits[cut:])
    train = df[df["commit_id"].isin(train_ids)].reset_index(drop=True)
    test = df[df["commit_id"].isin(test_ids)].reset_index(drop=True)
    return train, test
