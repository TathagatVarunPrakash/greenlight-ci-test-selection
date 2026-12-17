"""Test-selection policies under a CI time budget.

GreenLight ranks tests by predicted failure probability, mildly
down-weighted for flakiness (a flaky failure teaches the team almost
nothing) and for runtime, then greedily fills the budget (a
fractional-knapsack style greedy):

    value = p_fail * (1 - flakiness_estimate) / sqrt(duration_s)

The sqrt(duration) term is deliberate: pure value density
(p_fail / duration) over-favours trivially short tests and measured
worse on held-out commits, while ranking by p_fail alone ignores cost
entirely. sqrt is the empirical middle ground.

Safety fallback: tests that cover a changed file AND whose predicted
failure probability exceeds a risk threshold are always included, even
if they push the run over budget. The remaining escape risk is covered
operationally by running the full suite nightly (documented, not
simulated here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BUDGETS = (0.10, 0.20, 0.30)
RISK_THRESHOLD = 0.15


def greedy_fill(order: np.ndarray, durations: np.ndarray, budget_s: float) -> np.ndarray:
    """Take tests in `order` while they fit in the budget (skip, don't stop)."""
    selected = np.zeros(len(durations), dtype=bool)
    spent = 0.0
    for idx in order:
        d = durations[idx]
        if spent + d <= budget_s:
            selected[idx] = True
            spent += d
    return selected


def greenlight_order(df_commit: pd.DataFrame, p_fail: np.ndarray) -> np.ndarray:
    value = p_fail * (1.0 - df_commit["test_flakiness_estimate"].to_numpy())
    score = value / np.sqrt(df_commit["duration_s"].to_numpy())
    return np.argsort(-score, kind="stable")


def select_greenlight(df_commit: pd.DataFrame, p_fail: np.ndarray,
                      budget_frac: float, fallback: bool = False,
                      risk_threshold: float = RISK_THRESHOLD) -> np.ndarray:
    durations = df_commit["duration_s"].to_numpy()
    budget_s = budget_frac * durations.sum()
    selected = greedy_fill(greenlight_order(df_commit, p_fail), durations, budget_s)
    if fallback:
        must_run = (df_commit["covers_changed_file"].to_numpy() > 0) & (p_fail >= risk_threshold)
        selected = selected | must_run
    return selected


def select_random(df_commit: pd.DataFrame, budget_frac: float,
                  rng: np.random.Generator) -> np.ndarray:
    durations = df_commit["duration_s"].to_numpy()
    order = rng.permutation(len(df_commit))
    return greedy_fill(order, durations, budget_frac * durations.sum())


def select_changed_files(df_commit: pd.DataFrame, budget_frac: float) -> np.ndarray:
    """Heuristic: tests covering changed files first (recent failures first)."""
    durations = df_commit["duration_s"].to_numpy()
    key = (
        df_commit["covers_changed_file"].to_numpy() * 2.0
        + df_commit["covers_changed_module"].to_numpy()
        + df_commit["test_recent_failure_rate"].to_numpy()
    )
    order = np.argsort(-key, kind="stable")
    return greedy_fill(order, durations, budget_frac * durations.sum())


def select_recently_failed(df_commit: pd.DataFrame, budget_frac: float) -> np.ndarray:
    """Heuristic: most-recently-failed tests first."""
    durations = df_commit["duration_s"].to_numpy()
    key = (df_commit["test_recent_failure_rate"].to_numpy() * 10.0
           - df_commit["runs_since_last_failure"].to_numpy() / 200.0)
    order = np.argsort(-key, kind="stable")
    return greedy_fill(order, durations, budget_frac * durations.sum())


def evaluate_policy(test: pd.DataFrame, p_fail: np.ndarray, budget_frac: float,
                    policy: str, seed: int = 7) -> dict:
    """Aggregate failure recall / time used for one policy at one budget."""
    rng = np.random.default_rng(seed)
    test = test.reset_index(drop=True)
    total_failures = int(test["failed"].sum())
    captured = 0
    time_fracs, commits_with_failure, commits_caught = [], 0, 0
    escaped_per_commit = []

    offset = 0
    for _, group in test.groupby("commit_id", sort=True):
        n = len(group)
        p = p_fail[offset:offset + n]
        offset += n
        if policy == "greenlight":
            sel = select_greenlight(group, p, budget_frac)
        elif policy == "greenlight_fallback":
            sel = select_greenlight(group, p, budget_frac, fallback=True)
        elif policy == "random":
            sel = select_random(group, budget_frac, rng)
        elif policy == "changed_files":
            sel = select_changed_files(group, budget_frac)
        elif policy == "recently_failed":
            sel = select_recently_failed(group, budget_frac)
        elif policy == "run_all":
            sel = np.ones(n, dtype=bool)
        else:
            raise ValueError(f"unknown policy {policy!r}")

        failed = group["failed"].to_numpy()
        captured += int(failed[sel].sum())
        escaped_per_commit.append(int(failed[~sel].sum()))
        time_fracs.append(group["duration_s"].to_numpy()[sel].sum()
                          / group["duration_s"].sum())
        if failed.sum() > 0:
            commits_with_failure += 1
            if failed[sel].sum() > 0:
                commits_caught += 1

    return {
        "policy": policy,
        "budget_frac": budget_frac,
        "failure_recall": captured / total_failures if total_failures else 0.0,
        "failures_captured": captured,
        "failures_total": total_failures,
        "mean_time_frac_used": float(np.mean(time_fracs)),
        "commit_catch_rate": commits_caught / commits_with_failure if commits_with_failure else 0.0,
        "mean_escaped_failures_per_commit": float(np.mean(escaped_per_commit)),
    }


def quarantine_list(df: pd.DataFrame, min_runs: int = 100,
                    flake_threshold: float = 0.05, top_n: int = 15) -> list[dict]:
    """Tests whose estimated flakiness is high enough to quarantine."""
    latest = df.sort_values("commit_id").groupby("test_id").tail(1)
    runs = df.groupby("test_id").size().rename("runs")
    latest = latest.set_index("test_id").join(runs)
    bad = latest[(latest["runs"] >= min_runs)
                 & (latest["test_flakiness_estimate"] >= flake_threshold)]
    bad = bad.sort_values("test_flakiness_estimate", ascending=False).head(top_n)
    return [
        {"test_id": int(tid),
         "flakiness_estimate": round(float(row["test_flakiness_estimate"]), 4),
         "runs": int(row["runs"])}
        for tid, row in bad.iterrows()
    ]
