"""GreenLight CLI: demo / train / select / generate.

Examples:
    python -m greenlight.cli demo
    python -m greenlight.cli train
    python -m greenlight.cli select --input examples/commit.json --budget 0.2
    python -m greenlight.cli generate --out data/sample_history.csv
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES, generate_history, temporal_split
from .model import feature_importance, train_and_evaluate
from .report import importance_chart, tradeoff_chart, write_report
from .selection import BUDGETS, evaluate_policy, quarantine_list, select_greenlight

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA_NOTE = ("All CI history here is synthetic (seeded generator in "
             "src/greenlight/data.py). Metrics show the method works on "
             "data with realistic structure; they are not measurements "
             "from a real repository.")


def run_pipeline(n_commits: int, n_tests: int, seed: int,
                 write_outputs: bool = True) -> dict:
    df = generate_history(n_commits=n_commits, n_tests=n_tests, seed=seed)
    train, test = temporal_split(df, train_frac=0.7)
    trained = train_and_evaluate(train, test, seed=seed)
    p = trained["test_predictions"]

    policies = []
    for budget in BUDGETS:
        for policy in ("greenlight", "changed_files", "recently_failed", "random"):
            policies.append(evaluate_policy(test, p, budget, policy))
    policies.append(evaluate_policy(test, p, 0.20, "greenlight_fallback"))
    policies.append(evaluate_policy(test, p, 1.0, "run_all"))

    importance = feature_importance(trained["model"], test, seed=seed)
    metrics = {
        "data": "synthetic (seeded generator, see src/greenlight/data.py)",
        "data_note": DATA_NOTE,
        "seed": seed,
        "n_commits": int(df["commit_id"].nunique()),
        "n_tests": int(df["test_id"].nunique()),
        "n_train_commits": int(train["commit_id"].nunique()),
        "n_test_commits": int(test["commit_id"].nunique()),
        "n_test_pairs": int(len(test)),
        "train_failure_rate": round(float(train["failed"].mean()), 4),
        "test_failure_rate": round(float(test["failed"].mean()), 4),
        "selected_model": trained["selected_model"],
        "models": trained["models"],
        "policies": [
            {**r,
             "failure_recall": round(r["failure_recall"], 4),
             "mean_time_frac_used": round(r["mean_time_frac_used"], 4),
             "commit_catch_rate": round(r["commit_catch_rate"], 4),
             "mean_escaped_failures_per_commit":
                 round(r["mean_escaped_failures_per_commit"], 3)}
            for r in policies
        ],
        "feature_importance": importance,
        "quarantine": quarantine_list(df),
    }

    if write_outputs:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        tradeoff_chart(policies, RESULTS / "tradeoff.svg")
        importance_chart(importance, RESULTS / "feature_importance.svg")
        write_report(metrics, RESULTS)
        with open(RESULTS / "model.pkl", "wb") as fh:
            pickle.dump({"model": trained["model"], "features": FEATURES}, fh)
    metrics["_model"] = trained["model"]
    return metrics


def _print_summary(metrics: dict) -> None:
    print(f"Selected model: {metrics['selected_model']} "
          f"(held-out failure rate {metrics['test_failure_rate']:.2%})")
    for name, m in metrics["models"].items():
        h = m["held_out"]
        print(f"  {name:24s} ROC-AUC {h['roc_auc']:.4f}  PR-AUC {h['pr_auc']:.4f}")
    for r in metrics["policies"]:
        if r["policy"] in ("greenlight", "greenlight_fallback", "changed_files",
                           "random", "run_all"):
            print(f"  {r['policy']:22s} budget {r['budget_frac']:.0%}  "
                  f"recall {r['failure_recall']:.1%}  "
                  f"time used {r['mean_time_frac_used']:.1%}  "
                  f"escaped/commit {r['mean_escaped_failures_per_commit']:.2f}")


def _load_or_train_model():
    model_path = RESULTS / "model.pkl"
    if model_path.exists():
        with open(model_path, "rb") as fh:
            return pickle.load(fh)["model"]
    print("No trained model found; training on synthetic history first...",
          file=sys.stderr)
    return run_pipeline(700, 500, 42)["_model"]


def cmd_select(args) -> int:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tests = pd.DataFrame(payload["tests"])
    missing = [f for f in FEATURES if f not in tests.columns]
    if missing:
        print(f"input is missing feature columns: {missing}", file=sys.stderr)
        return 2
    if "duration_s" not in tests.columns:
        tests["duration_s"] = np.exp(tests["log_duration_s"])
    if "test_id" not in tests.columns:
        tests["test_id"] = range(len(tests))
    model = _load_or_train_model()
    p = model.predict_proba(tests[FEATURES])[:, 1]
    selected = select_greenlight(tests, p, args.budget, fallback=args.fallback)
    order = np.argsort(-p)
    out = {
        "budget_frac": args.budget,
        "fallback": args.fallback,
        "suite_time_s": round(float(tests["duration_s"].sum()), 1),
        "selected_time_s": round(float(tests["duration_s"].to_numpy()[selected].sum()), 1),
        "n_tests": int(len(tests)),
        "n_selected": int(selected.sum()),
        "selected": [
            {"test_id": int(tests["test_id"].iloc[i]),
             "p_fail": round(float(p[i]), 4),
             "duration_s": round(float(tests["duration_s"].iloc[i]), 1)}
            for i in order if selected[i]
        ],
        "note": "Probabilities from a model trained on synthetic CI history.",
    }
    print(json.dumps(out, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="greenlight", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("demo", "train"):
        sp = sub.add_parser(name)
        sp.add_argument("--commits", type=int, default=700)
        sp.add_argument("--tests", type=int, default=500)
        sp.add_argument("--seed", type=int, default=42)

    sp = sub.add_parser("select")
    sp.add_argument("--input", required=True)
    sp.add_argument("--budget", type=float, default=0.20)
    sp.add_argument("--fallback", action="store_true",
                    help="always include high-risk tests covering changed files")

    sp = sub.add_parser("generate")
    sp.add_argument("--out", default="data/sample_history.csv")
    sp.add_argument("--commits", type=int, default=60)
    sp.add_argument("--tests", type=int, default=120)
    sp.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.command in ("demo", "train"):
        metrics = run_pipeline(args.commits, args.tests, args.seed)
        _print_summary(metrics)
        print(f"Wrote {RESULTS / 'metrics.json'}, report.html and SVG charts.")
        return 0
    if args.command == "select":
        return cmd_select(args)
    if args.command == "generate":
        df = generate_history(n_commits=args.commits, n_tests=args.tests, seed=args.seed)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {len(df):,} synthetic (commit, test) rows to {out}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
