"""SVG charts + self-contained HTML report (no external assets, no PNG)."""

from __future__ import annotations

import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICY_LABELS = {
    "greenlight": "GreenLight (ML)",
    "greenlight_fallback": "GreenLight + safety fallback",
    "changed_files": "Changed-files heuristic",
    "recently_failed": "Recently-failed heuristic",
    "random": "Random",
    "run_all": "Run all",
}


def tradeoff_chart(policy_results: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for policy in ("greenlight", "changed_files", "recently_failed", "random"):
        rows = sorted([r for r in policy_results if r["policy"] == policy],
                      key=lambda r: r["budget_frac"])
        if not rows:
            continue
        ax.plot([r["mean_time_frac_used"] * 100 for r in rows],
                [r["failure_recall"] * 100 for r in rows],
                marker="o", label=POLICY_LABELS[policy])
    ax.scatter([100], [100], color="black", zorder=5, label="Run all")
    ax.set_xlabel("CI time used (% of full suite)")
    ax.set_ylabel("Failures captured (%)")
    ax.set_title("Test-selection tradeoff on held-out future commits\n(synthetic CI history)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)


def importance_chart(importance: list[dict], path: Path, top_n: int = 10) -> None:
    rows = importance[:top_n][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh([r["feature"] for r in rows], [r["pr_auc_drop"] for r in rows],
            color="#15803d")
    ax.set_xlabel("PR-AUC drop when feature is permuted")
    ax.set_title("Permutation feature importance (held-out commits)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_report(metrics: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tradeoff_svg = (out_dir / "tradeoff.svg").read_text(encoding="utf-8") \
        if (out_dir / "tradeoff.svg").exists() else ""
    importance_svg = (out_dir / "feature_importance.svg").read_text(encoding="utf-8") \
        if (out_dir / "feature_importance.svg").exists() else ""

    model_rows = []
    for name, m in metrics["models"].items():
        h = m["held_out"]
        marker = " (selected)" if name == metrics["selected_model"] else ""
        model_rows.append([name + marker, h["roc_auc"], h["pr_auc"], h["brier"]])

    policy_rows = []
    for r in metrics["policies"]:
        policy_rows.append([
            POLICY_LABELS.get(r["policy"], r["policy"]),
            f"{r['budget_frac']:.0%}",
            f"{r['failure_recall']:.1%}",
            f"{r['mean_time_frac_used']:.1%}",
            f"{r['commit_catch_rate']:.1%}",
            f"{r['mean_escaped_failures_per_commit']:.2f}",
        ])

    quarantine_rows = [[q["test_id"], q["flakiness_estimate"], q["runs"]]
                       for q in metrics.get("quarantine", [])]

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>GreenLight report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:880px;margin:2rem auto;padding:0 1rem;color:#111}}
table{{border-collapse:collapse;margin:1rem 0}}th,td{{border:1px solid #ccc;padding:.35rem .6rem;text-align:left}}
th{{background:#f0fdf4}}svg{{max-width:100%;height:auto}}
.note{{background:#fef9c3;padding:.8rem 1rem;border-radius:.5rem}}
</style></head><body>
<h1>GreenLight — ML test selection for faster CI</h1>
<p class="note"><strong>Synthetic data.</strong> {html.escape(metrics['data_note'])}</p>
<p>Held-out period: {metrics['n_test_commits']} future commits,
{metrics['n_test_pairs']:,} (commit, test) pairs,
failure rate {metrics['test_failure_rate']:.2%}.</p>
<h2>Failure-prediction models (held-out)</h2>
{_table(['Model', 'ROC-AUC', 'PR-AUC', 'Brier'], model_rows)}
<h2>Selection policies</h2>
{_table(['Policy', 'Budget', 'Failure recall', 'Time used', 'Commits caught', 'Escaped / commit'], policy_rows)}
{tradeoff_svg}
<h2>Feature importance</h2>
{importance_svg}
<h2>Flaky-test quarantine list</h2>
{_table(['Test id', 'Flakiness estimate', 'Runs'], quarantine_rows) if quarantine_rows else '<p>None above threshold.</p>'}
</body></html>"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
