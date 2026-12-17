# GreenLight — ML test selection for faster CI

CI suites run thousands of tests per commit, most of them irrelevant to
the change. Developers wait, compute is burned, and flaky tests erode
trust in the signal. GreenLight predicts, for each (commit, test) pair,
the probability that the test fails, then selects the highest-value
subset of tests that fits a time budget — catching most failures in a
fraction of the suite time, with a safety fallback for high-risk tests.

> **Synthetic data.** All CI history in this repo comes from a seeded
> generator (`src/greenlight/data.py`) that imitates the structure of a
> real CI system: modules and files, a test-coverage graph, commits with
> churn and authors, test history, and flaky tests. The numbers below
> show the method works on data with realistic structure; they are
> **not** measurements from a real repository. See the model card.

![Selection tradeoff](results/tradeoff.svg)

## Results (held-out future commits)

Setup: 700 synthetic commits × 500 tests. Models train on the first 489
commits and are evaluated on the **211 later commits** (105,500
(commit, test) pairs, failure rate 2.61%) — a temporal split, so no
future information leaks into training. The winning model is chosen on a
validation slice of the training period, never on the held-out commits.

### Failure-prediction models

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.8326 | 0.1204 | 0.1441 |
| Random forest | 0.8269 | 0.1075 | 0.0844 |
| **HistGradientBoosting (selected)** | **0.8339** | **0.1186** | **0.0238** |

Failures are rare (~2.6%), so PR-AUC is the headline metric: 0.119 is
~4.5× the base rate. The class-weighted baselines rank failures almost
as well but their probabilities are badly calibrated (Brier 0.14 / 0.08
vs 0.024) — and selection needs trustworthy probabilities, not just
ranking, which is another reason gradient boosting is the pick. It was
selected on validation PR-AUC (0.1206 vs logistic 0.1190); logistic
happened to edge it on the held-out slice, which is reported honestly
rather than used to re-pick the winner.

### Selection policies

Failure recall = fraction of all test failures in held-out commits that
the selected subset would have caught, at the same time budget for
every policy.

| Policy | 10% budget | 20% budget | 30% budget |
|---|---|---|---|
| **GreenLight (ML)** | **64.7%** | **80.7%** | **87.2%** |
| Changed-files heuristic | 39.2% | 64.5% | 77.7% |
| Recently-failed heuristic | 33.1% | 46.0% | 56.6% |
| Random | 12.2% | 22.2% | 32.1% |
| Run all (100% time) | 100% | 100% | 100% |

At a **20% time budget GreenLight captures 80.7% of failures**
(2,224 of 2,757) and catches at least one failure in every held-out
commit that had one — an 80% CI time saving for a 19.3% failure escape
rate, vs 35.5% escapes for the changed-files heuristic at the same
budget. Going to 30% buys +6.6 points of recall for 50% more time, so
**20% is the recommended operating point** for per-commit runs, with the
safety fallback below and a full-suite nightly run as the backstop.
Escaped failures average 2.53 per commit at 20% (vs 4.65 for the
heuristic); selection deliberately deprioritises likely-flaky failures,
which teach the team little.

## How it works

1. **Generate / ingest history** — one row per (commit, test) pair.
2. **Features knowable before running tests** (leakage discipline below).
3. **Predict** P(fail) with gradient boosting.
4. **Rank** by `p_fail × (1 − flakiness_estimate) / sqrt(duration_s)`:
   flaky failures are down-weighted because they teach little, and the
   sqrt(duration) term balances value against cost. (Pure value density,
   `p_fail / duration`, over-favours trivially short tests and measured
   worse; ranking by `p_fail` alone ignores cost.)
5. **Greedily fill the budget** (fractional-knapsack style).
6. **Safety fallback** (`--fallback`): tests covering a changed file
   with predicted failure probability ≥ 0.15 always run, even over
   budget. On held-out data this added 0.02% time and caught 1 extra
   failure — cheap insurance, kept for the tail risk it covers rather
   than its average effect. A nightly full-suite run remains essential:
   selection trades escapes for speed, it does not eliminate them.
7. **Quarantine list**: tests whose estimated flakiness (failure rate on
   commits that didn't touch their coverage) exceeds 5% are reported
   for fixing or quarantining — 15 tests in the demo data, worst at an
   estimated 16.2% flake rate.

### Features

| Group | Features |
|---|---|
| Commit | files changed, log churn, author experience, author's recent failure rate, hour, weekend |
| Change ↔ test overlap | covers a changed file, # changed files covered, covers a changed module, fraction of coverage changed |
| Test history (past commits only) | recent failure rate (EMA), overall failure rate, flakiness estimate, runs since last failure, last run failed, module recent failure rate |
| Test static | log duration, age, coverage size, # modules covered |

Permutation importance on held-out commits ranks the test's overall
failure rate, covering a changed file, and the flakiness estimate as
the strongest signals, followed by author experience and module-level
history.

### Leakage discipline

- Every feature is computable **before** the tests run; history
  statistics are updated only after a commit's outcomes are known.
- The outcome and latent generator quantities (true flake rate, module
  risk) are never features — enforced by a unit test.
- Temporal split only; a random split would leak future test behaviour
  into training and flatter the metrics.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Train, evaluate, write results/metrics.json + report.html + SVG charts
PYTHONPATH=src .venv/bin/python -m greenlight.cli demo

# Select tests for one commit under a 20% time budget
PYTHONPATH=src .venv/bin/python -m greenlight.cli select \
    --input examples/commit.json --budget 0.2 --fallback

# Generate a synthetic history CSV
PYTHONPATH=src .venv/bin/python -m greenlight.cli generate \
    --out data/sample_history.csv

# Tests (15)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

`demo` takes ~3 minutes on a small VM (training three models on
~245k rows); `select` is instant once `results/model.pkl` exists.

## Model card

- **Intended use:** deciding which tests to run per commit under a time
  budget, with a full-suite nightly backstop. A decision aid for CI
  speed, not a correctness guarantee.
- **Training data:** synthetic only (seeded generator, documented in
  `src/greenlight/data.py`). Real deployment would replace it with CI
  logs: per-run test outcomes and durations, commit diffs, and a
  coverage map (e.g. from coverage.py / JaCoCo) linking tests to files.
- **Key risk — failure escapes:** at the 20% operating point ~19% of
  failures escape the per-commit run in this synthetic evaluation. The
  fallback and nightly full run exist precisely because of this; teams
  with stricter needs should run a larger budget (30% → 87.2% recall).
- **Distribution shift:** new modules, renamed tests and changing
  flakiness all degrade predictions; retrain on a rolling window and
  monitor escape rate against the nightly run.
- **Not validated** on any real repository; treat the percentages as
  evidence the approach is sound, not as a promised saving.

## Future work

- Train on real open-source CI history (e.g. TravisTorrent / GitHub
  Actions logs) and compare against published test-selection baselines.
- Per-test duration prediction instead of historical duration, and
  parallel-shard-aware selection (makespan, not total time).
- Online updating: fold each night's full-suite results back into
  training and the flakiness estimates automatically.
- Cost-sensitive thresholding per team: price an escaped failure
  against a minute of CI time and pick the budget from that ratio.

## Layout

```
src/greenlight/
  data.py       synthetic CI-history generator + temporal split
  model.py      logistic / random forest / HistGB, validation-based pick
  selection.py  ranking, budget fill, baselines, fallback, quarantine
  report.py     SVG charts + self-contained HTML report
  cli.py        demo / train / select / generate
tests/          15 unittest tests
examples/       sample commit for `select`
data/           small synthetic sample history CSV
results/        metrics.json, report.html, SVG charts (model.pkl gitignored)
```

MIT licensed.
