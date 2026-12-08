# Architecture

HypoTrek is a Python package with one job: give an MCP agent a laboratory in which machine learning
research is executed for real, recorded faithfully, and compared fairly. This document explains the
components and the reasoning behind the main design decisions.

## Design principles

1. **The agent reasons; the lab measures.** Agents propose, design, and interpret. Every number they
   see is produced by HypoTrek code from executed experiments. There is no tool that accepts a metric.
2. **Guardrails live in the infrastructure, not the prompt.** Prompts can be ignored or forgotten.
   Holdout access, fold assignment, metric computation, and verdict logic are enforced by the server.
3. **Provider neutral.** Nothing in the lab depends on a particular model or vendor. MCP is the only
   interface, and the same lab can be shared by several agents.
4. **Local first.** Data, keys, and results stay on the user's machine. No network access is needed
   except for optional dataset downloads.
5. **Reuse mature components.** scikit-learn for models and splitting, NumPy/pandas/Arrow for data,
   SQLite for the ledger, `cryptography` for encryption, and the official MCP Python SDK for the protocol.

## Components

```
src/hypotrek/
  server.py       MCP tools, prompt, resource (thin layer over Lab)
  protocol.py     research protocol text served to agents
  cli.py          hypotrek serve | init | status | report | verify | doctor | setup
  lab.py          Lab: the provider-neutral research API and all integrity rules
  ledger.py       SQLite schema, signed hash-chained event log, verification
  security.py     lab keys, HMAC signing, Fernet holdout vault, sandbox environment
  datasets.py     loading, task inference, holdout split, frozen CV folds, profiling, leakage scan
  synthetic.py    benchmark datasets with known ground truth
  models.py       model catalog and leakage-safe preprocessing pipelines
  worker.py       trusted, detached experiment worker (scoring, signing, provenance)
  sandbox.py      untrusted execution of model code (fit/predict only)
  metrics.py      metrics computed from predictions (NumPy; tested against scikit-learn)
  stats.py        corrected paired t-test, verdict rule, Holm correction
  diagnostics.py  error analysis on out-of-fold predictions
  report.py       Markdown study reports rendered from the ledger
```

## The research data model

```
Dataset ──< Study ──< Hypothesis ──< Run >── (reference) Run
                 ├──< Run (baselines, explorations, ablations, replications)
                 ├──< HoldoutEvaluation >── Run
                 ├──< Finding ──> evidence: Runs, Hypotheses
                 └──< Note (observation | idea | question | decision | todo)
Event log: every state change above, signed and hash-chained
```

- A **dataset** is immutable once registered. It owns a sealed holdout and frozen CV folds.
- A **study** is a research question on one dataset with a fixed primary metric and a budget.
- A **hypothesis** is registered with a prediction (`expect`, `min_effect`, `metric`) before testing.
  It moves `proposed → testing → supported | refuted | inconclusive`. A concluded hypothesis is final;
  refinements are new hypotheses with `parent_id`.
- A **run** is one experiment spec evaluated on all folds. Its fingerprint (dataset, splits, model,
  features, seed) detects duplicates.
- **Findings** and **notes** are the long-term memory that `knowledge_search` retrieves across studies.

## Experiment execution

```
agent ── experiment_run ──> Lab (validate spec, fingerprint, budget) ──> runs row "queued"
                                     │ spawn detached
                                     ▼
                         worker (trusted)
                           wait for concurrency slot
                           verify dataset + split hashes
                           build jobs: X_train, y_train, X_eval (no labels)
                                     │ subprocess, scrubbed env, timeout, own working dir
                                     ▼
                         sandbox (untrusted)
                           build model (catalog or agent code), fit per fold, predict
                           write predictions as .npy
                                     │
                                     ▼
                         worker: load .npy (allow_pickle=False), validate shapes,
                           compute metrics with held-back labels, permutation importance,
                           store out-of-fold predictions, record provenance, HMAC-sign result
agent ── run_status(wait_seconds) ──> metrics, fold scores, importance, errors
```

Runs are asynchronous because MCP clients enforce per-call timeouts (Codex defaults to about a
minute) while experiments can take much longer. Workers are detached processes, so a run survives the
request that started it and even the end of the agent session. Workers send heartbeats; a run whose
worker dies is marked failed instead of hanging forever.

The sandbox is started fresh for every run, so agent code cannot keep state between runs or tamper
with the worker's memory. The price is interpreter start-up time (scikit-learn import) per run.

## Fair comparison

Every run on a dataset is scored on the same frozen folds (repeated stratified k-fold by default, or
group/time-aware splits). That makes differences between runs *paired*: fold `i` of run A and fold `i`
of run B saw exactly the same rows. HypoTrek compares runs with the corrected resampled t-test of
Nadeau and Bengio (2003), which accounts for the overlap between training sets that makes the naive
paired t-test overconfident.

`hypothesis_conclude` maps the 95% confidence interval of the improvement to a verdict using the
pre-registered `min_effect`:

| expectation | supported | refuted | otherwise |
|---|---|---|---|
| improvement | CI entirely above `min_effect` | CI entirely below `min_effect` | inconclusive |
| degradation | CI entirely below `-min_effect` | CI entirely above `-min_effect` | inconclusive |
| no_improvement | CI upper bound ≤ `min_effect` | CI entirely above `min_effect` | inconclusive |

## Persistence and collaboration

A lab is a directory (default `./.hypotrek`):

```
lab.json             lab id and settings (concurrency, threads per run)
ledger.sqlite        all records and the event log (WAL mode)
datasets/<id>/       dev.parquet, cv_splits.npz
vault/<id>.holdout.enc
runs/<id>/           predictions.npz, worker.log, sandbox.log
code/<sha256>.py     content-addressed agent model code
reports/<study>.md
```

The lab key lives outside the lab directory, in `~/.hypotrek/keys/` (or `$HYPOTREK_HOME/keys/`).

Several MCP server processes can open the same lab at once (for example Claude Code and Codex in the
same project). SQLite WAL mode with short `BEGIN IMMEDIATE` transactions serializes writes; the
concurrency limit is enforced inside a transaction, so it holds across processes. Each record stores
the actor that created it, taken from `--actor` or the MCP client's name.

## Decisions and alternatives considered

- **Build on MLflow or another tracker?** Trackers record whatever the caller logs, including numbers
  an agent made up. HypoTrek's core value is that it computes and signs results itself, controls data
  access, and models hypotheses and evidence. A lightweight embedded ledger avoids a server dependency.
  Exporting runs to MLflow is a natural extension.
- **Let the agent write and run training scripts directly?** That is how most coding agents do ML
  today, and it is exactly what makes leakage and test-set reuse easy. Code mode keeps the flexibility
  (any estimator) but runs it under the harness's rules.
- **AutoML/HPO (Optuna, auto-sklearn)?** Those optimize a configuration space; HypoTrek supports
  hypothesis-driven investigation. A search tool could be added as one experiment type, with its own
  budget, without changing the integrity model.
- **Containers for isolation?** Stronger, but a heavy install requirement on every platform. The
  subprocess sandbox protects against accidents and enforces the label boundary; container execution
  is a planned optional backend (see [scientific integrity](scientific-integrity.md)).
- **Reusable holdout (Thresholdout)?** Adds noise to holdout answers to permit more queries. A strict
  small budget is simpler to explain and audit; Thresholdout is a possible future option.
