# Scientific integrity: guarantees and limits

HypoTrek's purpose is to make agent-driven ML research trustworthy. This page states precisely what it
guarantees, how, and where the guarantees end.

## What HypoTrek guarantees

**Every reported metric comes from executed code and is computed by HypoTrek.**
Experiment code (catalog models and agent-written code alike) runs in a sandbox subprocess that only
returns predictions. The trusted worker computes metrics from those predictions and labels it never
shared, then signs the result. No MCP tool accepts a metric value. Reports are rendered from signed
records only.

**Validation and holdout labels never reach experiment code.**
The sandbox receives training rows with labels and evaluation rows without them. The test suite checks
this with a model that fails if the target is visible.

**Preprocessing cannot leak across folds.**
Catalog preprocessing is part of a scikit-learn pipeline that is fitted separately on each training
fold. Code-mode estimators are also fitted per fold. Derived features are row-wise expressions checked
against a syntax whitelist, so they cannot aggregate over rows.

**All runs on a dataset are compared on identical folds.**
Folds are frozen and hashed at registration. Comparisons refuse runs evaluated on different splits.

**The holdout is a confirmatory, budgeted resource.**
It is split off at registration (stratified, grouped, or time-ordered), encrypted at rest, never
profiled, and reachable only through `holdout_evaluate`, which needs a written justification, is
limited per study (default 2, maximum 10), and is logged.

**Conclusions follow pre-registered predictions.**
Hypotheses are timestamped with a direction and minimum effect before testing. The verdict comes from a
confidence-interval rule; a different verdict needs a recorded reason; conclusions drawn from runs
launched before the hypothesis are flagged as post-hoc; concluded hypotheses cannot be re-tested; the
report applies a Holm correction across all of a study's tests. The primary metric is fixed per study.

**History is tamper-evident.**
Every state change is an event whose hash covers the previous event and whose HMAC uses the lab key.
`ledger_verify` detects edited, deleted, or reordered events, edited result records, and changed data or
split files.

**Experiments are reproducible and checked.**
Each result records data, split, and code hashes, seed, Python and package versions, and a hash of the
stored predictions. `run_reproduce` re-executes a run and reports whether the fold scores match exactly.

**Compute is bounded.**
Per-study limits on runs, compute seconds, and holdout evaluations; per-run timeouts that kill the whole
process tree; a lab-wide concurrency limit; duplicate detection; cancellation.

## Threat model and limits

HypoTrek is designed to stop *accidental* and *convenient* violations, the kind a well-meaning agent
makes under pressure to produce a good number. It is not a security boundary against a determined
adversary running as your user account.

- **Agents with shell access.** Claude Code and Codex can run shell commands. An agent that deliberately
  set out to could read the lab key from `~/.hypotrek/keys`, decrypt the holdout, or edit the SQLite file
  and re-sign it. The encryption and signatures make this a deliberate, visible act rather than an
  accident, and the agent's own transcript records it. For strong isolation, run the agent with shell
  access disabled, or in a container that mounts the lab but not the key directory, and run the MCP
  server outside that container.
- **The sandbox is a subprocess, not a container.** It scrubs environment variables (API keys, tokens),
  runs in a temporary directory, and has a timeout, but agent code can still read files your user can
  read and can use the network. Treat agent-written model code like any code you run locally.
- **Evaluation inputs are visible to experiment code.** Unlabelled evaluation rows (including holdout
  rows during a holdout evaluation) are given to the sandbox, as they must be to get predictions. A
  model could memorize their features (transductive learning). It cannot see their labels.
- **Exploring the development split.** `dataset_profile` and diagnostics use development labels, as any
  analyst would. This can bias cross-validation estimates slightly toward choices that fit the
  development data; the sealed holdout exists to measure that.
- **Leakage detection is heuristic.** HypoTrek flags single features with very high predictive power,
  identifier-like columns, suspicious names, and duplicates across the split. It cannot know when each
  column is recorded in the real world. Domain review is still required.
- **Statistics have assumptions.** The corrected t-test is a well-studied approximation for repeated
  cross-validation, not an exact test. Treat p-values near thresholds with care.

## Reporting a problem

If you find a way to obtain holdout labels, bypass a budget, or inject results without it showing in
`ledger_verify`, please report it as described in [SECURITY.md](../SECURITY.md).
