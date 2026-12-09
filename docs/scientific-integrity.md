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

**The holdout budget cannot be reset by registering the data again.** Every registered row is
fingerprinted. Registering overlapping data (the same file again, a subset, a re-shuffle) links the
datasets: holdout evaluations count against one shared budget across all studies on linked data, and
if rows that were in one dataset's holdout appear in another's development split, the old holdout is
marked as exposed and every later holdout result on it carries a warning.

**Conclusions follow pre-registered predictions.**
Hypotheses are timestamped with a direction and minimum effect before testing. The verdict comes from a
confidence-interval rule; a different verdict needs a recorded reason; conclusions drawn from runs
launched before the hypothesis are flagged as post-hoc; concluded hypotheses cannot be re-tested; the
report applies a Holm correction across all of a study's tests. The primary metric is fixed per study.

**Claims are checked against the evidence.** `study_audit` lists supported hypotheses that do not
survive the Holm correction, overridden verdicts, findings that rest on leak-flagged runs, confidence
levels stronger than their evidence, holdout scores below the CV estimate, repeated entities that the
splits ignore, and flagged code. It also estimates how much picking the best of many runs inflates the
best CV score (bootstrap bias-corrected CV, Tsamardinos et al. 2018) and reports the corrected score.
Hypotheses can be withdrawn with a reason before any run has tested them, instead of being left open.

**Data problems are flagged at registration.** Single features with near-perfect predictive power,
identifier-like and suspiciously named columns, rows repeated across the holdout split, rows that
repeat each other within the development split (exactly or after rounding), date columns while splits
are random, and repeated measurements of the same entity without a `group_column`.

**History is tamper-evident.**
Every state change is an event whose hash covers the previous event and whose HMAC uses the lab key.
`ledger_verify` detects edited, deleted, or reordered events, edited result records, and changed data or
split files.

**Evidence can be verified outside the lab.** `hypotrek evidence export` writes a study's records,
the event chain and the report into a bundle signed with the lab's Ed25519 key.
`hypotrek evidence verify` needs only the bundle (and, to check the signer, the lab's published key
fingerprint): it checks the signature, the file hashes and the chain, that every run's metrics equal
those logged when it finished, and recomputes every hypothesis test from the fold scores.

**Experiments are reproducible and checked.**
Each result records data, split, and code hashes, seed, Python and package versions, and a hash of the
stored predictions. `run_reproduce` re-executes a run and reports whether the fold scores match exactly.

**Compute is bounded.**
Per-study limits on runs, compute seconds, and holdout evaluations; per-run timeouts that kill the whole
process tree; a per-run memory limit (`memory_limit_mb`, measured over the sandbox's whole process tree);
a lab-wide concurrency limit; duplicate detection; cancellation.

## Safeguards and security boundaries

Most of HypoTrek protects research from mistakes: an agent that reports a number it did not measure,
tunes on the test set, or forgets that rows repeat. These safeguards hold against a well-meaning agent
under pressure to produce a good result. A few mechanisms are real boundaries that hold against code
actively trying to get around them. The difference matters, so here it is in one place.

| Mechanism | Kind | What it stops | What it does not stop |
|---|---|---|---|
| Labels withheld from experiment code | Boundary (within the process model) | Experiment code reading validation or holdout labels: they are never sent to it | An agent with a shell reading the lab key and decrypting the holdout itself |
| Metrics computed by the trusted worker | Boundary | Experiment code or an agent writing a score into the ledger | — |
| Holdout encryption | Safeguard | Opening the holdout by accident or out of convenience | Anyone who can read `~/.hypotrek/keys` |
| HMAC-signed, hash-chained ledger | Safeguard (tamper-evidence) | Edits to the database that bypass HypoTrek going unnoticed | Re-signing by someone with the lab key |
| Evidence bundles (Ed25519) | Boundary for the reader | Changing a published bundle without the lab key, or passing off another key's bundle when the reader checks the fingerprint | The lab owner producing false results with modified software before exporting |
| Holdout budgets, lineage, pre-registration, verdict rules, audits | Safeguards | Convenient violations of method | A user editing the lab's code or database |
| Leakage, duplicate, time and entity warnings | Heuristics | Common data problems going unnoticed | Leaks that only domain knowledge reveals |
| Process sandbox (default) | Safeguard | Credentials in environment variables reaching experiment code; runaway time and memory | Experiment code reading your files or using the network |
| Docker sandbox (optional) | Boundary (container isolation) | Experiment code reaching the network, writing outside its run directory, or seeing your files | Container escapes; an agent with a host shell |

Collaborative studies add agent identities, capabilities and A2A bearer tokens. Their boundaries
(authorization between cooperating processes, not protection against an agent with a shell running
as your user) are described in [collaboration](collaboration.md#security-boundaries) and in
section 7 of the [0.3 design record](design/v0.3-design.md#7-security-boundaries-what-actually-holds).

Use the Docker backend (`"sandbox_backend": "docker"` in the lab's `lab.json` settings, after
building `docker/Dockerfile`) when experiment code comes from an agent you do not fully trust, and run
the agent itself without shell access, or in a container that mounts the lab but not the key
directory.

## Threat model and limits

HypoTrek is designed to stop *accidental* and *convenient* violations, the kind a well-meaning agent
makes under pressure to produce a good number. Outside the boundaries listed above, it is not a
security boundary against a determined adversary running as your user account.

- **Agents with shell access.** Claude Code and Codex can run shell commands. An agent that deliberately
  set out to could read the lab key from `~/.hypotrek/keys`, decrypt the holdout, or edit the SQLite file
  and re-sign it. The encryption and signatures make this a deliberate, visible act rather than an
  accident, and the agent's own transcript records it. For strong isolation, run the agent with shell
  access disabled, or in a container that mounts the lab but not the key directory, and run the MCP
  server outside that container.
- **The default sandbox is a subprocess, not a container.** It scrubs environment variables (API keys,
  tokens), runs in a temporary directory, and has time and memory limits, but agent code can still read
  files your user can read and can use the network. Treat agent-written model code like any code you
  run locally, or use the Docker backend. The static code audit flags network, subprocess and file
  access in code-mode models; it is a review aid, not enforcement.
- **Evaluation inputs are visible to experiment code.** Unlabelled evaluation rows (including holdout
  rows during a holdout evaluation) are given to the sandbox, as they must be to get predictions. A
  model could memorize their features (transductive learning). It cannot see their labels.
- **Exploring the development split.** `dataset_profile` and diagnostics use development labels, as any
  analyst would. This can bias cross-validation estimates slightly toward choices that fit the
  development data; the sealed holdout exists to measure that.
- **Leakage detection is heuristic.** HypoTrek flags single features with very high predictive power,
  identifier-like columns, suspicious names, duplicated rows and date columns. It cannot know when each
  column is recorded in the real world: a post-outcome column that is only moderately correlated with
  the target looks like any other feature. Domain review is still required.
- **Selection bias is estimated, not removed.** The bootstrap correction in `study_audit` estimates
  how optimistic the best CV score is; the sealed holdout remains the unbiased check.
- **Statistics have assumptions.** The corrected t-test is a well-studied approximation for repeated
  cross-validation, not an exact test. Treat p-values near thresholds with care.

## Reporting a problem

If you find a way to obtain holdout labels, bypass a budget, or inject results without it showing in
`ledger_verify`, please report it as described in [SECURITY.md](../SECURITY.md).
