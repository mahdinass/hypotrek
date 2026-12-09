# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-09

This release adds the first controlled evidence about whether HypoTrek helps. In a pre-registered
benchmark of 36 sessions, there was no detectable difference in external regret, either way: a
clear gain on one regression task, small losses on two classification tasks, and about twice the
output tokens for Claude Code. GPU support was validated end to end on a rented NVIDIA GPU.
[docs/validation.md](docs/validation.md) has the full results.

### Added

- GPU validation (`benchmarks/gpu_validation`): an end-to-end script, a RunPod runner with budget
  and time caps and guaranteed pod deletion (optional, not a dependency), and the recorded results. It found
  that a model fitted on a GPU could not predict without one; that is fixed before this release.

- Agent benchmark (`benchmarks/agent_benchmark`): Claude Code and Codex, each with and without
  HypoTrek, on three synthetic tasks with planted mechanisms and three seeds, scored on secret test
  sets drawn from the deployment distribution. The protocol was committed before the main run.
- Holdout lineage: registered rows are fingerprinted, overlapping registrations share one holdout
  budget, and holdouts whose rows became visible elsewhere are marked as exposed.
- `study_audit`: claims checked against the evidence, plus a bootstrap bias-corrected estimate of
  the best CV score's selection bias.
- `hypothesis_withdraw` for hypotheses that will not be tested.
- Final models: `model_export` (refit on all rows, including the holdout by default),
  `model_predict`, `model_list`. Models that cannot be pickled are refitted at prediction time.
- Signed evidence bundles: `hypotrek evidence export | verify | key`, verifiable without the lab.
- PyTorch models (`pip install 'hypotrek[torch]'`): `torch_mlp` in the catalog and
  `TorchClassifier` / `TorchRegressor` for custom networks in code mode. `lab_overview` and
  `hypotrek doctor` report the GPUs PyTorch can see.
- Optional Docker sandbox (`sandbox_backend: "docker"`): no network, read-only filesystem, CPU,
  memory and process limits. `docker/Dockerfile` builds the image from the lock file.
- Per-run memory limit (`memory_limit_mb`) measured over the sandbox's process tree.
- Registration warnings for repeated measurements of the same entity, rows that repeat each other,
  date columns with random splits, and overlap with previously registered data.
- Static audit of code-mode models (file, network, process access), recorded with each run.
- A release workflow that builds and checks the distribution and can publish to PyPI through
  trusted publishing.

### Changed

- Tools reject unknown arguments instead of ignoring them, and argument errors list what the tool
  accepts.
- `study_status` lists every todo note, so a session that resumes a study sees what was left.
- The Codex setup adds `required = true` and `startup_timeout_sec`; without them a non-interactive
  run can start before HypoTrek's tools are available.
- The ledger schema is migrated automatically from version 1 to 2.

## [0.1.0] - 2026-12-08

### Added

- MCP server with 23 tools covering data registration and profiling, studies, pre-registered
  hypotheses, asynchronous experiments, paired comparisons, diagnostics, a sealed holdout,
  findings and notes, knowledge search, reports, and ledger verification.
- Research protocol served as MCP instructions, a `research_session` prompt, and a
  `hypotrek://protocol` resource.
- Sealed, encrypted holdout with a per-study evaluation budget; frozen, hashed CV folds
  (stratified, grouped, time-ordered); leakage and identifier scans.
- Sandboxed experiment execution: catalog models with leakage-safe preprocessing, derived
  features, and code mode; metrics computed by a trusted worker that never shares evaluation labels.
- Nadeau-Bengio corrected paired t-test, confidence-interval verdicts, post-hoc flags, and Holm
  correction in reports.
- Signed, hash-chained SQLite ledger shared safely by several agents and workers.
- Budgets, timeouts, cancellation, duplicate detection, and exact-replication checks.
- CLI: `serve`, `init`, `status`, `report`, `verify`, `doctor`, `setup`.
- Synthetic benchmarks with known ground truth, a scripted end-to-end example, and
  integration guides for Claude Code and Codex.
