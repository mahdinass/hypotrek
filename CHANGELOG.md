# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
