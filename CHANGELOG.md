# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

**Checkpoint, 2026-12-24.** HypoTrek is now centred on one question: why did a result come out as it did? In a test with
rules set beforehand, Claude Code concluded 18 of 18 reasons with the plugin and 0 of 18 without it. The lab of v0.3.0
is still here but frozen, documented in [docs/lab](docs/lab/README.md).

### Removed

- **Agent teams over A2A** (`hypotrek collab`, `hypotrek a2a`, the `a2a` extra). In 32 benchmark cells they gave no detectable gain for
  about five times the agent sessions. The benchmark record stays; the code is in the `v0.3.0` tag.
- **`hypotrek setup`** and the Codex and Gemini instructions. HypoTrek is built for Claude Code for now.

### Changed

- **The lab is internal.** It moved to `hypotrek.lab`, needs the `lab` extra, and is left out of the command's help. Installing
  HypoTrek now brings only numpy.

### Added

- **Explain a training run** ([guide](docs/explain-runs.md)). A flight recorder for PyTorch
  (`hypotrek.recorder.Recorder`), a check of what a run could not explain before it starts
  (`hypotrek preflight`), and a verdict afterwards that names a cause only when the recorded signals
  support it (`hypotrek explain`).
- **A Claude Code plugin** that holds an unrecorded PyTorch training run once, makes the recorder
  importable without installing it, and has Claude read the verdict before the next run.
- **A failure map**: what could go wrong in a run, what must be logged to tell, and what is left
  afterwards, as a page and as an Obsidian canvas. Projects can add their own risks.
- **A reason map** (`python -m hypotrek.why`): for one question about a result, the possible reasons, the number
  to log and the side run for each, and a conclusion for every reason after the runs.
- **How a change works**: a reason can now name the change it explains (`of`), and a side run with only the simpler
  effect tests it. Claude Code concluded 4 of 6 such questions with this step and 0 of 6 without.
- **The start of a second brain** (`python -m hypotrek.brain`): conclusions saved as Markdown notes with the setup they were
  tested in, and a check of which still hold when something has changed. Claude Code settled 14 of 14 old
  conclusions with it and 9 of 14 without.
- **An adviser** (`python -m hypotrek.brain next`): learns from all notes which settings and signs in the log go together with a gain
  from each change, says what to expect today, and drafts the next reason map from it. In 32 sessions on 16 small
  projects, Claude Code improved the model by 0.139 on average with it and by 0.095 without.
- **Improving a model over many runs**: the skill now leaves the search free and takes the best version apart with the last third of the runs. On
  a real problem (24 sessions, `benchmarks/real_project`) Claude Code concluded 3.1 questions about why with the plugin and 0.6 without, but its models were
  better without the plugin in 11 of 12 pairs.
- The tests of these and of the additions that failed (`benchmarks/next_four`).
- A test of whether Claude Code can say why a result came out as it did, with and without the plugin
  (`benchmarks/why_benchmark`). In the full test, plain Claude Code
  concluded 0 of 18 reasons and the plugin 18 of 18, on small comparisons written by the plugin's author.
- A benchmark of the explanations with two rounds. The first missed its pass mark and is kept.

### Documentation

- The README describes v0.3.0, separates functional verification from comparative evidence, and
  has a Mermaid architecture diagram and a quick start that needs no API keys or GPU.
- Installation instructions pin the `v0.3.0` tag, since HypoTrek is not published on PyPI.
- The validation record states more precisely what concurrent multi-agent work has been run, and
  gives the current test count. Architecture, integration guides, roadmap, contributing and
  security documents were brought up to date.
- Added `CITATION.cff`, issue templates and a benchmark index. The benchmark protocols and results
  are unchanged.

## [0.3.0] - 2026-12-09

This release lets several independent agents work on one study under managed governance, and
reports what that was found to be worth. In a pre-registered 2 × 2 benchmark (one agent or a team
of two, with or without HypoTrek; Claude Code and Codex; 32 cells), no arm was detectably better
than any other, and teams used about five times the agent sessions. Single-agent use remains the
default; collaboration is offered for independent review and accountability.
[docs/validation.md](docs/validation.md) has the full results, including the pilots.

### Added

- Collaborative studies (`hypotrek collab start|resume|status|cancel`, extra `a2a`): a
  deterministic coordinator delegates tasks to agents over A2A (Agent2Agent 1.0, loopback,
  bearer-token authenticated), each agent behind its own endpoint driving the Claude Code or
  Codex CLI. An adaptive protocol (the default) uses a second agent only where judgement is
  needed: a lead investigates, a critic reviews with a deterministic risk dossier, and revision
  rounds happen only after an objection. The coordinator confirms approved hypotheses, runs the
  replication checks and evaluates the holdout itself. Lead sessions can persist across tasks.
- Agent identities and tokens (`hypotrek agents add|list|revoke`), with capabilities.
- Managed governance: pre-registered candidates bound by fingerprint, independent review before a
  confirmatory run, no self-review, findings confirmed only after independent replication, an
  approved freeze before the single holdout evaluation, and a shared task board.
- Replication planned per hypothesis: resample robustness and seed robustness, which can
  contradict a verdict, kept apart from exact reruns, which only show reproducibility. The first
  informative attempt by a non-author is the designated one. Findings can be "contradicted by
  replication".
- Collaboration benchmark (`benchmarks/collab_benchmark`): protocol, harness, calibration,
  analysis, and the Stage 1, Stage 2 and Stage 3 records. Two harder task families in the agent
  benchmark (`loan_default_v3`, `patient_response_v3`) with several post-outcome columns.

### Fixed

- Concurrency: budgets, deduplication and hypothesis state changes are admitted in single
  transactions, with idempotency keys, so agents acting at the same time cannot overrun them.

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
