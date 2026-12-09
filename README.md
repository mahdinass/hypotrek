# HypoTrek

**An MCP research lab that turns Claude Code, Codex, and other MCP agents into careful machine learning researchers.**

HypoTrek is not another AI agent. It is the *laboratory* an agent works in: a local MCP server that
registers datasets, runs experiments in isolated processes, scores them itself, and keeps a signed,
persistent record of every hypothesis, experiment, piece of evidence, and finding. The agent does the
thinking. HypoTrek makes sure the thinking is tested against real, executed results, that comparisons
are fair, and that nothing learned is forgotten between sessions or between agents.

It runs on your own hardware, needs no API keys or paid services of its own, and works with any agent
that speaks the [Model Context Protocol](https://modelcontextprotocol.io).

```
                 ┌──────────────── your agent (Claude Code, Codex, ...) ────────────────┐
                 │ reads data profiles · proposes hypotheses · designs experiments ·    │
                 │ interprets evidence · decides what to try next                       │
                 └──────────────────────────────┬────────────────────────────────────────┘
                                                │ MCP (28 tools)
┌───────────────────────────────────────────────▼───────────────────────────────────────────────┐
│ HypoTrek lab                                                                                  │
│  data guard ─ sealed, encrypted holdout · frozen CV folds · leakage scan                      │
│  runner     ─ async jobs · budgets · timeouts · sandboxed code that never sees eval labels    │
│  evidence   ─ metrics computed by HypoTrek · paired corrected t-tests · pre-registered verdicts│
│  memory     ─ hypotheses, runs, findings, notes in a signed, hash-chained SQLite ledger       │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Why HypoTrek

Letting an LLM agent loose on `train.py` produces fast results and quiet mistakes: tuning on the test
set, leaky features, cherry-picked seeds, claims nobody can trace back to a run, and the same failed
idea tried again next week. HypoTrek moves the scientific guardrails out of the prompt and into the
infrastructure:

| Risk | What HypoTrek does |
|---|---|
| **Test-set overfitting** | The holdout is split off at registration, encrypted at rest, and reachable only through `holdout_evaluate`, which is budgeted (2 per study by default) and logged with a justification. |
| **Data leakage** | Preprocessing is fitted inside each training fold. Registration flags identifier columns, single features with suspiciously high predictive power, and rows duplicated across the split. Runs that use flagged columns are marked everywhere and ranked below all other runs. |
| **Fabricated or misreported results** | Experiment code runs in a sandbox subprocess that receives evaluation rows *without labels* and returns predictions. HypoTrek computes every metric, signs it, and reports it. The agent cannot write a number into the ledger. |
| **Unfair comparisons** | Every run on a dataset uses the same frozen folds. `runs_compare` and `hypothesis_conclude` use a paired, Nadeau-Bengio corrected t-test, and the report applies a Holm correction across all hypothesis tests. |
| **HARKing and p-hacking** | Hypotheses are registered with a direction and minimum effect *before* the runs that test them. The verdict comes from the confidence interval; overriding it needs a written reason, and post-hoc conclusions are flagged. The primary metric is fixed when the study is created. |
| **Redundant experiments** | Experiment specs are fingerprinted; an identical run returns the existing result instead of spending compute. `knowledge_search` surfaces similar and refuted hypotheses before new ones are proposed. |
| **Runaway compute** | Per-study budgets for runs, compute seconds, and holdout evaluations; per-run timeouts; a concurrency limit; cancellation. |
| **Irreproducibility** | Each result records data, split, and code hashes, the seed, and package versions. `run_reproduce` re-executes a run and checks the fold scores match exactly. `ledger_verify` detects edits to the history. |

## Install

HypoTrek needs Python 3.10+ and works on Linux, macOS, and Windows. With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/mahdinass/hypotrek
hypotrek doctor
```

or with pip in a virtual environment: `pip install git+https://github.com/mahdinass/hypotrek`.
Add `[boosting]` for XGBoost and LightGBM: `uv tool install "hypotrek[boosting] @ git+https://github.com/mahdinass/hypotrek"`.

## Connect your agent

HypoTrek is a stdio MCP server. Each project keeps its lab in `./.hypotrek` by default (override with
`--lab` or `HYPOTREK_LAB`).

**Claude Code**

```bash
claude mcp add hypotrek -- hypotrek serve
```

**OpenAI Codex**

```bash
codex mcp add hypotrek -- hypotrek serve
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.hypotrek]
command = "hypotrek"
args = ["serve"]
tool_timeout_sec = 120
startup_timeout_sec = 60
required = true
```

Any other MCP client can launch `hypotrek serve` over stdio the same way. `hypotrek serve --transport http`
serves streamable HTTP on `127.0.0.1:8765` instead; it has no authentication, so keep it on localhost.

`hypotrek setup claude` and `hypotrek setup codex` print the exact commands for your machine. Details,
project-scoped configs, and troubleshooting: [Claude Code guide](docs/integrations/claude-code.md),
[Codex guide](docs/integrations/codex.md).

## Run a study

Open your agent in a project folder and give it an objective, for example:

> Using the HypoTrek tools, find out what drives churn in `synthetic:churn` and build the best
> leakage-free model by ROC AUC. Follow the HypoTrek research protocol and finish with a study report.

Claude Code can also load the built-in prompt: `/mcp__hypotrek__research_session`.

A typical session looks like this:

1. `lab_overview` resumes any earlier work in the lab.
2. `dataset_register` seals a holdout and freezes folds; `dataset_profile` shows leakage warnings and
   how the target varies across features.
3. `study_create` fixes the objective, primary metric, and budget.
4. Baselines, then a loop of `hypothesis_propose` → `experiment_run` → `run_status` →
   `hypothesis_conclude` → `run_diagnose`, with `note_add` and `finding_record` along the way.
5. `holdout_evaluate` once on the final candidate, then `study_report`.

Because the ledger is shared, a study started in Claude Code can be continued in Codex (and the other
way round). Every action is attributed to the agent that took it.

### Try it without an agent

[`examples/scripted_study.py`](examples/scripted_study.py) drives the full protocol through MCP with no
LLM involved, on a synthetic dataset whose ground truth is known (a planted leak, an interaction, and a
non-linear effect):

```bash
git clone https://github.com/mahdinass/hypotrek && cd hypotrek
uv sync
uv run python examples/scripted_study.py
```

## Data sources and models

- **Data:** CSV, TSV, or Parquet files; scikit-learn bundled datasets (`sklearn:breast_cancer`,
  `sklearn:wine`, ...); OpenML (`openml:<id>`, downloads); built-in synthetic benchmarks with known
  mechanisms (`synthetic:churn`, `synthetic:friedman`). Stratified, grouped, and time-ordered splits.
- **Tasks:** binary and multiclass classification, regression.
- **Declarative models:** dummy, linear/logistic, k-NN, SVM, decision tree, random forest, extra trees,
  histogram gradient boosting, gradient boosting, MLP, naive Bayes, and optionally XGBoost, LightGBM and
  a PyTorch network (`torch_mlp`, `pip install 'hypotrek[torch]'`), with configurable preprocessing and
  row-wise derived features.
- **Code mode:** any Python file that defines `build_model(params, schema)` and returns a
  scikit-learn compatible estimator. See [`examples/custom_model.py`](examples/custom_model.py). Custom
  PyTorch networks plug in through `hypotrek.torch_models.TorchClassifier` / `TorchRegressor`.
- **Final models:** `model_export` refits the chosen run on all rows; `model_predict` scores new data.
- **Evidence:** `hypotrek evidence export` writes a signed bundle that anyone can check with
  `hypotrek evidence verify`, without access to your lab.
- **Diagnostics:** confusion and largest errors, performance by feature slice, calibration (ECE),
  permutation importance, prediction instability across CV repeats, fold variance.

## Documentation

- [Architecture](docs/architecture.md): components, data flow, and design decisions
- [Scientific integrity](docs/scientific-integrity.md): the guarantees and their limits (threat model)
- [Validation](docs/validation.md): what has been demonstrated with real agents, and what has not
- [Collaborative studies](docs/collaboration.md): several agents on one study, over A2A, under
  managed governance (and what it was found to be worth)
- [Tool reference](docs/tools.md): every MCP tool
- [Extending HypoTrek](docs/extending.md): new data sources, models, and analyses
- [Claude Code](docs/integrations/claude-code.md) and [Codex](docs/integrations/codex.md) integration
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## Validation

Before release, HypoTrek was tested with real agents on data whose ground truth they were not told
([details](docs/validation.md)):

- **A controlled benchmark (0.2.0).** Claude Code and Codex each solved three planted-structure
  tasks across three seeds, once with an ordinary Python environment and once with HypoTrek: 36
  sessions, with the protocol fixed in advance. On the primary outcome, external regret against the
  true function, there was **no detectable difference** (pooled standardised difference −0.17,
  95% CI [−0.84, 0.43]). HypoTrek helped clearly on the regression task with non-linear effects
  and was slightly worse on the two classification tasks. Both conditions avoided the planted leak
  in every session. With HypoTrek, Claude Code used about twice the output tokens.
- **Collaboration (0.3.0).** A pre-registered 2 × 2 benchmark (one agent or a team of two, with
  or without HypoTrek; Claude Code and Codex; 32 cells, 107 agent sessions) on two task families
  with a post-outcome column that only reasoning can catch. **No arm was detectably better than
  any other** on any outcome: every cell, single agents included, excluded every post-outcome
  column, and regret differed by at most 0.0025 AUC on average. Teams used about five times the
  agent sessions. Collaboration is therefore offered as an option for independent review and
  accountability, not as a way to get better results; single-agent use remains the default.
- **GPU.** On a rented NVIDIA GPU, a PyTorch MLP matched its CPU result 2.9× faster and reproduced
  exactly. An agent-written CNN was tested through a hypothesis. A GPU-trained model predicted
  correctly on a machine with no GPU, after a bug this validation found was fixed.

- **Claude Code** worked out a hidden regression function from an anonymous CSV file in 12 runs. It found
  the exact form of the generator, `sin(π·x0·x1)`, `(x2 − 0.5)²`, linear x3 and x4, and five noise
  features, at CV RMSE 0.979 against a noise floor of 1.0. **Codex** then resumed that study with no
  shared context and confirmed the model once on the sealed holdout (RMSE 1.019).
- **Codex** investigated the churn benchmark, excluded the planted leak and the identifier, and found
  contract type to be the dominant driver (CV ROC AUC 0.852). **Claude Code** resumed it and confirmed it
  on the holdout (0.841), noting that the small gain over logistic regression did not hold up.
- The scripted example, the test suite (Linux, macOS, Windows), and installation from a clean clone pass.

## Status and limitations

HypoTrek is alpha software. What works today is the tabular supervised-learning workflow: binary and
multiclass classification and regression on data that fits in memory. Known limitations:

- The default sandbox is a separate process with a scrubbed environment and time and memory limits. It
  keeps evaluation labels and secrets away from experiment code but is not a security boundary against
  malicious code. The optional Docker backend adds network and filesystem isolation (tested on Linux).
  See [safeguards and security boundaries](docs/scientific-integrity.md#safeguards-and-security-boundaries).
- PyTorch models are tested on CPU on Linux, macOS and Windows. GPU use has been validated end to
  end on one NVIDIA GPU type (see [validation](docs/validation.md)); multi-GPU and Apple MPS have not.
- Image, text and time-series forecasting workflows are not supported yet.
- Fitted model internals (such as coefficients) are not reported; agents see prediction-based metrics
  and diagnostics only.

Planned work is listed in the [roadmap](docs/extending.md#roadmap-not-yet-implemented). Feedback and
contributions are welcome.

## License

[Apache License 2.0](LICENSE)
