# HypoTrek

**A local MCP research lab in which AI coding agents such as Claude Code and Codex run
hypothesis-driven, auditable machine learning experiments.**

[![CI](https://github.com/mahdinass/hypotrek/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahdinass/hypotrek/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mahdinass/hypotrek?sort=semver)](https://github.com/mahdinass/hypotrek/releases/tag/v0.3.0)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

> **Project status: experimental research software, v0.3.0. Active feature development is paused.**
> The capabilities described below are implemented and tested. Whether they give agents a
> practical advantage over an ordinary coding environment has **not** been established: two
> pre-registered benchmarks found no detectable difference in model quality (see
> [Evidence](#evidence)). Bug reports, research feedback and contributions are still welcome.

**Contents:** [What it is](#what-hypotrek-is) ·
[How it differs](#how-it-differs) ·
[Architecture](#architecture) ·
[What has been verified](#what-has-been-implemented-and-verified) ·
[Evidence](#evidence) ·
[Quick start](#quick-start-no-api-keys-no-gpu) ·
[Connect an agent](#connect-claude-code-or-codex) ·
[Limitations](#limitations) ·
[Documentation](#documentation) ·
[Citing](#citing-hypotrek)

## What HypoTrek is

When an LLM agent is given a Python environment and asked to "find the best model", it is fast,
and it makes quiet methodological mistakes that are hard to see afterwards: tuning on the test
set, keeping a leaky column, reporting the luckiest seed, citing a number no run produced, or
retrying an idea that already failed.

HypoTrek moves the scientific guardrails out of the prompt and into infrastructure. It is an
[MCP](https://modelcontextprotocol.io) server that the agent uses as its laboratory:

- **The agent reasons; the lab measures.** The agent proposes hypotheses and designs experiments.
  HypoTrek runs them in a sandboxed subprocess that never sees evaluation labels, computes every
  metric itself and signs the result. No tool accepts a metric from the agent.
- **Method is enforced, not requested.** Hypotheses are pre-registered with a direction and a
  minimum effect. Every run on a dataset uses the same frozen folds, verdicts come from a corrected
  paired test, and the holdout is encrypted and budgeted.
- **Everything is on the record.** Hypotheses, runs, verdicts, findings and notes go into a signed,
  hash-chained SQLite ledger that later sessions and other agents can resume. A study can be
  exported as a signed evidence bundle that anyone can verify without access to the lab.

HypoTrek runs on your own machine and makes no model API calls. It handles tabular supervised
learning (classification and regression) with scikit-learn, optional XGBoost and LightGBM,
PyTorch, and agent-written model code.

## How it differs

| | Coding agent with a Python shell | Experiment tracker (MLflow, W&B, ...) | HypoTrek |
|---|---|---|---|
| Who computes the reported metrics | the agent's own script | whatever the caller logs | the lab, from predictions on held-back labels |
| Test-set access | unrestricted | not controlled | encrypted, budgeted, justified, logged |
| Comparisons between runs | ad hoc | ad hoc | same frozen folds, Nadeau–Bengio corrected paired test |
| Claims | free text | free text | pre-registered hypotheses with rule-based verdicts and audits |
| Tamper evidence | none | none | HMAC hash chain and Ed25519-signed evidence bundles |
| Flexibility | highest | n/a | lower: only what the tools expose, plus code-mode models |

HypoTrek is not an agent and not an AutoML system. It complements the agent you already use.

## Architecture

```mermaid
flowchart TB
    subgraph single["Single agent: recommended default"]
        agent["Claude Code, Codex,<br/>or any MCP client"]
    end

    subgraph team["Optional multi-agent collaboration"]
        direction TB
        coord["Coordinator<br/>(deterministic, no LLM)"]
        lead["Lead agent<br/>(own A2A endpoint)"]
        critic["Critic agent<br/>(own A2A endpoint)"]
        coord -- "A2A tasks" --> lead
        coord -- "A2A tasks" --> critic
    end

    subgraph lab["HypoTrek lab: local MCP server"]
        gov["Scientific governance<br/>pre-registration,<br/>verdict rules,<br/>reviews, holdout"]
        run["Experiment execution<br/>worker + sandbox,<br/>lab-computed metrics"]
        ledger[("Shared evidence ledger<br/>signed hash chain")]
        gov --> run --> ledger
    end

    agent -- "MCP" --> lab
    lead -- "MCP + agent token" --> lab
    critic -- "MCP + agent token" --> lab
    coord -. "holdout, report" .-> lab
    lab --> bundle["Signed evidence bundle<br/>verifiable offline"]
```

**MCP and A2A do different jobs.** [MCP](https://modelcontextprotocol.io) connects an agent to the
lab's 35 tools; it is all a single agent needs. [A2A](https://a2a-protocol.org/) (Agent2Agent 1.0)
is used only in optional collaborative studies, to let a deterministic coordinator delegate tasks
to separate agent processes and track their lifecycle. A2A carries instructions, not authority:
what each agent may do is decided by its lab identity and the study's governance, and every
result it reports is checked against the ledger. Details: [architecture](docs/architecture.md),
[collaboration](docs/collaboration.md).

## What has been implemented and verified

"Verified" here means **functional verification**: the capability was exercised for real and
behaved as specified. It says nothing about whether it produces better research; that is
covered separately under [Evidence](#evidence).

| Capability | Status | Where it was verified |
|---|---|---|
| MCP server (35 tools, stdio and streamable HTTP) | Implemented, tested on Linux, macOS, Windows | CI; [tool reference](docs/tools.md) |
| Claude Code and Codex as clients, including one agent resuming the other's study | Verified with real agents | [validation](docs/validation.md#blind-cross-agent-studies-with-claude-code-and-codex) |
| A2A collaboration: each agent an independent headless CLI session with its own identity | Verified with real agents (Claude Code + Codex, and same-model teams) | [Stage 1](benchmarks/collab_benchmark/results/stage1/README.md), [Stage 3](benchmarks/collab_benchmark/results/stage3.md) |
| Concurrent agents on one study (parallel exploration and review) | Verified with real agents in Stage 1 and the Stage 2 pilots; races covered by deterministic tests | [Stage 1](benchmarks/collab_benchmark/results/stage1/README.md), [Stage 2](benchmarks/collab_benchmark/results/stage2-pilot.md), `tests/test_concurrency.py` |
| Adaptive orchestration (revision rounds only after an objection; confirmation and replication done in software) | Verified in 16 team cells | [Stage 3](benchmarks/collab_benchmark/results/stage3.md#process-teams-descriptive) |
| Atomic budgets, deduplication and state changes under concurrency | Implemented; each race reproduced on 0.2.0 and tested after the fix | [design §2](docs/design/v0.3-design.md#2-concurrency-audit) |
| Scientific governance and a single controlled holdout evaluation | Implemented, tested, used in every HypoTrek team cell | [collaboration](docs/collaboration.md#rules-enforced-in-a-managed-study) |
| Replication checks that can contradict a verdict | Verified: contradicted 6 of 24 verdicts in Stage 3 | [Stage 3](benchmarks/collab_benchmark/results/stage3.md) |
| Signed, verifiable evidence (hash chain, Ed25519 bundles) | Implemented and tested; works offline | [scientific integrity](docs/scientific-integrity.md) |
| GPU training and exact reproduction (PyTorch) | Partially validated: one NVIDIA GPU type | [GPU results](benchmarks/gpu_validation/RESULTS.md) |
| Docker sandbox (no network, read-only filesystem) | Implemented, tested on Linux only | CI |
| Multi-GPU, Apple MPS, remote agents, data larger than memory | Not demonstrated | |

## Evidence

All numbers below come from runs that were executed and scored by code in this repository. The
protocols were committed before the confirmatory runs, and negative results are kept.

**Comparative evidence: does HypoTrek help? Not detectably, so far.**

- **v0.2.0 agent benchmark, 36 sessions.** Claude Code and Codex, each with an ordinary Python
  environment and with HypoTrek, on three planted-structure tasks and three seeds. On the primary
  outcome (external regret against the true function) there was **no detectable difference**:
  pooled standardised difference −0.17, 95% CI [−0.84, 0.43]. HypoTrek helped on the non-linear
  regression task and was slightly worse on the two classification tasks. Claude Code used about
  twice the output tokens with HypoTrek. Every session in both conditions avoided the planted
  leak. ([results](docs/validation.md#controlled-benchmark-claude-code-and-codex-with-and-without-hypotrek-020),
  [protocol](benchmarks/agent_benchmark/PROTOCOL.md))
- **v0.3.0 collaboration benchmark, 32 cells, 107 agent sessions.** A pre-registered 2 × 2 design
  (one agent or a team of two, with or without HypoTrek) in a Claude Code block and a Codex block.
  **No arm was detectably better than any other** on any outcome. Every cell, single agents
  included, excluded every post-outcome column; mean regret differed between arms by at most
  0.0025 AUC. Teams used about five times the agent sessions. Hints that did not reach the
  interval threshold: fewer false discoveries in the HypoTrek arms, and a more accurate
  performance estimate for one agent with HypoTrek. Mechanism recall was, if anything, lower with
  HypoTrek. ([results](benchmarks/collab_benchmark/results/stage3.md),
  [protocol](benchmarks/collab_benchmark/PROTOCOL.md))

Both benchmarks are small (9 to 18 pairs, 8 units), use synthetic tabular tasks, and showed
ceiling effects: the agents rarely made the mistakes HypoTrek is designed to prevent. They do not
show that HypoTrek is useless; they show that a benefit has not been demonstrated.

**Functional evidence: does it work as specified? Yes, in these checks.**

- In Stage 3 the software replication checks contradicted **6 of 24** verdicts in the HypoTrek
  team arm, all on the small, noisy patient task. The findings were marked "contradicted by
  replication"; none changed a final model.
- In Stage 1 a Claude Code and a Codex session explored the same managed study in parallel, then
  reviewed each other's work: Codex objected to three of Claude's claims with specific reasons,
  two hypotheses were revised, and the coordinator evaluated the approved model once on the
  holdout.
- Blind cross-agent studies: Claude Code recovered the exact form of a hidden regression function
  from an anonymous CSV file, and Codex resumed that study from the ledger alone and confirmed it
  on the holdout.
- On a rented NVIDIA RTX 2000 Ada, a PyTorch model matched its CPU score 2.9× faster, reproduced
  exactly, and still predicted correctly with no GPU visible, after a bug this check found was fixed.

The full record, including what has not been demonstrated, is in
[docs/validation.md](docs/validation.md).

## Quick start (no API keys, no GPU)

HypoTrek needs Python 3.10 or later and runs on Linux, macOS and Windows. It is not published on
PyPI; install the v0.3.0 tag from GitHub. [uv](https://docs.astral.sh/uv/) is recommended.

```bash
git clone --branch v0.3.0 https://github.com/mahdinass/hypotrek
cd hypotrek
uv sync
uv run python examples/scripted_study.py
```

[`examples/scripted_study.py`](examples/scripted_study.py) drives a complete study through the MCP
protocol with no LLM involved, in about 30 to 90 seconds on a laptop CPU. The synthetic churn data
has a planted leak, an identifier and a known interaction. The script registers the data (the
leak and the identifier are flagged), runs baselines, tests three pre-registered hypotheses
(the planted interaction is supported, the other two are inconclusive), evaluates the holdout
once and writes a report.

Look at the results and verify the evidence:

```bash
uv run hypotrek --lab examples/output/lab status              # datasets, studies and their ids
uv run hypotrek --lab examples/output/lab verify              # check the ledger's hash chain
cat examples/output/lab/reports/st_*.md                       # the generated study report
uv run hypotrek --lab examples/output/lab evidence export <study_id> -o churn-evidence.zip
uv run hypotrek evidence verify churn-evidence.zip            # needs only the bundle
```

`evidence verify` checks the signature, the file hashes and the event chain, and recomputes every
hypothesis test from the stored fold scores. Add `--key <fingerprint>` (from
`hypotrek --lab examples/output/lab evidence key`) to also check who signed it.

## Connect Claude Code or Codex

Install the `hypotrek` command once:

```bash
uv tool install "git+https://github.com/mahdinass/hypotrek@v0.3.0"
hypotrek doctor
```

Then register it with your agent from the project folder you want to research in. The lab is
created in `./.hypotrek` (override with `--lab` or `HYPOTREK_LAB`).

```bash
claude mcp add hypotrek -- hypotrek serve     # Claude Code
codex mcp add hypotrek -- hypotrek serve      # Codex
```

`hypotrek setup claude` and `hypotrek setup codex` print the exact configuration for your machine.
For Codex, set `tool_timeout_sec = 120` and `required = true` as described in the
[Codex guide](docs/integrations/codex.md); see also the [Claude Code guide](docs/integrations/claude-code.md).

Then give the agent an objective, for example:

> Using the HypoTrek tools, find out what drives churn in `synthetic:churn` and build the best
> leakage-free model by ROC AUC. Follow the HypoTrek research protocol and finish with a study report.

In Claude Code you can also load the built-in prompt `/mcp__hypotrek__research_session`. The
agent's model usage is billed by your own Claude or OpenAI plan; HypoTrek itself calls no models.
More objectives are in [`examples/prompts/`](examples/prompts/).

A typical session: `lab_overview` → `dataset_register` and `dataset_profile` → `study_create` →
baselines → repeated `hypothesis_propose`, `experiment_run`, `hypothesis_conclude` →
`study_audit` → one `holdout_evaluate` → `study_report`. Because the ledger is shared, a study
started in Claude Code can be continued in Codex, with every action attributed to the agent that
took it.

**Collaborative studies** (optional, `[a2a]` extra) let a lead agent and a critic agent work on
one governed study through a coordinator. They are documented separately in
[docs/collaboration.md](docs/collaboration.md), together with their measured cost.

## Explain a training run (unreleased)

Record the signals that explain a PyTorch run while it trains, so that a failure does not need a
second run to understand:

```python
from hypotrek.recorder import Recorder

rec = Recorder("runs/gru-1", goal={"metric": "val_r2", "better": "higher", "target": 0.9, "baseline": 0.0})
rec.watch(model, optimizer)                 # once, before the training loop
rec.log(step, train_loss=loss.item())       # inside it, with numbers you already have
rec.finish()
```

`hypotrek explain runs/gru-1` then says which causes the evidence supports, which it rules out and
which it cannot tell apart, with the cheapest test to confirm. See the
[guide](docs/explain-runs.md), including what it has and has not been shown to do.

In Claude Code, the plugin does this by itself. Once it is on the main branch:
`/plugin install hypotrek --marketplace mahdinass/hypotrek`

## Data and models

- **Data:** CSV, TSV or Parquet files; scikit-learn datasets (`sklearn:wine`); OpenML
  (`openml:<id>`); synthetic benchmarks with known mechanisms (`synthetic:churn`,
  `synthetic:friedman`). Stratified, grouped and time-ordered splits.
- **Models:** a catalog from dummy and linear models to gradient boosting and MLPs, optional
  XGBoost and LightGBM (`[boosting]`) and a PyTorch MLP (`[torch]`), or any scikit-learn
  compatible estimator in agent-written code ([`examples/custom_model.py`](examples/custom_model.py)).
- **Analyses:** paired comparisons, diagnostics by slice, calibration, permutation importance,
  a claims audit with selection-bias correction, exact reproduction, final model export.

## Limitations

- Tabular supervised learning only, on data that fits in memory. No text, image or forecasting
  workflows.
- The default sandbox is a subprocess with a scrubbed environment and resource limits. It keeps
  labels and secrets away from experiment code but is **not a security boundary** against
  malicious code; the optional Docker backend is stronger. An agent with shell access as your
  user can read the lab key. See
  [safeguards and security boundaries](docs/scientific-integrity.md#safeguards-and-security-boundaries).
- Leakage detection is heuristic: a post-outcome column that is only moderately predictive is not
  flagged. Domain review is still needed.
- GPU support is validated on one NVIDIA GPU type; multi-GPU and Apple MPS are untested.
- Collaborative studies run on one machine with loopback endpoints; remote agents are untested.
- The evidence for any practical benefit is limited and so far null, as described above.

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | components, data flow, design decisions |
| [Scientific integrity](docs/scientific-integrity.md) | guarantees, threat model and limits |
| [Validation](docs/validation.md) | every benchmark and check, with what has not been shown |
| [Collaborative studies](docs/collaboration.md) | several agents on one study over A2A |
| [Explain a training run](docs/explain-runs.md) | the flight recorder, the pre-run check and the verdict |
| [Tool reference](docs/tools.md) | all MCP tools |
| [Claude Code](docs/integrations/claude-code.md) · [Codex](docs/integrations/codex.md) | integration guides |
| [Extending HypoTrek](docs/extending.md) | new data sources, models and analyses; future directions |
| [v0.3 design record](docs/design/v0.3-design.md) | why collaboration and governance look the way they do |
| [Benchmarks](benchmarks/README.md) | protocols, harnesses and recorded results |
| [Changelog](CHANGELOG.md) · [Releases](https://github.com/mahdinass/hypotrek/releases) | version history |

## Contributing and support

HypoTrek is maintained on a best-effort basis by one person, and new feature work is paused.
Bug reports, reproducibility problems and research feedback are welcome as
[GitHub issues](https://github.com/mahdinass/hypotrek/issues/new/choose); small, focused pull
requests are welcome too. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first, and report
security issues privately as described in [SECURITY.md](SECURITY.md).

## Citing HypoTrek

If you use HypoTrek or its benchmark results in research, please cite the software. Citation
metadata is in [CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button produces
BibTeX and APA entries from it.

## License

[Apache License 2.0](LICENSE).
