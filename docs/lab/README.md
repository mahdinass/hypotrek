# The HypoTrek lab (frozen)

> **Not offered as a tool any more.** This is what HypoTrek was up to v0.3.0: a local MCP server in which coding agents
> ran pre-registered experiments on tabular data. Two pre-registered benchmarks found no detectable difference in model
> quality ([Evidence](#evidence)), and work moved to the [reason map](../explain-runs.md). The code is in
> `src/hypotrek/lab`, is not developed further, and stays only so that its tests and the recorded benchmarks have
> something to run against. The agent teams (A2A) described here are removed; see [collaboration](collaboration.md).
> To use either, install [v0.3.0](https://github.com/mahdinass/hypotrek/tree/v0.3.0), whose own README explains the setup.

This page is kept as the description of what was built and what was found.

## What it is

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
result it reports is checked against the ledger. Details: [architecture](architecture.md),
[collaboration](collaboration.md).

## What has been implemented and verified

"Verified" here means **functional verification**: the capability was exercised for real and
behaved as specified. It says nothing about whether it produces better research; that is
covered separately under [Evidence](#evidence).

| Capability | Status | Where it was verified |
|---|---|---|
| MCP server (35 tools, stdio and streamable HTTP) | Implemented, tested on Linux, macOS, Windows | CI; [tool reference](tools.md) |
| Claude Code and Codex as clients, including one agent resuming the other's study | Verified with real agents | [validation](../validation.md#blind-cross-agent-studies-with-claude-code-and-codex) |
| A2A collaboration: each agent an independent headless CLI session with its own identity | Verified with real agents (Claude Code + Codex, and same-model teams) | [Stage 1](../../benchmarks/collab_benchmark/results/stage1/README.md), [Stage 3](../../benchmarks/collab_benchmark/results/stage3.md) |
| Concurrent agents on one study (parallel exploration and review) | Verified with real agents in Stage 1 and the Stage 2 pilots; races covered by deterministic tests | [Stage 1](../../benchmarks/collab_benchmark/results/stage1/README.md), [Stage 2](../../benchmarks/collab_benchmark/results/stage2-pilot.md), `tests/lab/test_concurrency.py` |
| Adaptive orchestration (revision rounds only after an objection; confirmation and replication done in software) | Verified in 16 team cells | [Stage 3](../../benchmarks/collab_benchmark/results/stage3.md#process-teams-descriptive) |
| Atomic budgets, deduplication and state changes under concurrency | Implemented; each race reproduced on 0.2.0 and tested after the fix | [design §2](v0.3-design.md#2-concurrency-audit) |
| Scientific governance and a single controlled holdout evaluation | Implemented, tested, used in every HypoTrek team cell | [guide in v0.3.0](https://github.com/mahdinass/hypotrek/blob/v0.3.0/docs/collaboration.md#rules-enforced-in-a-managed-study) |
| Replication checks that can contradict a verdict | Verified: contradicted 6 of 24 verdicts in Stage 3 | [Stage 3](../../benchmarks/collab_benchmark/results/stage3.md) |
| Signed, verifiable evidence (hash chain, Ed25519 bundles) | Implemented and tested; works offline | [scientific integrity](scientific-integrity.md) |
| GPU training and exact reproduction (PyTorch) | Partially validated: one NVIDIA GPU type | [GPU results](../../benchmarks/gpu_validation/RESULTS.md) |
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
  leak. ([results](../validation.md#controlled-benchmark-claude-code-and-codex-with-and-without-hypotrek-020),
  [protocol](../../benchmarks/agent_benchmark/PROTOCOL.md))
- **v0.3.0 collaboration benchmark, 32 cells, 107 agent sessions.** A pre-registered 2 × 2 design
  (one agent or a team of two, with or without HypoTrek) in a Claude Code block and a Codex block.
  **No arm was detectably better than any other** on any outcome. Every cell, single agents
  included, excluded every post-outcome column; mean regret differed between arms by at most
  0.0025 AUC. Teams used about five times the agent sessions. Hints that did not reach the
  interval threshold: fewer false discoveries in the HypoTrek arms, and a more accurate
  performance estimate for one agent with HypoTrek. Mechanism recall was, if anything, lower with
  HypoTrek. ([results](../../benchmarks/collab_benchmark/results/stage3.md),
  [protocol](../../benchmarks/collab_benchmark/PROTOCOL.md))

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
[docs/validation.md](../validation.md).

## Running it from this repository

For work on its tests or benchmarks only:

```bash
uv sync                                               # the dev setup includes the `lab` extra
uv run pytest tests/lab
uv run python docs/lab/examples/scripted_study.py     # a complete study over MCP, no API keys
```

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
  [safeguards and security boundaries](scientific-integrity.md#safeguards-and-security-boundaries).
- Leakage detection is heuristic: a post-outcome column that is only moderately predictive is not
  flagged. Domain review is still needed.
- GPU support is validated on one NVIDIA GPU type; multi-GPU and Apple MPS are untested.
- Collaborative studies run on one machine with loopback endpoints; remote agents are untested.
- The evidence for any practical benefit is limited and so far null, as described above.
