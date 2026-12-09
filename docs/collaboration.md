# Collaborative studies

HypoTrek 0.3 lets several independent agents work on one study: for example a Claude Code session
and a Codex session that explore separately, review each other's plans, run the approved
experiments, replicate each other's results and agree on a final model. This page explains how to
run one and what is guaranteed. The design and the evidence behind it are in
[design/v0.3-design.md](design/v0.3-design.md); the measured effect of collaboration is in
[validation.md](validation.md).

**What it is worth.** In HypoTrek's pre-registered benchmark (32 cells, Claude Code and Codex),
a team of two was not detectably better than one agent, with or without HypoTrek, and used about
five times the agent sessions ([results](../benchmarks/collab_benchmark/results/stage3.md)). Use a
collaborative study when independent review, a separation of duties or an auditable record of
who decided what has value of its own, not to get a better model.

Single-agent use is unchanged: an agent connected over MCP works exactly as in 0.2, and nothing
on this page is needed for it.

## The pieces

```
                         ┌────────────── coordinator (software, no model) ──────────────┐
                         │ phase protocol · task board · holdout · report · bundle      │
                         └───────┬──────────────────────────────────────────┬────────────┘
                     A2A (JSON-RPC, bearer token)                 A2A (JSON-RPC, bearer token)
                         ┌───────▼────────┐                         ┌───────▼────────┐
                         │ A2A endpoint   │                         │ A2A endpoint   │
                         │ agent "claude" │                         │ agent "codex"  │
                         │ claude -p ...  │                         │ codex exec ... │
                         └───────┬────────┘                         └───────┬────────┘
                       MCP, agent token A                          MCP, agent token B
                         ┌───────▼──────────────────────────────────────────▼────────┐
                         │ HypoTrek lab: one study with managed governance           │
                         │ identities · reviews · freezes · replications · tasks     │
                         └────────────────────────────────────────────────────────────┘
```

- **Identities.** Every agent is registered in the lab and gets a token (`hypotrek agents add`).
  Its MCP server presents the token (`HYPOTREK_AGENT_TOKEN`), so everything it does is recorded
  under its name and it cannot act as another agent. Capabilities (`coordinate`, `hypothesize`,
  `experiment`, `review`, `replicate`) say what it may do.
- **Managed governance.** A study created with `governance="managed"` enforces the rules below in
  the lab itself, whichever agent or transport makes the call.
- **The coordinator** is deterministic software. It runs a fixed phase protocol, delegates each
  task to an agent over A2A, mirrors every delegation on the study's task board, and does what no
  participant should: the single holdout evaluation of the reviewed final candidate, the report
  and the evidence bundle.
- **A2A** ([Agent2Agent protocol](https://a2a-protocol.org/latest/specification/), version 1.0,
  through the official `a2a-sdk`) is only the transport between the coordinator and the agents.
  Each agent endpoint publishes an Agent Card, accepts tasks as structured messages, reports
  their lifecycle (submitted, working, completed, failed, canceled, rejected) and returns a
  structured artifact. Claude Code and Codex do not speak A2A themselves; each endpoint drives its
  agent's documented headless CLI.

## Rules enforced in a managed study

| Rule | Enforced by |
|---|---|
| Every write is made by a registered, non-revoked agent with the needed capability | `governance.require` on every mutating call |
| A confirmatory hypothesis binds its exact candidate and reference when it is registered | `plan` is resolved to a spec fingerprint; any other run is refused as its candidate |
| Its candidate runs only after another agent approves the hypothesis | `admit_run` checks the review state |
| No agent reviews its own work | `submit_review` refuses it |
| The statistical verdict cannot be overridden | `check_conclusion` |
| A finding is `provisional` until another agent reviews it, and `confirmed` only once its hypotheses were replicated by another agent with the same verdict | `finding_state`, derived from the records |
| One final candidate is frozen before the holdout, and the freeze must be approved by another agent | `freeze_candidate`, `admit_holdout` |
| Only the coordinator evaluates the holdout, once, for the frozen candidate | `admit_holdout` (coordinate capability, approved freeze) |
| A holdout whose rows were revealed elsewhere is not counted as independent confirmation | holdout lineage |
| Budgets, deduplication and hypothesis state changes stay correct when agents act at the same time | single-transaction admission; compare-and-set state changes; idempotency keys |

## Running one

Install the extra and make sure the agent CLIs are signed in:

```bash
uv tool install "hypotrek[a2a] @ git+https://github.com/mahdinass/hypotrek@v0.3.0"
```

Register a dataset (`hypotrek` CLI or any MCP agent), then start a collaboration. The coordinator
creates the managed study, registers one identity per agent and the coordinator's own, starts one
A2A endpoint process per agent on loopback, and runs the protocol:

```bash
hypotrek collab start --dataset churn --title "Churn drivers" \
    --objective "What drives churn, and how well can we predict it for new customers?" \
    --agent claude=claude:opus --agent codex=codex:gpt-6.1-sol --task-minutes 25
```

| command | what it does |
|---|---|
| `hypotrek collab start ... --no-run` | set up only |
| `hypotrek collab resume <study>` | continue from the first unfinished phase (re-delivered tasks are deduplicated) |
| `hypotrek collab status <study> [-v]` | phase, task board, delegations with their A2A task ids and timings |
| `hypotrek collab cancel <study>` | the running coordinator cancels its in-flight A2A tasks and stops |
| `hypotrek report <study>` | the report, including contributions, reviews, replications and the task board |
| `hypotrek evidence export <study>` | a signed bundle that also contains reviews, freezes, tasks and agent identities |
| `hypotrek agents add/list/revoke` | manage identities yourself (for agents you connect by hand) |

Agents you connect yourself can take part in a managed study too: register each with
`hypotrek agents add <name>` and put the printed token in that agent's MCP server environment as
`HYPOTREK_AGENT_TOKEN`.

### The adaptive protocol (default)

A second reasoning agent is brought in only where a judgement is needed that software cannot
make, and only as often as the evidence calls for. Everything software can do reliably, the
coordinator does itself.

| step | who | when |
|---|---|---|
| investigate | the lead (primary researcher) | always: setup if needed, exploration, confirmatory hypotheses with plans |
| critique | the critic | if hypotheses are waiting: approve or object, with a software risk dossier attached |
| revise, re-review | lead, then critic | only after an objection or an alternative hypothesis |
| confirm | coordinator (software) | runs each approved candidate exactly as registered and concludes it |
| replicate | coordinator (software) | runs the checks that could contradict each verdict (see below) |
| finalize | the lead | freeze one final candidate with a justification |
| final review | the critic | approve or object to the freeze, with the final dossier |
| refinalize, last review | lead, then critic | only once, after an objection to the freeze |
| close | coordinator | holdout evaluation of the approved freeze, report, evidence bundle |

With nothing objected to, a collaboration takes five agent sessions. With `persistent_sessions`,
the lead keeps one CLI session across its tasks (Claude `--resume`, Codex `exec resume`) instead of
rebuilding its context each time.

The **risk dossier** is deterministic: the dataset's registration warnings, the study audit's
issues, what each hypothesis commits to (candidate, reference, expected direction, minimum
effect) and, at the final review, the verdicts, replication results and freezes. It tells the
critic where to look; it does not judge.

**Replication** is planned per hypothesis (`governance.replication_plan`) and can contradict a
verdict:

| check | when | what it shows |
|---|---|---|
| exact rerun | always available | reproducibility only; it cannot disagree, so it never counts as replication |
| resample robustness | unless the data have a time order | the candidate and its reference on a fresh cross-validation partition reach the same verdict |
| seed robustness | when the model depends on its seed | another training seed reaches the same verdict (moot, and not required, if the scores are identical) |
| independent reimplementation | recommended for code-mode candidates | another agent's implementation agrees |

The first informative attempt by a non-author is the designated one; a later, more favourable
rerun cannot replace it. A finding whose hypothesis is contradicted is shown as "contradicted by
replication". Sensitivity analysis, external validation and claim replication remain the
researchers' work and are recorded as ordinary hypotheses and findings.

### The full protocol

`protocol="full"` keeps the original fixed protocol, in which every agent explores, reviews,
confirms and replicates in parallel. It was used in the Stage 1 and Stage 2 studies, and the
Stage 2 pilots found it cost two to seven times the resources of one agent with no visible
benefit ([results](../benchmarks/collab_benchmark/results/stage2-pilot.md)).

Each task has a deadline; at the deadline the coordinator cancels it over A2A, and the endpoint
stops the agent's process tree.

## Security boundaries

- **Endpoints bind to loopback only** and refuse anything else. Every request except the public
  Agent Card needs the endpoint's bearer token (a fresh random secret per agent and collaboration).
  There is no TLS on loopback: the tokens protect against other local users and processes on a
  shared machine, not against a compromised account. Expose an endpoint to a network only behind
  an authenticated, encrypted proxy.
- **Agent tokens** are shown once and stored only as keyed hashes. The coordinator keeps the tokens
  it issued in `<lab>/collab/<study>/secrets.json`, readable only by the owner (on Windows the file
  inherits the folder's permissions). Revoke an identity with `hypotrek agents revoke`.
- **Restricted agents.** In collaborative studies the agents run with no shell and no file tools:
  only HypoTrek's MCP tools, and an MCP configuration that contains HypoTrek alone.
- **A2A carries instructions, not authority.** What an agent may do is decided by its lab identity
  and the study's governance, never by the content of an A2A message. A message that was already
  processed is not executed again, and the lab's idempotency keys protect the research state
  independently of the transport.
- The agents' model providers are reached by their own CLIs, under your own subscriptions.
  HypoTrek makes no model API calls and holds no API keys.

## Limits

- The coordinator is one process on one machine; endpoints are local. Remote agents are possible
  in principle (A2A is a network protocol) but were not tested.
- Parallel work by two agents on one study was exercised with real agents in Stage 1 and the
  Stage 2 pilots (the full protocol); the adaptive protocol runs its agents one after the other.
  Larger teams have not been tried.
- The phase protocol is one fixed way of organising a team. Free-form agent-to-agent messaging is
  deliberately not provided.
- Agents cannot be forced to do good work: governance makes the record honest and the rules
  binding, not the reviews insightful.
