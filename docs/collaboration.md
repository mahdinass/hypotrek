# Collaborative studies

HypoTrek 0.3 lets several independent agents work on one study: for example a Claude Code session
and a Codex session that explore separately, review each other's plans, run the approved
experiments, replicate each other's results and agree on a final model. This page explains how to
run one and what is guaranteed. The design and the evidence behind it are in
[design/v0.3-design.md](design/v0.3-design.md); the measured effect of collaboration is in
[validation.md](validation.md).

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
uv tool install "hypotrek[a2a] @ git+https://github.com/mahdinass/hypotrek"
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

### The phase protocol

| phase | who | what |
|---|---|---|
| explore | every agent | baselines (exploratory runs), then confirmatory hypotheses with plans, not run |
| review | every agent with others' work waiting | approve or object to each pending hypothesis |
| confirm | agents with approved hypotheses | run the registered candidate, conclude, record a finding |
| replicate | every agent | re-run others' concluded candidates with another seed; review their findings |
| finalize | the lead | freeze one final candidate with a justification |
| freeze review | another agent | approve or object to the freeze |
| close | the coordinator | holdout evaluation of the approved freeze, report, evidence bundle |

Phases with no work are skipped. Each task has a deadline; at the deadline the coordinator cancels
it over A2A, and the endpoint stops the agent's process tree.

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
- The phase protocol is one fixed way of organising a team. Free-form agent-to-agent messaging is
  deliberately not provided.
- Agents cannot be forced to do good work: governance makes the record honest and the rules
  binding, not the reviews insightful.
