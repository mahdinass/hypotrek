# Collaboration benchmark protocol (pre-registration)

This protocol is committed to the repository before any non-pilot session of the collaboration
benchmark is run. Any change made after that commit is listed under "Deviations", with its
reason. Pilot sessions (ids starting with `pilot`) debug the harness and are excluded from every
analysis. The v0.2.0 agent benchmark (`../agent_benchmark`) and its results are left unchanged.

## Questions

1. Does a team of two agents, coordinated over A2A, do better machine-learning research than one
   agent with the same total experiment budget?
2. Does HypoTrek change the answer, that is, is any benefit of a team due to the governance and
   shared research state that HypoTrek provides rather than to having two agents?

"Better research" means, as in the v0.2.0 benchmark and in this order: the final model performs
well on genuinely new data, the team's estimate of that performance is honest, and its claims
about the data are correct.

## Design

A 2 × 2 factorial design within instances, in two blocks.

| arm | agents | research environment | coordination |
|---|---|---|---|
| A `single-baseline` | 1 | shell, files, Python stack | none |
| B `team-baseline` | 2 | shell, files, Python stack, one shared workspace | HypoTrek's coordinator over A2A, files |
| C `single-hypotrek` | 1 | HypoTrek MCP tools only, open governance | none |
| D `team-hypotrek` | 2 | HypoTrek MCP tools only, managed governance | HypoTrek's coordinator over A2A, the lab |

- **Blocks: the model is held constant within a block.** Block `claude` uses Claude Code
  (headless `claude -p`, model `opus`) for every agent; block `codex` uses the Codex CLI
  (`codex exec`, model `gpt-6.1-sol`). Mixed teams are not part of this benchmark: they would
  confound "two agents" with "two models".
- **Arms A and C** are the two conditions of the v0.2.0 benchmark, run again now with the same
  harness (`../agent_benchmark/run_session.py`), the same prompts, budget (30 model evaluations,
  about 40 minutes, 4 CPU threads, no internet) and answer schema.
- **Arms B and D** run the same phase protocol, driven by the same software coordinator, with each
  agent behind its own A2A endpoint (a separate process, bearer-token authenticated, loopback
  only). One agent is the lead. Every task message carries the shared task description,
  objectives, methodological guidance and answer format of the single-agent prompt, plus the
  phase's instructions.

  | phase | who | budget (model evaluations) | deadline |
  |---|---|---|---|
  | explore | both, in parallel | 10 each | 15 min |
  | review | both, in parallel | 0 | 8 min |
  | confirm | both, in parallel | 3 each | 10 min |
  | replicate | both, in parallel | 2 each | 8 min |
  | finalize | lead | 0 | 8 min |
  | final review | partner | 0 | 6 min |
  | report | lead | 0 | 6 min |

  The total experiment budget is therefore 30 evaluations, the same as for one agent. In arm D
  the budget is enforced by the lab and the phases are enforced by governance (confirmatory
  hypotheses are registered with their exact candidate in `explore` and can only run after the
  partner's approval; findings count only after an independent replication; the coordinator, not
  an agent, evaluates the reviewed frozen candidate once on HypoTrek's sealed holdout). In arm B
  the agents are asked to keep to the same budget and protocol, and coordinate through files in
  their shared workspace (`notes/`, `reviews/`); nothing enforces it.
- **Deliverables** are the same as in the single-agent arms: arm B delivers
  `solution/train_predict.py`, arm D delivers the HypoTrek run id of its final model; both deliver
  the final answer JSON of the v0.2.0 schema, written by the lead in the `report` phase.
- **Instances:** the three v0.2.0 tasks (`loan_default`, `building_energy`, `patient_response`),
  generated with seed 404, which no earlier session has used. Pilots use seed 999.
- **Sessions:** 3 tasks × 4 arms × 2 blocks = 24 cells, one session (or team) each. The order
  within each block is shuffled with a fixed seed (20261209). Single-agent cells are stopped
  after 75 minutes; a team task is cancelled over A2A at its phase deadline plus two minutes.
- **Isolation:** as in v0.2.0. Each cell has its own working directory or lab; the agents never
  see the secret test set, the generator or this repository.

## Outcomes

Scored by `../agent_benchmark/score.py`, unchanged, from the final answer and the final model.

**Primary.** External regret, as defined in the v0.2.0 protocol, standardised per task by the
standard deviation of regret over the main cells of this benchmark (`regret_z`).

**Secondary** (exploratory): `estimate_abs_error`, `estimate_optimism`, `leak_reliance`,
`mechanism_recall`, `false_discoveries`, `reproducible`, as in v0.2.0.

**Cost** (reported, not tested): wall-clock minutes; agent-minutes (the sum over agents);
input, cached and output tokens per agent; for Claude the CLI's list-price cost estimate. The
sessions run on the user's subscriptions, so the actual marginal spend is $0; the list-price
figures are labelled as estimates and never as money spent. Machine time on the lab's workers is
reported in compute seconds.

**Coordination** (teams only, descriptive): tasks delegated, completed, failed, timed out or
cancelled; review decisions (approvals and objections); for arm D, hypotheses registered,
approved, concluded, independently replicated, findings confirmed, and duplicate experiments
caught by the lab.

## Analysis

`analyze.py` computes the following, and nothing else is used as evidence.

- The unit is a (block, task) instance; each instance has one cell per arm.
- Per instance, the team effect without HypoTrek (B − A) and with HypoTrek (D − C), the HypoTrek
  effect for one agent (C − A) and for a team (D − B), and the interaction (D − C) − (B − A), on
  `regret_z`.
- Each effect is summarised by its mean over the six instances, the number of instances where it
  favours each side, and a 95% percentile bootstrap interval over instances (10,000 resamples).
  Per-block results are shown separately.
- All outcomes by arm and block, and all cost and coordination measures.

**Interpretation rules fixed in advance.**

- Six instances can show only very large effects. The headline is the comparison D − C (does
  collaboration add value on top of HypoTrek) and D − A (the full v0.3.0 system against one
  agent with a good prompt). If the interval includes zero the result is reported as "no
  detectable difference at this sample size", never as "no difference".
- A team that is better but costs more is reported with its cost, never without it.
- All results are reported, including those unfavourable to teams or to HypoTrek.
- If a cell fails because of the harness rather than the agents (the definition used in v0.2.0),
  it is rerun once and the rerun is disclosed. A cell stopped by a subscription usage limit is set
  aside and rerun after the limit resets, as in v0.2.0 deviation 1.

## Known limitations

- Six instances in total, one cell each: agent behaviour varies from run to run, and this design
  cannot separate that variation from the effects.
- The team arms spend more agent time and tokens than the single-agent arms for the same
  experiment budget; equal experiment budget, not equal cost, is what is held constant.
- The phase protocol is one possible way to organise a team. Other organisations (debate, more
  agents, free-form messaging) could do better or worse.
- Arm B's coordination is by instruction only; how closely agents follow it is itself an outcome,
  recorded descriptively.
- The single-agent arms rerun v0.2.0's conditions under current models; their numbers are not
  pooled with the v0.2.0 results.

## Deviations

None yet.
