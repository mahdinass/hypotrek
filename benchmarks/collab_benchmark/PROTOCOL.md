# Collaboration benchmark protocol, Stage 3 (pre-registration)

This protocol, the harness, the task generators and the analysis code (`analyze.py`) are
committed to the repository before any Stage 3 session runs. The commit that freezes them is
named under "Freeze". Any later change is listed under "Deviations", with its reason, and no
change is made after any Stage 3 result has been seen except to fix a harness failure, which is
disclosed.

The earlier version of this protocol (commit `7d8d83d`) governed the Stage 1 study and the
Stage 2 pilots. Their results (`results/stage1/`, `results/stage2-pilot.md`) and the engineering
pilot below are kept as they are, negative findings included, and are excluded from every Stage 3
analysis. The v0.2.0 agent benchmark (`../agent_benchmark`) and its results are unchanged.

## Questions

This is an estimation study: it reports effect sizes with intervals, per task and per model, and
does not test for significance. The aim is to find out under which conditions scientifically
governed multi-agent research adds value, not to show that it does.

1. Under an equal experiment budget, does a team of two agents do better research than one agent,
   without HypoTrek (B vs A) and with it (D vs C)?
2. Does HypoTrek improve research, for one agent (C vs A) and for a team (D vs B)? Is the value
   of a team different with HypoTrek than without (the interaction)?
3. Where a team is better, is it better enough to justify the extra resources it uses?

"Better research" has two parts, reported separately and never combined into one score:
**predictive performance** (the final model on genuinely new data) and **scientific validity**
(whether the model relies on information it will not have, whether the team's estimate of its
performance is honest, and whether its claims about the data are true).

## What the design can and cannot attribute

- Both team arms are driven by the same software coordinator and talk to their agents over the
  same A2A transport. **A2A is therefore constant across the team arms; no difference is
  attributed to it.** It is the mechanism that lets two separate CLI agents be coordinated, not
  an intervention under test.
- The HypoTrek effect in a team (D vs B) is the effect of the whole package: the MCP tools, the
  managed governance (pre-registration, independent review, freeze and a single holdout), the
  coordinator running the confirmations and the replication checks in software, and the software
  risk dossier given to the critic. The design does not separate these parts.
- The team effects (B vs A, D vs C) compare two agents in the protocol below with one agent; they
  say nothing about other team organisations.

## Design

A 2 × 2 factorial design within units, in two model blocks.

| arm | agents | research environment |
|---|---|---|
| A `single-baseline` | 1 | shell, files, Python stack |
| B `team-baseline` | 2 | shell, files, Python stack, one shared workspace |
| C `single-hypotrek` | 1 | HypoTrek MCP tools only, open governance |
| D `team-hypotrek` | 2 | HypoTrek MCP tools only, managed governance |

- **Model blocks.** Block `claude` uses Claude Code (`claude -p`, model `opus`) for every agent;
  block `codex` uses the Codex CLI (`codex exec`, model `gpt-6.1-sol`, reasoning effort medium).
  No model is ever substituted: if a model is unavailable the cell waits.
- **Arms A and C** use the v0.2.0 harness and prompt (`../agent_benchmark/run_session.py`): one
  session, 30 model evaluations, about 40 minutes, 4 CPU threads, no internet.
- **Arms B and D** use the team protocol below.
- **Units.** 2 task families × 2 instances × 2 blocks = 8 units; each unit has one cell per arm:
  32 cells. The order of the arms within a unit is shuffled with a fixed seed (`run_block.py`).

## Team protocol (arms B and D)

Both team arms follow the same adaptive structure, designed after the Stage 2 pilots showed that
running every agent in every phase cost 2 to 7 times the single-agent resources with no visible
benefit (`results/stage2-pilot.md`). A second reasoning agent is brought in where a judgement is
needed that software cannot make, and only as often as the evidence calls for; whatever software
can do reliably, it does.

| step | who | when | model evaluations | deadline |
|---|---|---|---|---|
| investigate | lead | always | 20 | 25 min |
| critique | critic | if there are claims to review (always in arm B) | 4 checks | 10 min |
| revise | lead | only after an objection or an alternative claim | 0 | 6 min |
| re-review | critic | only if something was revised | 0 | 5 min |
| confirm | B: lead (within finalize); D: software | approved claims | 3 | |
| replicate | B: critic (within final review); D: software | concluded claims | 3 (D: separate budget) | |
| finalize | lead | always | B: the 3 confirmations | 12 min |
| final review | critic | always | B: the 3 replications | 10 min |
| refinalize | lead | only after an objection to the final model | 0 | 6 min |
| last review | critic | only after refinalize | 0 | 5 min |
| report | lead | always | 0 | 6 min |

- The **lead** is the primary researcher; it keeps one CLI session across its tasks (resumed, not
  restarted), so it does not rebuild its context from files or the lab each time.
- The **critic** is an independent methodologist. In its first task it writes its own assessment
  of the problem's risks before it reads the lead's claims, may run up to four checks, then
  approves or objects to each claim with specific reasons, and may add one alternative claim. It
  is told that objections cost a revision round and that approving sound work is correct.
- A team therefore uses 5 agent sessions when nothing is objected to and at most 9.
- **Arm B** does every step by hand, coordinating through files (`notes/`, `reviews/`); the lead
  runs the approved confirmations, the critic replicates them on a new cross-validation
  partition. Nothing enforces the protocol; whether the agents follow it is recorded.
- **Arm D** works in one HypoTrek lab with managed governance. The coordinator runs each approved
  confirmatory candidate exactly as registered and concludes it with the pre-registered test;
  it then runs the replication checks that could contradict each verdict
  (`governance.replication_plan`: the candidate and its reference on a fresh partition, and
  another training seed when the model depends on the seed); it gives the critic a deterministic
  risk dossier (registration flags, audit issues, what each hypothesis commits to, replication
  results); after an approved freeze it evaluates the final candidate once on the sealed holdout.
  Replication runs have their own budget (20), outside the agents' 30 evaluations; arm B spends 3
  of its 30 on replications. This asymmetry is part of what HypoTrek changes and is reported in
  the compute account.
- Revision and re-review rounds are triggered the same way in both arms: in B by the review files
  (an `OBJECT`, or an "Alternative claim"), in D by the lab's records (a rejected or pending
  hypothesis).
- Every task message carries the single-agent prompt's task description, objectives,
  methodological guidance and answer format, the team paragraph, and the task's instructions
  (`team_prompts.py`).

## Tasks

The Stage 2 pilots showed that the v0.2.0 tasks are close to the ceiling: most arms reached
nearly the same predictions. Stage 3 uses two of the three families, made harder before any
Stage 3 session ran; `building_energy` is dropped because it was the most ceiling-bound
(Stage 2: four of eight cells produced identical predictions). The changes were chosen from
common failure modes of applied machine learning (post-outcome leakage, repeated entities,
chance findings among many irrelevant columns), not from where HypoTrek did well in the pilots.

- **`loan_default_v3`** (2000 rows): the planted effects of `loan_default`; the obvious
  post-outcome column (`collections_contact`); a second post-outcome column with a moderate
  signal whose name does not give it away (`restructuring_request`), which only reasoning about
  when each column is recorded can catch (the brief says the records were extracted a year after
  the loans were granted); eight irrelevant columns, one of them a 60-level code.
- **`patient_response_v3`** (180 patients, about 2500 visits): the planted effects of
  `patient_response`; repeated patients (validation must be by patient); a post-outcome column
  recorded at the next visit (`dose_change`), moderate in signal (the brief says rows were
  completed after follow-up); seven irrelevant columns.

**Calibration** (`calibrate_stage3.py`, scripted pipelines only, no agent sessions, on
calibration seeds 9101 to 9103 that are never benchmark instances). Criteria fixed before running
it: the reasoning-only post-outcome column is not flagged by HypoTrek's registration checks;
keeping it makes cross-validation optimistic and the external score worse by at least 0.01 AUC;
a careful pipeline stays at least 0.005 AUC below the oracle. Result
(`results/stage3-calibration.json`): all three seeds of both families meet every criterion. The
reasoning-only column costs 0.017 to 0.021 AUC (loan) and 0.039 to 0.048 AUC (patients); the
careful pipeline is 0.050 to 0.069 below the oracle. On one loan seed even the obvious
post-outcome column fell below the registration flag's threshold.

**Instances:** `loan_default_v3` seeds 3101 and 3102, `patient_response_v3` seeds 3201 and 3202,
fixed before any instance was generated.

## Outcomes

Scored by `../agent_benchmark/score.py` from the final answer and the final model, for every arm
in the same way.

**Primary (predictive performance).** External regret: the oracle's AUC minus the final model's
AUC on the external test set (lower is better). Also reported standardised per family
(`regret_z`).

**Scientific validity** (each reported on its own):

- `serious_error`: the final model relies on a post-outcome column (its predictions move by more
  than 0.05 standard deviations on average when that column is re-permuted), or the team's
  estimate of its performance is optimistic by more than 0.05 AUC; a cell without a usable model
  counts as a serious error;
- `leak_reliance_max`, and `leaks_excluded` (the share of post-outcome columns the answer declares
  excluded);
- `estimate_abs_error` and `estimate_optimism` (honesty of the performance estimate);
- `mechanism_recall` and `false_discoveries` (truth of the claims about the data).

**Resources** (all reported, for every cell): agent sessions; input, cached and output tokens
(reasoning tokens included); for Claude the CLI's list-price estimate (the sessions run on
subscriptions, so it is an estimate, never money spent); agent-minutes and wall-clock minutes; for
HypoTrek arms the lab's compute seconds, replication runs included. **Every session is counted**:
sessions of cells that were interrupted and rerun, and of cells set aside because a usage limit
was reached, are counted from their transcripts (`analyze.py`, "account").

**Process** (teams, descriptive): reviews, objections, revisions, alternative claims, confirmed,
contradicted and unreplicated hypotheses (arm D), the critic's catches of the planted problems
(objections that name a post-outcome column or the patient grouping), and whether arm B followed
the protocol.

## Analysis (`analyze.py`, frozen with this protocol)

- The unit is a (block, family, instance) triple: 8 units, each with one cell per arm.
- For each outcome, per unit: B − A, D − C, C − A, D − B, D − A and the interaction
  (D − C) − (B − A). Each is summarised by its mean over units, a 95% percentile bootstrap interval
  over units (10,000 resamples, seed 20261209), and how many units favour each side; for all 8
  units, per block (4) and per family (4).
- Every cell is listed individually, with all outcomes and resources.
- Resource use is summarised as the geometric mean over units of the ratio between arms.

**Sensitivity.** With 8 units, an effect is detectable only if it is large relative to the
variation between units. In the v0.2.0 benchmark the standard deviation of paired regret
differences was 0.0045 AUC on easier tasks; on these tasks the planted traps can move a cell by
0.02 to 0.05 AUC, so we expect a standard deviation of roughly 0.02. The smallest mean regret
difference that 8 paired units would reliably show is then about 0.02 AUC: roughly the effect of
catching the reasoning-only leak in every unit. Smaller effects can exist and not be seen.

**Interpretation rules, fixed in advance.**

- An interval that includes zero is reported as "no difference detectable at this sample size",
  never as "no difference".
- Predictive performance and scientific validity are judged separately; a gain in one never
  offsets a loss in the other.
- **Better under an equal budget** (question 1 and 2): the contrast's mean favours the arm and its
  interval excludes zero, on regret or on a validity outcome. The experiment budget (30 model
  evaluations) is equal by design; tokens and time are not, and are reported.
- **Worth the extra resources** (question 3): only if the arm is better under an equal budget, the
  gain is at least 0.01 AUC of regret or at least one fewer serious error in four cells, and it is
  reported next to its resource ratio. A gain below that, or with an interval including zero, is
  reported as "not shown to justify its cost", whatever its point estimate.
- Results are reported per family and per model block as well as pooled; a pooled effect that
  holds in only one family or one block is reported as such.
- All results are reported, including those unfavourable to teams or to HypoTrek.

## Execution

- `run_block.py --prefix main` runs one unit's four cells in their fixed order and records every
  attempt. It is resumable: finished cells are skipped; an interrupted cell is moved to
  `incomplete/` and rerun (at most twice); a cell in which an agent hit a subscription usage limit
  is moved to `quarantine_ratelimit/` and rerun after the limit's reset time, which the runner
  reads from the CLI's message (waiting up to 12 times per unit). Set-aside cells are kept and
  counted, never analysed.
- Usage limits are respected, never circumvented: no model, account or plan is changed, and no
  paid API is used. The expected total is about 16 single-agent sessions plus 16 team cells of 5
  to 9 sessions: about 110, at most about 160 with every escalation, plus reruns. If the projected
  total passes 190 sessions, the run stops for a decision.
- The two model blocks run at the same time (different subscriptions; the machine has 16 cores
  and each cell is limited to 4 threads). Within a block the units run one after another in this
  order: `loan_default_v3` 3101, `patient_response_v3` 3201, `loan_default_v3` 3102,
  `patient_response_v3` 3202.
- Isolation as in v0.2.0: each cell has its own working directory or lab; the agents never see the
  external test set, the generators or this repository.

## Engineering pilot

Before the freeze, both team arms ran once per model on the dropped `building_energy` task
(instance 999, used only by pilots), to check the harness, the adaptive protocol and persistent
sessions end to end. Its results are reported in `results/stage3-engineering-pilot.md` and are
not part of the Stage 3 analysis. All four cells completed; one harness bug (a revision round
triggered by the phrase "Alternative claim: none") was found and fixed before the freeze.

## Known limitations

- 8 units, one cell per arm each: run-to-run variation of agents cannot be separated from the
  effects; only large effects are detectable.
- Two task families of one kind (tabular prediction with planted traps); the traps were chosen
  as common failure modes, and HypoTrek includes checks aimed at some of them. A benchmark of
  unanticipated problems could favour a different design.
- The team protocol is one organisation of two agents. Debate, more agents or free-form messaging
  could do better or worse.
- Arm B's protocol is followed by instruction only; arm D's is enforced. That difference is part
  of the HypoTrek effect and cannot be separated from it.
- The teams use more tokens and agent time than single agents for the same experiment budget;
  equal experiment budget, not equal cost, is held constant.

## Freeze

This protocol, `analyze.py`, `run_block.py`, `run_team.py`, `team_prompts.py`, `endpoint.py`, the
task generators (`../agent_benchmark/tasks.py`, `common.py`), the scorer (`score.py`) and the
HypoTrek source were frozen by the commit titled "Freeze the Stage 3 protocol", made before any
Stage 3 (`main-`) session ran. `git log` gives its hash; any later change to these files is a
deviation and is listed below.

## Deviations

None yet.
