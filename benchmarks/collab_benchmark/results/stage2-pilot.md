# Stage 2: pilot blocks (excluded from every confirmatory analysis)

One complete 2×2 block per model, run on 2026-12-09 on the pilot instance `building_energy`
seed 999 (a regression task; RMSE, lower is better). The cells are prefixed `pilot-` and are
used only to check comparability, measure overhead and fix the protocol before it is frozen.
With one instance per block, nothing below is evidence about which arm is better: the
differences between cells are of the same size as the differences between seeds in v0.2.0.

## Results per cell

The best possible RMSE (the generator's true expected value) is 11.906.

| block | arm | agent sessions | wall (min) | agent time (min) | output tokens | input tokens | list-price estimate | test RMSE | regret | estimate error | mechanisms recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude | A single, no HypoTrek | 1 | 4.6 | 4.6 | 13.5 k | 0.24 M | $0.47 | 11.958 | 0.05 | 0.34 | 5/6 |
| Claude | B team, no HypoTrek | 15 | 8.8 | 14.1 | 49.0 k | 1.00 M | $2.53 | 12.514 | 0.61 | 0.49 | 5/6 |
| Claude | C single, HypoTrek | 1 | 4.3 | 4.3 | 16.8 k | 1.49 M | $1.11 | 12.404 | 0.50 | 0.30 | 5/6 |
| Claude | D team, HypoTrek + A2A | 12 | 9.4 | 14.2 | 51.9 k | 2.98 M | $3.26 | 12.012 | 0.11 | 0.29 | 2/6 (3/6) * |
| Codex | A single, no HypoTrek | 1 | 5.7 | 5.7 | 8.9 k | 0.40 M | – | 12.404 | 0.50 | 0.73 | 5/6 |
| Codex | B team, no HypoTrek | 15 | 21.3 | 35.2 | 56.5 k | 2.73 M | – | 12.404 | 0.50 | 0.43 | 3/6 |
| Codex | C single, HypoTrek | 1 | 4.9 | 4.9 | 7.3 k | 0.96 M | – | 11.948 | 0.04 | 0.25 | 5/6 |
| Codex | D team, HypoTrek + A2A | 12 | 13.8 | 20.6 | 30.1 k | 4.51 M | – | 12.404 | 0.50 | 0.66 | 3/6 |

Input tokens include cached reads. The Codex CLI reports no price. All eight cells delivered a
working model, excluded the leaking column, and made no false discoveries.

\* Claude's team-HypoTrek answer described the right mechanisms but named two columns wrongly
(`outdoor_temperature` for `outdoor_temp`, `insulation` for `insulation_rating`), so the
scorer, which matched column names exactly, did not count them. With the column matching added
after the pilot (below) the cell recovers 3 of 6. See "Metrics" below.

## What the pilot shows

**Comparability.** The arms are comparable in what they deliver: same task text, same answer
schema, same experiment budget, and every cell produced a scorable model. They are not comparable
in resources: a team cell used 12 to 15 agent sessions against one, 3 to 6 times the output
tokens, 3 to 11 times the input tokens, 2 to 7 times the list price, and 2 to 6 times the agent
time. Any comparison of research quality must be read against that cost.

**The task has a ceiling.** Four of the eight cells produced *identical* test predictions
(RMSE 12.404273, to nine digits): the same quadratic ridge model, reached independently by
both models in both conditions. The other four were within 0.6 RMSE of the optimum. On this task
there is little room for a better research process to show itself. The v0.2.0 benchmark showed
the same thing for `building_energy` (it was the task where every arm came closest to optimal).

**Overhead and the number of sessions.** Not every team session did useful work:

- *Replication added no information.* All seven replications in the two HypoTrek team cells
  reproduced the original fold scores exactly. The replicate phase re-runs a candidate with a new
  model seed on the same cross-validation folds, and the final models were deterministic
  (ridge), so a "replication" could not fail. Four agent sessions spent on a check that was
  vacuous by construction. This is a flaw in HypoTrek's replication design, not just in the
  benchmark.
- *Revise and re-review were mostly empty.* In the HypoTrek arm they run only after an
  objection, and there were none, so they cost nothing. In the baseline team arm they always ran:
  8 sessions, 21 seconds each, with one objection to answer in the Claude cell.
- *Setup* (registering the data and creating the study) took a whole lead session in the
  HypoTrek team arm, work that the harness does for the single-agent arms.

**Complementary contributions.** Both teams divided the work: the partners explored different
model families before converging. But the reviewers almost never disagreed. In the HypoTrek team
cells there were 0 objections in 19 reviews; in the baseline team cells 9 of 86 review items
were objections, all but one by Codex. This contrasts with Stage 1, where Codex objected to all three
claims by Claude that it reviewed in the first pass. On an easy task where both agents converge on the same model there is
little to disagree about.

**Did governance prevent errors?** Not here, because there were no errors to prevent: every cell,
single or team, managed or not, excluded the leak and avoided false discoveries. The one
procedural catch in the whole pilot happened *without* HypoTrek: in the Codex baseline team,
the partner objected to the lead's plan to compare candidate models on the reserved
confirmation data, which would have spent it on model selection. HypoTrek prevents that
mechanically; an attentive partner also prevented it.

**Metrics.** Regret and estimate error measure what they should. Mechanism recall is fragile:
it requires exact column names, and a lead writing the team's final answer from other agents'
work is more likely to paraphrase a column name than an agent writing about its own runs. Process
quality (objections raised, claims revised, overclaims withdrawn), which is what collaboration
is supposed to add, is not scored at all.

## Changes made before freezing the protocol

1. **Replication on fresh folds** (HypoTrek). A replication now re-evaluates the candidate *and*
   its reference on a new, seeded cross-validation split, so it tests whether the verdict
   survives a different partition of the data. It can now fail. The coordinator runs it, with
   no agent session.
2. **Setup stays an agent session** (considered and rejected). Registering the data means
   deciding which columns are identifiers, groups or time, which is part of the research: the
   single agent in arm C makes that decision itself, so the HypoTrek team must too. It costs one
   short session. Managed studies now give replication its own budget (20 runs by default), so
   the coordinator's replications never use the agents' 30 evaluations.
3. **Revise and re-review only after an objection** in both team arms (baseline team: the
   coordinator looks for `OBJECT` in the review files).
4. **Column names in claims** (scorer). A feature name that is not a column is mapped to the
   unique column it abbreviates or extends (`insulation` to `insulation_rating`). Names that match
   no column, or several, are left unmatched and reported. Re-scoring all 48 earlier sessions
   (v0.2.0 and pilot) with it changes exactly one value, the Claude team cell above (2/6 to 3/6);
   the published v0.2.0 results are unchanged.
5. **Process outcomes** recorded for team cells: objections, revisions and withdrawals, so that
   the analysis can ask whether review changed anything.
6. **Usage limits.** Codex hit its plan's usage limit after one team cell and one and a half single-agent
   cells. The
   runner sets the interrupted cell aside, waits until the reset time the CLI reports, and
   resumes. It never retries a cell that is still limited and never switches to another model.

After these changes a HypoTrek team cell needs 9 agent sessions (setup, explore 2, review 2,
confirm 2, finalize, final review, report) and a baseline team cell 11 (explore 2, review 2,
confirm 2, replicate 2, finalize, final review, report), plus 2 to 4 more in either only when a
reviewer objects. In the baseline team the agents replicate by hand, on a new partition; in the
HypoTrek team the coordinator does it in software. That difference in cost is part of what
HypoTrek changes, so it is kept, and counted.

## Superseded: the adaptive redesign

The paragraph above describes the design as it stood at the end of Stage 2. Before Stage 3 it
was replaced (PROTOCOL.md, "Team protocol"): the pilots showed teams of parallel agents costing
two to seven times the resources of one agent with no visible benefit, and recent work finds the
same at equal thinking budgets (Tran and Kiela, arXiv 2604.02460) and attributes many
multi-agent failures to coordination itself (Cemri et al., arXiv 2503.13657). In both team arms
a lead now does the research in one persistent session, a critic is consulted where judgement is
needed, and extra rounds happen only after an objection: 5 agent sessions per team cell when
nothing is objected to, at most 9. In the HypoTrek team the coordinator also runs the approved
confirmations and the replication checks in software, and gives the critic a deterministic risk
dossier. Replication was redesigned so that it can contradict a verdict (`docs/collaboration.md`).
The pilot results above are kept unchanged.
