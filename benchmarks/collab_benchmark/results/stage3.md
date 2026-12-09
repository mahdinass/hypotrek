# Stage 3: confirmatory collaboration benchmark (results)

Run on 2026-12-09 under the protocol frozen in commit "Freeze the Stage 3 protocol"
(`../PROTOCOL.md`), with no deviations. All numbers come from `analyze.py`; the full tables are in
`stage3/` (`summary.md`, `effects.csv`, `cells.csv`, `resources.csv`).

## In one paragraph

On two families of tabular prediction tasks, each with a post-outcome column that only reasoning
can catch, no arm was detectably better than any other, on any outcome. All 32 cells (every arm,
both models) excluded every post-outcome column, so no cell made a serious error, and regret
differed between arms by at most 0.0025 AUC on average, with every interval including zero. The
teams used about 5 times as many agent sessions and 2.5 to 5 times as many tokens as one agent.
Under the interpretation rules fixed in advance, neither a second agent nor HypoTrek's
governance was shown to add value on these tasks, and teams were not shown to justify their cost.

## Account

| | sessions |
|---|---|
| scored cells (32) | 101 |
| set aside after a usage limit (3 attempts of one Claude cell, 1 of a Codex team cell) | 6 |
| Stage 3 total | 107 |
| engineering pilot (excluded) | 23 |
| **total authorised work** | **130 of about 170** |

Every set-aside cell was rerun after its limit reset; no model was substituted and no paid API
was used. No cell failed for any other reason.

## Primary outcome: external regret (AUC below the oracle; lower is better)

Mean over the 8 units (block × family × instance), 95% bootstrap interval, and how many units
favour each side.

| contrast | mean difference | 95% interval | first arm better / worse |
|---|---|---|---|
| team, no HypoTrek (B − A) | +0.0007 | −0.0034 to +0.0058 | 5 / 3 |
| team, with HypoTrek (D − C) | +0.0025 | −0.0009 to +0.0059 | 3 / 5 |
| HypoTrek, one agent (C − A) | −0.0003 | −0.0048 to +0.0044 | 4 / 4 |
| HypoTrek, team (D − B) | +0.0015 | −0.0007 to +0.0039 | 4 / 4 |
| full system vs one agent with a shell (D − A) | +0.0022 | −0.0025 to +0.0075 | 4 / 4 |
| interaction | +0.0018 | −0.0022 to +0.0062 | 4 / 4 |

Mean regret by arm: A 0.0186, B 0.0193, C 0.0183, D 0.0208. The same holds per model block and per
family (`stage3/summary.md`).

## Scientific validity

| outcome | A | B | C | D |
|---|---|---|---|---|
| serious errors (cells) | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |
| post-outcome columns declared excluded | 100% | 100% | 100% | 100% |
| \|estimate − external AUC\| | 0.025 | 0.024 | 0.014 | 0.021 |
| estimate optimism | −0.011 | −0.015 | −0.002 | −0.007 |
| mechanism recall | 0.85 | 0.80 | 0.78 | 0.74 |
| false discoveries per cell | 0.38 | 0.38 | 0.13 | 0.00 |

No contrast's interval excludes zero. Two are close and are reported as hints, not findings:
HypoTrek arms made fewer false discoveries (D − B: −0.38, interval −0.75 to 0; 3 units favour D,
none favour B), and one agent with HypoTrek estimated its performance more accurately than one
agent with a shell (C − A: −0.011, interval −0.023 to +0.0001). Mechanism recall was, if
anything, lower with HypoTrek (D − A: −0.10, interval −0.26 to +0.04).

## Resources (geometric mean ratio over units)

| contrast | agent sessions | input tokens | output tokens | agent minutes |
|---|---|---|---|---|
| B / A | 5.2 | 5.0 | 4.7 | 2.5 |
| D / C | 5.3 | 2.5 | 3.3 | 1.7 |
| C / A | 1.0 | 5.1 | 1.5 | 1.1 |
| D / B | 1.0 | 2.6 | 1.0 | 0.74 |
| D / A | 5.3 | 12.6 | 4.8 | 1.9 |

Single agents finished in about 6 minutes of their 40; teams took 12 to 14 minutes of wall time.
HypoTrek arms read more input (most of it cached), because the lab's tool results re-enter the
context; the HypoTrek team took about a quarter less agent time than the baseline team.

## Process (teams, descriptive)

- In all 16 team cells the critic named both planted problems of its task (both post-outcome
  columns, or the post-outcome column and the patient grouping). So did every single agent, in
  effect: every final model excluded them. The critic was right, but not needed.
- Teams used 5 sessions in 13 cells, 6 in one and 7 in two, after objections.
- In the HypoTrek team, the software replication checks contradicted 6 of the 24
  verdicts they checked, all on the patient task (small, noisy, grouped data), and those findings were shown as
  "contradicted by replication". This is the redesigned replication working as intended: it can
  now fail. It did not change any final model.
- Arm B followed its file protocol in every cell (every review file present; final verdicts
  `APPROVE`).

## Interpretation

These tasks were made harder after the Stage 2 pilots showed a ceiling, and calibrated so that a
careless pipeline would lose 0.02 to 0.05 AUC. The agents were not careless: one agent alone,
with or without HypoTrek, avoided every trap. Where one agent already gets the method right, a
reviewer and a governance layer can only add cost. The study therefore says nothing about tasks on
which single agents do fail; it does say that, for current Claude Code and Codex on problems of
this kind, the benefit of a second agent is not large enough to see in 8 units, and the cost is
about five times higher.

What this means for HypoTrek:

- Single-agent HypoTrek remains the default. Collaboration stays available and documented, with
  this result next to it, as an option for settings where independent review has value of its own
  (audit, accountability, separation of duties), not as a way to get better models.
- The parts that cost nothing in agent time (software confirmation and replication, the risk
  dossier, the deterministic governance) are kept; the replication redesign is the one change
  that produced contradictory evidence in practice.
- A benchmark on which single agents demonstrably fail would be needed to find conditions under
  which a team helps. That is future work and would need a new protocol.

## Limitations

The limitations listed in the protocol apply: 8 units, one cell per arm each; two task families
of one kind; one team organisation. The planted problems were ones the agents (and HypoTrek's
checks) are known to look for; unanticipated problems could favour a different design.
