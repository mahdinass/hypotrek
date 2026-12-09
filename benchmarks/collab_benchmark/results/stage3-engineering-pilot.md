# Stage 3 engineering pilot (excluded from every Stage 3 analysis)

Both team arms, once per model, on `building_energy` instance 999 (the family dropped from
Stage 3; this instance is used only by pilots), with the adaptive team protocol and persistent
lead sessions. Its purpose was to check the harness end to end before the freeze, not to
estimate anything.

| cell | agent sessions | rounds | wall min | output tokens | input tokens (cached) | external RMSE | estimate |
|---|---|---|---|---|---|---|---|
| Claude, team-baseline | 7 | revise, re-review | 9.1 | 29,206 | 688k (586k) | 11.95 | 12.2 |
| Claude, team-hypotrek | 5 | none | 8.4 | 28,820 | 1,732k (1,528k) | 12.01 | 12.2 |
| Codex, team-baseline | 5 | none | 19.1 | 65,275 | 2,940k (2,589k) | 12.40 | 12.79 |
| Codex, team-hypotrek | 6 | revise | 14.7 | 65,778 | 7,332k (6,875k) | 12.40 | 12.76 |

(Output tokens include Codex reasoning tokens. Every cell completed; no usage limit was reached.)

What it showed:

- **The adaptive protocol works in both arms and both models.** With nothing to answer, a team
  cell used 5 agent sessions, against 9 to 11 in the Stage 2 design. The extra round in the Codex
  HypoTrek cell was legitimate: the critic registered an alternative confirmatory hypothesis, the
  lead reviewed and approved it, and the coordinator then confirmed and replicated all four
  hypotheses in software (4 of 4 replicated, none contradicted).
- **Persistent sessions work** for both CLIs, including Codex in restricted mode: every later
  lead task resumed the first session.
- **A harness bug, fixed before the freeze.** The extra round in the Claude baseline cell was not
  legitimate: the critic wrote "Alternative claim: none needed", and the trigger matched the
  phrase. Rounds in arm B are now triggered only by a Markdown section of that name with real
  content, and the prompts ask for that format (commit `3b7f41e`).
- **HypoTrek cells read more cached input** (the lab's tool results re-enter the context), so the
  token account must report cached and uncached input separately, as `analyze.py` does.
- Both critics named the post-outcome column of this task (`billing_adjustment`) in their reviews.
