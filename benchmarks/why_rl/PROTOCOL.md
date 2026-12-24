# Can a map made before the run turn a guess into a conclusion?

Written 2026-12-24 before any of these runs. Mahdi's report found that InputNorm helped the
8x256 SAC agent on HalfCheetah, and left the reason open ("these remain hypotheses").

**Result to explain:** the 8x256 agent learns faster with InputNorm than without it.
Setup: the report's own code, CPU, 20,000 steps (the report's curves already separate at
25,000), new seeds 10 to 13. Score = mean of the deterministic evaluations (5 episodes)
at 7,500, 10,000, ..., 20,000 steps. Arms are paired by seed.

## The map

| | Possible reason | What to log | What to run next to it | If true | If false |
|---|---|---|---|---|---|
| R0 | Luck of the seeds | score per seed | 4 seeds per arm | paired difference is not clear | paired t > 2.35 (one-sided 5%, n=4) |
| R1 | The critics learn better from evenly scaled states | critic fit (share of the target's variance explained) | `critic`: only the critics get normalized states | recovers at least 2/3 of the gain | recovers at most 1/3 |
| R2 | The actor learns better from evenly scaled states | actor action spread, saturation | `actor`: only the actor gets normalized states | at least 2/3 | at most 1/3 |
| R3 | Raw states are so large that the critics overlook the action | how much Q changes when the action is swapped | `action`: raw states, action scaled up for the critics to the same share as with InputNorm | at least 2/3, and the logged effect rises | at most 1/3 |

Not covered, so cannot be concluded here: anything about 1M steps, weak seeds, residual or
LayerNorm, and whether early exploration carries the gain.

## Rules

- `naive` and `both` must reproduce the report's own code path exactly (checked on a short run).
- A reason is **supported** if its arm recovers at least 2/3 of the mean gain and beats naive in
  4 of 4 seeds; **ruled out** as the main reason if it recovers at most 1/3; otherwise **not settled**.
- If R0 is not rejected, nothing else is concluded.
- Signals alone never support a reason, they only show whether the arm did what it was meant to.
- All runs are reported. No arm, seed or threshold changes after the first result.
- "Without the map" = what the report's own log columns allow: return, losses, alpha, mean |Q|, gradient norms
  of `naive` and `both` only.
