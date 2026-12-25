# Agent teams (removed)

HypoTrek 0.3.0 let a lead agent and a critic agent work on one study, with a software coordinator that delegated tasks to
them over A2A. **It did not help, so the code is removed.** This page keeps the finding.

## What was tested

A pre-registered 2 × 2 design: one agent or a team of two, with or without HypoTrek, in 32 cells and 107 agent sessions
with Claude Code and Codex.

- **No detectable gain.** No arm was better than any other on any outcome. Mean regret differed by at most 0.0025 AUC.
- **About five times the agent sessions** for a team.
- **Replication changed nothing in the end.** It contradicted 6 of 24 verdicts, all on one small, noisy task, and none of
  these changed a final model.

The tasks were synthetic and small, and showed ceiling effects: single agents rarely made the mistakes a critic is there
to catch. So this does not show that teams never help, only that this one gave no benefit that would pay for its cost.

## Where everything is

- [Protocol](../../benchmarks/collab_benchmark/PROTOCOL.md), [results](../../benchmarks/collab_benchmark/results/stage3.md) and the earlier
  [pilots](../../benchmarks/collab_benchmark/results/stage2-pilot.md), unchanged
- [Design record](v0.3-design.md)
- The code: [`src/hypotrek/collab` in v0.3.0](https://github.com/mahdinass/hypotrek/tree/v0.3.0/src/hypotrek/collab), with its
  [guide](https://github.com/mahdinass/hypotrek/blob/v0.3.0/docs/collaboration.md). The scripts in `benchmarks/collab_benchmark` need that version.

The rules for identities, reviews and replication (`governance.py`) are part of the frozen lab and are still there.
