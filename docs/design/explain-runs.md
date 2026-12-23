# Explaining training runs

Status: stage 1, in development on the `explain-runs` branch.

## Why

A run that ends with a poor score and no explanation has to be repeated. The usual reason is not a
missing tool for reading logs. It is that the run never recorded what would tell the possible causes
apart. HypoTrek therefore starts before the run.

## Goals

- **Before a run**, say which likely failures could not be told apart with what is being recorded.
- **During a run**, record those signals from any PyTorch training script with two added lines, without
  changing the training and at a small, bounded cost.
- **After a run**, give a verdict that is never more certain than its evidence, and the cheapest test
  that would settle what is still open.

Non-goals for this stage: the shared notes, an agent that proposes research, live intervention in a
training run, and frameworks other than PyTorch.

## Approaches considered

1. **Let an agent read the logs afterwards.** This is what most tools do. It cannot recover a signal
   that was never recorded.
2. **Log everything.** Costly, slow, and it leaves the reader to find the cause.
3. **Start from the causes (chosen).** Each known cause declares the signals that would confirm it or
   rule it out. The same table drives the pre-run check, the recorder and the verdict.

## Parts

| Module | Job |
| --- | --- |
| `hypotrek.recorder` | Writes `run.json`, `metrics.jsonl`, `signals.jsonl` and a few snapshots |
| `hypotrek.causes` | One entry per cause: signals needed, rule, what it explains, cheapest test |
| `hypotrek.explain` | Pre-run check, verdict, and comparison of weak runs with good ones |

Rules read plain files, so they need neither PyTorch nor a lab. The CLI and the MCP tools are thin
wrappers.

## Verdicts

Each cause ends as `supported`, `possible`, `ruled_out` or `not_recorded`. The run's verdict is:

- `worked`: the goal was met.
- `explained`: at least one cause is supported. Causes that follow from another supported cause are
  listed as its symptoms.
- `open`: nothing is supported, but some causes are possible or were not recorded.
- `unknown`: every cause in the table was checked and none fits. This is a normal answer.

A supported cause means that the recorded signals match it. Only a changed run can prove it, so every
supported cause comes with the test that would confirm it.

## What must not happen

- The recorder must not change the training. Tests compare the final weights with and without it.
- A missing signal must never count as evidence against a cause.
- Thresholds are heuristics. They live in one place, with a comment, and are frozen before the
  evaluation on deliberately broken runs.
