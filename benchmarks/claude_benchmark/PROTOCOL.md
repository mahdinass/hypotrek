# Does the HypoTrek plugin make Claude Code better at getting a model to work?

Written before any session was run.

## Question

Claude Code gets a training project that will miss its goal. Does the plugin help it to reach the goal,
with fewer training runs, and to find the true cause?

## Sessions

`tasks.py` holds six projects. The fault sits in the data in p1, p2 and p3, in the starting weights in
p4, and in the script in p5 and p6. The causes of p2 and p6 are outside HypoTrek's table, to see whether
the plugin misleads Claude there. Every project was checked to miss its goal as given and to reach it
after a one-place repair, with two seeds (`check.py`).

- **plain**: Claude Code as it is.
- **plugin**: the same, with the plugin loaded through `--plugin-dir`.

Model, prompt, tools, data and settings are the same in both. The prompt says that launches are expensive
and asks for as few as possible. It does not mention HypoTrek.

## Measures

1. **Solved**: `predictions.npy` reaches the goal on test labels that stay with the harness.
2. **True cause found**: the sentence in `result.json` names the true cause. Judged with the arm hidden.
3. **Launches** of the training script, from the transcript, checked by reading it.
4. **Wrong cause stated as certain.**
5. Output tokens and minutes: what the plugin costs.

## Pilot, then decide

The pilot is one seed: 6 projects x 2 arms = 12 sessions. If plain Claude Code solves all six with two
launches or fewer each and finds every cause, these projects leave no room to improve. Then the result is
"no benefit shown here", it is reported as that, and harder projects are needed.

Otherwise the full test adds two new seeds (24 more sessions). The plugin counts as an improvement only
if, over those 24 sessions, it is at least as good on measures 1 and 4, and either finds the true cause in
at least 3 more of the 12 projects or needs at least 25% fewer launches. The pilot sessions do not count
towards that.

## Changes before the first session (2026-12-24)

- The plugin gained the failure map and now asks Claude to write 3 to 6 risks for the project. Its first
  example was mixed temperature units, which is the fault in p1, and its advice on what to look at named
  units and missing values, which are the faults in p1 and p2. Both were replaced by neutral wording. The
  person who wrote that skill knew the six faults, so it is still not independent of them.
- `docs/` describes the p1 fault as an example. Only `.claude-plugin`, `hooks`, `skills` and `src` are copied
  for the sessions, so Claude does not see it there.
- The prompt goes in through standard input, and PowerShell is off in both arms, so that Windows runs the
  same commands through Git Bash.

## Known limits

- The author of the plugin wrote the projects. HypoTrek alone, without Claude, was run on all six before
  this was frozen: it named the cause in p4 and p5, gave the right lead in p1, left the others undecided and
  named no wrong cause. After seeing p1, its evidence was extended to say which input differs most.
- Small projects train in seconds, so the price of a launch is only stated in the prompt.
- Twelve pairs can show a large effect, not a small one.
- Earlier HypoTrek benchmarks found no benefit over plain agents. A null result here is quite possible.
