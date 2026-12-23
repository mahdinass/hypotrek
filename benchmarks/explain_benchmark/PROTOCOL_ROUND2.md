# Round 2: the corrected rules on new tasks

Round 1 missed its pass mark (`results/round1.jsonl`): 5 of the 9 harmful faults in the table were
named correctly, 1 was left undecided, and 3 got a wrong cause stated as certain. The rules and the
recorder were then corrected. Because those corrections were made while looking at round 1, running
round 1 again proves nothing, and only this round counts for the corrected version.

This file, `scenarios_round2.py` and the rules were committed before any of these runs was recorded or
judged.

## Runs

Twenty-two PyTorch runs on three tasks that neither round 1 nor the tuning runs used, with other
models, optimizers and a different training loop:

- **battery**: remaining capacity 25 cycles ahead from 30 cycles of simulated measurements (recurrent
  network, regression, clipped gradients)
- **surfaces**: which of six curved surfaces a point lies on (residual network, classification)
- **discs**: removing noise from small images (convolutional network, image output)

Fourteen runs have one planted fault that is in the table of causes, four have a fault outside it, and
four are healthy. Before freezing, the plain scripts were run without the recorder and only their final
scores were read, to set the targets and to make sure that each planted fault does harm.

## What counts

As in round 1: a run is **right** when every cause named as supported is the planted one, **wrong and
certain** when any supported cause is not, and **undecided** when none is named. A named cause on a
healthy run or on a fault outside the table is wrong and certain. A planted fault that still meets the
goal is reported as harmless and left out of the count.

**Pass mark, set in advance:** right on at least 75% of the harmful faults in the table, and never wrong
and certain on any of the 22.

## Known limits

- The author of the rules also planted the faults, and knew the scenarios when the rules were frozen.
  While these scenarios were being written, two changes were made to the tool: recurrent layers became
  visible to the recorder, and "the same output for every input" became a lead instead of a cause.
- Each run has a single, clear fault, and the runs are small.
- The planned comparison with Claude Code has not been made, because it needs a signed-in account.
