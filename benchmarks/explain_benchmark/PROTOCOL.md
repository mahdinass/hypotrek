# Can HypoTrek name the cause of a broken training run?

Written before any of these runs was made. The rules in `src/hypotrek/causes.py` are frozen at commit
`9e840b1`. They were tuned on other data and models (handwritten digits with a small MLP, plus three
healthy synthetic tasks).

## Runs

Eighteen short PyTorch runs on three tasks: house prices (regression, MLP), generated stripe images
(classification, convolutional network) and token order (classification, small transformer).

- **12 broken runs**, each with one planted fault that is in HypoTrek's table of causes.
- **3 runs with a fault outside the table**, to see whether HypoTrek admits that it does not know.
- **3 healthy runs**, one per task.

`scenarios.py` builds each training script from a plain base script and one small change. No comment
or name in a script mentions the fault.

## What counts

- **Right:** every cause named as supported is the planted one.
- **Wrong and certain:** at least one supported cause is not the planted one. For runs outside the
  table, any supported cause counts as wrong.
- **Undecided:** no supported cause.
- A planted fault that does not stop the run from reaching its goal is reported as harmless and left
  out of the count.

**Pass mark, set in advance:** right on at least 9 of the 12, and never wrong and certain on any of
the 18.

## Comparison

Claude Code gets the same runs without the recorder: once with the ordinary log only (training loss,
validation loss and score), and once with the log and the training script. It is asked for one cause,
or "unknown". Its answers are judged by the same rules.

## Known limits

The author of the rules also planted the faults, each run has a single fault, and the runs are small.
A pass shows that the method works on clear cases. It does not show how often it explains real
failures.
