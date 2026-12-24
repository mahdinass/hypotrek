---
name: explain-training
description: Use when writing, launching, tuning or debugging a PyTorch training script, before any run that takes more than about a minute, and whenever a trained model does worse than hoped or the user asks why. Adds the tracking that explains a poor result, then reads the verdict before the next change.
---

# Training runs that can explain themselves

An ordinary log (a loss and a score) rarely says why a model failed, and the missing measurements
cannot be recovered afterwards. So record first, train second, and change the model only on evidence.

## 1. Before the run: add the recorder

```python
from hypotrek.recorder import Recorder

rec = Recorder(
    "runs/gru-lr1e-3",  # a new folder for every run
    config={"lr": 1e-3, "width": 64},
    goal={"metric": "val_r2", "better": "higher", "target": 0.9, "baseline": 0.0},
)
rec.watch(model, optimizer)               # once, after creating the optimizer; once per model
...
rec.log(step, train_loss=loss.item())     # in the loop, every few steps
rec.log(step, val_loss=vl, val_r2=r2)     # at each evaluation
rec.finish()                              # writes verdict.md and prints a summary
```

- Take `target` from the user's aim. If there is none, ask or say which you assumed.
- `baseline` is the score of a trivial predictor: the majority class share, or 0 for R². Never guess it
  when you can compute it.
- Use exactly the names `train_loss` and `val_loss`.
- Call the model as `model(x)`, and evaluate under `torch.no_grad()`, or those checks see nothing.
- Layers kept fixed on purpose: `config={"frozen_on_purpose": True}`.

The import works in this session without installing anything. If the user will run the script outside
Claude Code, tell them that it needs the `hypotrek` package, and do not leave them with a script that
fails to import.

### Name what could go wrong in this project

HypoTrek knows general causes. Only you and the user know this data. Before the first run, write 3 to 6
risks that are specific to it, each with one number that would show it, and log that number:

```python
risks=[
    {
        "title": "Some patients are in both training and validation",
        "seen_as": "too_good",       # nan, wild, stuck, high, gap or too_good
        "log": "patients_in_both",   # the name you pass to rec.log
        "bad_when": "> 0",           # one comparison with one number, decided before the run
        "test": "Split by patient and count the overlap.",
    },
]                                    # an argument of Recorder(...)
rec.log(0, patients_in_both=len(set(train_ids) & set(val_ids)))
```

Look at the data first: what each column holds, how it was collected and split, what the simplest forecast
scores, and which group matters most. A fault that you already found and repaired is not a risk: name what could
still go wrong. Read earlier verdicts for risks that came true. Do not list a risk you cannot
measure; tell the user about it instead.

### When the question is "why", plan the side runs too

Use this before any comparison (with and without a change, small and large, two methods), and when a model does
worse than hoped and you have candidate reasons. Signals that change along with a result are hints. To conclude,
each reason needs its own change run by itself. Write the plan before the first run:

```json
{
  "question": "Why does the wide network forecast worse than the narrow one?",
  "metric": "val_error", "better": "lower", "use": "last",
  "worse": "wide", "best": "narrow", "seeds": [0, 1, 2, 3],
  "reasons": [
    {"title": "The wide network takes too large steps",
     "log": "step_size", "expect": "lower",
     "run": "wide_small_steps", "change": "The wide network with a lower learning rate"}
  ]
}
```

- `best` is the version that did well. For one disappointing model, give the score that was hoped for instead, and
  let each side run repair one suspected cause.
- `use` says how a run is scored: its `last`, `mean` or `best` value of the metric.
- Name rival reasons, including the one you do not believe. Split a change into its parts: which network, which
  layer, which input. Each `log` must show that the side run did its job, so do not log the score again.
- Give every run `config={"run": "wide_small_steps", "seed": 0}`, and log every reason's number in every run.
- `python -m hypotrek.why why.json` says what could be concluded and draws the map. Tell the user how many runs it
  takes and roughly how long. If that is too much, use shorter runs or fewer reasons, not fewer than 3 seeds, and
  say which reasons can then only become hints.

Edit first and launch in a separate command. HypoTrek can hold the launch of a script that records
nothing, and then no part of that command has run.

## 2. Before a long run: check for blind spots

Do a trial of a few hundred updates into its own folder, then:

```bash
python -m hypotrek.explain --preflight runs/trial
```

Add what it asks for before starting the long run. `python -m hypotrek.explain --map runs/trial` draws what
could go wrong and what is logged to find it, as `map.html` and as `map.canvas` for Obsidian. Offer it to
the user when they want to see the plan, or after a run to see what is left.

## 3. After the run: read the verdict before changing anything

`finish()` prints it. For all the evidence, read `runs/<name>/verdict.md`, or run
`python -m hypotrek.explain runs/<name>`.

- **explained**: the best match, not proof. Do the "next test" first. It is usually far cheaper than a
  full run. Then fix that one thing and change nothing else.
- **open**: do not pick a favourite. Do the test that separates what is left.
- **unknown**: the reason is outside what HypoTrek knows. Say so, and investigate the data and the code.
- **worked**, with a warning: tell the user about the bug anyway.

With a plan: `python -m hypotrek.why why.json runs/*`. Report its words as they are: *supported*, *ruled out as the
main reason*, *not settled* or *only a hint*. Never turn a hint into a reason, never change the plan after seeing
a result, and never leave out a run. If nothing is supported, the reason is one that the map does not name: say so.

A verdict is about signals, not code. Compare it with the script: if they disagree, say so.

## 4. Before proposing the next run: do not repeat a failure

Read the earlier verdicts, for example `grep -H "^causes\|^verdict" runs/*/verdict.md`. If an idea
failed before, say what is different this time.

For seeds or settings that should behave alike but do not:
`python -m hypotrek.explain runs/weak --good runs/a runs/b`. Its results are leads, not causes.
