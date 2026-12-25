---
name: explain-training
description: Use before any PyTorch training run of more than about a minute, before comparing versions, settings or methods (a new recipe against an old one, an ablation, a tuning round), and whenever a model does worse than hoped or the user asks why. Plans the runs and the tracking that let you conclude why a result came out as it did, then reads the verdict.
---

# Results that can be explained

After any result comes the question why. An ordinary log rarely answers it, and what was not run or measured
cannot be recovered afterwards. So plan first, train second, and change the model only on evidence.

- **Comparing versions, settings or methods?** Do step 1. If the runs already log their scores, that is enough
  and step 2 is optional.
- **Making one model better over many runs?** Do "Improving a model" at the end of step 1.
- **A single model?** Start at step 2.

## 0. First: what does this project already know?

If there is a `brain/` folder, read what was concluded before planning anything. A conclusion holds for the setup it was
tested in, so describe today's in `setup.json`, one flat object with the settings of the base version, the number of
training rows, the data source and the kind of model, using the names in the notes, and run:

```bash
python -m hypotrek.brain check --setup setup.json
```

- **holds here**: use it, and do not spend runs on it again.
- **check again**: something changed since. It is a guess now, also when it says that something does *not* work, and the
  team still believes it. So settle these before trying anything new: put the reasons that the command prints into the
  `why.json` of step 1, with the noted value, not a milder one. A change that is already in today's version is tested
  by running that version without it. Then look for new ideas, starting from what turned out to help today.

**What to try next.** When the notes come from several setups, do not pick what worked best on average, or what usually
works: the same change helps in one setup and hurts in another. Train today's base version first, and ask:

```bash
python -m hypotrek.brain next --setup setup.json --log base.csv --metric val_score --map why.json
```

`base.csv` has the columns `run`, `seed` and what the base version logged, one row for every evaluation (or give the
recorded run folders). It learns from all notes which settings and which signs in the log go together with a gain from
each change, and says what to expect today and how far off that usually is. `--map` writes the next reason map with the
best proposals and what earlier maps say about each. Follow its order unless you know a fact that the notes do not hold, and
say so if you depart from it. With few runs left, test the first proposals each alone, and skip `against`'s
combined version: give the score you hope for instead. Its proposals are hypotheses: add your own ideas that nobody tried, test, and save again,
so that the next map starts wiser. For many setups at once, call it for each.

## 1. Before a comparison: plan how you will know why

Running the old version and the new one shows *which* is better, never *why*, however many seeds. To conclude why,
every change must also be run alone. This belongs to the comparison even when the user only asked which is better:
they will ask why next, and by then it may be too late. So do it without asking when it fits in the runs you
have. Divide those runs: a few seeds of each version and each side run tell more than many seeds of two versions.

Write `why.json` in the project folder before the first run:

```json
{
  "question": "Why do the wide and the narrow network differ?",
  "metric": "val_error", "better": "lower", "use": "last",
  "base": "wide", "against": "narrow", "seeds": [0, 1, 2, 3],
  "reasons": [
    {"title": "The wide network takes too large steps",
     "run": "wide_small_steps", "change": "The wide network with a lower learning rate",
     "log": "step_size", "expect": "lower"}
  ]
}
```

- `base` is the version that the side runs start from, `against` the other one. You need not know which will win.
  For one disappointing model, `against` is the score that was hoped for, and each side run repairs one suspect.
- Several changes at once: one reason and one side run for each, including the changes you think are harmless.
  One change: go straight to how it works, below.
- `log` and `expect` name a number that shows *how* the change works. Leave both out if nothing fits, and then the
  plan can only show *which* change matters. Never use the score itself.
- `use` says how a run is scored: its `last`, `mean` or `best` value of the metric.
- Use the same seeds for every version, at least 3.

**How does it work?** Knowing *which* change matters, people ask what it does. A change nearly always does something
plainer as well, and that may be all there is to it: a schedule also makes the steps smaller, a bigger batch also
shows more data, dropout also slows the training down. For the change that matters, or the only change, ask what
simpler thing someone would say it "just" does, and test the 2 or 3 likeliest, each with a reason like this:

```json
{"title": "The schedule helps only because its steps are smaller on average", "of": "new",
 "run": "small_steps", "change": "The old version with constant steps of that average size",
 "log": "mean_lr", "expect": "lower"}
```

- `of` is the version whose gain is explained: a side run, or `against` when there is only one change.
- The side run is the base version with only the simpler thing. If that cannot be done alone, use `"hold": true` and
  run the changed version with the simpler thing undone.
- `log` is required: it proves that the side run moved that number as far as the change does.
- `log` is a number that is already in the results, such as the depth, the average step size, the rows seen or the
  final training loss, or one that you add. `expect` may be left out here.
- With several changes, do it in two rounds. Keep a quarter of the runs back. When the first verdict shows which change
  matters, add one or two of these reasons to the plan, run them on the same seeds, and read the verdict again. Do not
  hand in a report that says *which* change matters while you still have runs to find out *how*. Adding a question is
  fine; changing one after its result is not.

`python -m hypotrek.why why.json` checks the plan, counts the runs and draws the map. If they are too many, make them
shorter, or drop the side runs that matter least and tell the user what can then not be concluded. Do not go
under 3 seeds.

Put the results in a table, `results.csv`, with the columns `run`, `seed`, the metric and the logged numbers, or
record every run with `config={"run": "wide_small_steps", "seed": 0}` (step 2). Then:

```bash
python -m hypotrek.why why.json results.csv
```

Report its words as they are: *supported*, *carries the difference, not shown how*, *ruled out as the main reason*,
*this is mainly how it works*, *not mainly how it works*, *not settled* or *only a hint*. Never turn a hint into a reason, change the plan after seeing a result, or leave out a
run. If nothing is supported, it may take several changes together, or a reason that the map does not name: say so.
Put the conclusion in your report, also when nobody asked for it.

Then save it for the next session: `python -m hypotrek.brain save why.json results.csv --setup setup.json`, where the
setup describes the base version of this plan.

### Improving a model over many runs

Here the versions are not known beforehand, so do not plan side runs for a recipe that you have not found yet. Let the
runs of the search answer the why as well:

1. **Search with about 60% of the runs.** Start from today's version, and from then on change *one thing at a time in
   the best version so far*. A thing is one setting, or a few that make no sense apart; give each a switch, so that it can
   be taken out again. Every step is then a clean comparison. One seed is enough while the differences are clearly larger
   than between seeds; run today's version with 3 to know. Look wide before you tune: what the model sees, what the target
   is, how the loss weighs errors compared with the score, and how long it trains usually give more than its size.
2. **Try a failed idea again** when the best version has changed much. An input that hurts a short training can be
   what a longer one needs, so "it did not help" holds only for the version it was tried in.
3. **Then take every change out of the best version, one at a time.** What is not missed goes out of the recipe: it
   was luck, and it makes the model worse on new data more often than better. This is a plan like the one above: `why.json`
   with `"base": "best"`, `"against": "start"`, and a reason with the run `best_without_x` for each change. Runs of the
   search that are the same recipe count, so add only the seeds that are missing.
4. **Use what is left to know what the changes do alone** in today's version, the most important first.

When the rows belong to units such as patients, machines or batteries, look at the units too: a change that lowers the mean
error but makes it worse for half of them is weak evidence, however many seeds agree. Report for each change what
it does alone and what is lost without it. If the two differ, the changes work together: say with which.

## 2. Before a single run: add the recorder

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

Edit first and launch in a separate command. HypoTrek can hold the launch of a training that could not be
explained, and then no part of that command has run.

## 3. Before a long run: check for blind spots

Do a trial of a few hundred updates into its own folder, then:

```bash
python -m hypotrek.explain --preflight runs/trial
```

Add what it asks for before starting the long run. `python -m hypotrek.explain --map runs/trial` draws what
could go wrong and what is logged to find it, as `map.html` and as `map.canvas` for Obsidian. Offer it to
the user when they want to see the plan, or after a run to see what is left.

## 4. After the run: read the verdict before changing anything

`finish()` prints it. For all the evidence, read `runs/<name>/verdict.md`, or run
`python -m hypotrek.explain runs/<name>`.

- **explained**: the best match, not proof. Do the "next test" first. It is usually far cheaper than a
  full run. Then fix that one thing and change nothing else.
- **open**: do not pick a favourite. Do the test that separates what is left.
- **unknown**: the reason is outside what HypoTrek knows. Say so, and investigate the data and the code.
- **worked**, with a warning: tell the user about the bug anyway.

A verdict is about signals, not code. Compare it with the script: if they disagree, say so.

## 5. Before proposing the next run: do not repeat a failure

Read the earlier verdicts, for example `grep -H "^causes\|^verdict" runs/*/verdict.md`. If an idea
failed before, say what is different this time.

For seeds or settings that should behave alike but do not:
`python -m hypotrek.explain runs/weak --good runs/a runs/b`. Its results are leads, not causes.
