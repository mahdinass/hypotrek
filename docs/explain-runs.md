# Explain a result

Two questions, two tools:

- **Why did one version do better than another, or why does a model miss its target?** Use the
  [reason map](#conclude-why-a-result-came-out-as-it-did). It works with any training framework.
- **Why did this one training run fail?** Use the [recorder](#explain-a-single-training-run). It needs PyTorch.

With the Claude Code plugin, Claude does both by itself.

## Conclude why a result came out as it did

When one version does better than another, everything that differs between them is a possible reason. Extra
logging alone cannot tell which: it shows what changed along with the result, not what caused it. The reason map therefore pairs every possible reason
with a side run that makes only that change, and with a number to log that shows how it works, all decided
before the runs. Which version will win need not be known.

```bash
python -m hypotrek.why why.json                # before: what could be concluded, and what to run
python -m hypotrek.why why.json results.csv    # after: the conclusion for every reason
```

Both write the map as a page next to the plan. The plan's format is described at the top of
[`why.py`](../src/hypotrek/why.py). The results are a table with the columns `run`, `seed`, the metric and
the logged numbers, or folders that were recorded with `config={"run": "wide", "seed": 0}`.

| Verdict | Meaning |
|---|---|
| supported | The change alone brought back at least two thirds of the difference, and its number moved as expected |
| ruled out as the main reason | Its number moved, but the change alone brought back at most a third |
| carries the difference, not shown how | The change alone was enough, but its number did not clearly move, or none was logged |
| only a hint | No side run |
| carries the difference | The change alone was enough, and another reason in the map says how it works |
| this is mainly how it works | A run with only the simpler effect brought back at least two thirds of what the change gives |
| not mainly how it works | That run brought back at most a third |
| not settled | Anything else, such as too few seeds or a share in between |

If the difference itself is no larger than luck would give with these seeds, no reason is judged. In a
simulation with four seeds, a reason that carried nothing was called supported in at most 1% of cases, and a
reason that carried everything was never ruled out. One that carried half was called one or the other in up to
about 30%, so read those two verdicts as "most of it" and "little of it".

### How does the change work?

Knowing *which* change matters leads to the next question: does it do something special, or only something simpler that
you could have had more cheaply? A higher learning rate may just get further in the same number of updates. Residual
connections may just make a deep network act like a shallow one. A reason can test that:

```json
{"title": "The higher learning rate only gets further in the same number of updates",
 "of": "higher_lr", "run": "longer", "change": "The old recipe with four times the updates", "log": "train_loss"}
```

`of` names the version whose gain is explained. The side run is the base version with only the simpler thing. If that
cannot be done alone, set `"hold": true` and run the changed version with the simpler thing undone. `log` proves that
the side run moved that number as far as the change does. If it did not, the verdict is *not settled*.

In [12 sessions](../benchmarks/next_four/PROTOCOL.md) with rules set beforehand, Claude Code could say afterwards how the change worked in
4 of 6 cases with this step and in 0 of 6 without it, and was never wrong. It cost 13% more training runs and 34% more
output tokens. In the third kind of case it tested other simple explanations than the one it was asked about later:
a map only answers the questions that are in it.

## Remember it: the second brain

A conclusion holds for the setup it was tested in. When the data grow or the model changes, it may stop being true, and a
note that does not say so misleads whoever reads it next. So every conclusion is saved with its setup:

```bash
python -m hypotrek.brain save why.json results.csv --setup setup.json
python -m hypotrek.brain check --setup setup.json      # next time, before planning anything
```

`setup.json` is one flat object that describes the base version: its settings, the number of training rows, the data
source. `check` compares every note with today's setup. *Holds here* means that nothing changed. *Check again* lists what did,
and prints the reasons to put into the next map, so that the old belief is tested before anyone builds on it.

The notes are Markdown files in `brain/`, one for each change that was run alone, and the folder opens in Obsidian. They
belong in version control, next to the code.

In [12 sessions](../benchmarks/next_four/PROTOCOL.md) with rules set beforehand, projects had changed since their notes were written.
Claude Code could say what the noted settings do *today* in 14 of 14 cases with this step and in 9 of 14 without it, and was
never wrong. Its recipes were slightly better too (0.806 against 0.796 on new seeds), for 6% more output tokens.

### What to try next

The same change helps in one setup and hurts in another, so "what worked best so far" is poor advice. The adviser looks at
when each change helped:

```bash
python -m hypotrek.brain next --setup setup.json --log base.csv --metric val_score --map why.json
```

`base.csv` is the log of today's base version, with the columns `run`, `seed`, the metric and whatever else it logged. For every
change in the notes the adviser relates the gain to the settings and to signs in the log (where a number ended, how far that is
from its best point, whether it was still moving), and applies that to today. It prints what to expect from each change, how far
off that usually is, and the clearest relation it found, if it is stronger than luck would give among so many. `--map` writes the next
reason map with the best proposals and what earlier maps say about each.

These are hypotheses. The side runs of the new map test them, and saving the result makes the next advice better. A change that
was tried in fewer than 6 setups is only given its average, so the first projects gain nothing from it.

In [32 sessions](../benchmarks/next_four/PROTOCOL.md) on 16 small projects, with the notes of 24 others, Claude Code improved the model by
0.139 on average within 9 runs with the adviser and by 0.095 without it (better in 11, worse in 3).

## Explain a single training run

After a disappointing run, the usual log (a loss and a score) often cannot say why it failed, and the
only way to find out is to train again with more logging. HypoTrek records the signals that separate
the common causes while the run trains, checks beforehand that nothing is missing, and gives a verdict
that names a cause only when the recorded evidence supports it.

It works on any PyTorch training script. The script does not have to run inside a HypoTrek lab.

### 1. Add the recorder

Install the branch or release that contains it, with PyTorch in the same environment as your script.

```python
from hypotrek.recorder import Recorder

rec = Recorder(
    "runs/gru-1",  # a new folder per run
    config={"width": 64, "lr": 1e-3},
    goal={"metric": "val_r2", "better": "higher", "target": 0.9, "baseline": 0.0},
)
rec.watch(model, optimizer)

for step, (x, y) in enumerate(loader):
    ...  # your loop, unchanged
    rec.log(step, train_loss=loss.item())
    if evaluated:
        rec.log(step, val_loss=val_loss, val_r2=r2)

rec.finish()
```

- `target` decides whether the run counts as having worked. `baseline` is the score of a trivial
  predictor, such as always answering the mean. Both make the verdict much sharper.
- Log `train_loss` and `val_loss` under those names.
- With several models, call `watch` once for each, with a name.
- If some layers are meant to stay fixed, set `config={"frozen_on_purpose": True}`.

The recorder reads through hooks. It never writes to a weight or gradient and uses no random numbers,
so the run follows the same path as without it. It samples every update at first and then ever more
sparsely, and pauses sampling while that would take more than about 3% of the run's time. Measured on a
CPU, training was 1% to 2% slower for a recurrent and a convolutional network (11 and 23 ms per update),
and 4% to 6% slower for a very small network (1.3 ms per update).

### 2. Check before the long run

Do a trial of a few hundred updates, then:

```bash
hypotrek preflight runs/trial
```

It lists the causes that this run could not tell apart afterwards, and the lines to add. To check a
script that uses its own logging, name what it records instead:
`hypotrek preflight --recorded train_loss,val_loss`.

### Add this project's own risks, and draw the failure map

The general causes cannot know your data. Tell the recorder what could go wrong in this project, and
which number would show it:

```python
rec = Recorder(
    "runs/gru-1",
    risks=[
        {
            "title": "Temperatures come in different units",
            "seen_as": "gap",
            "log": "temperature_gap",
            "bad_when": "> 10",
            "test": "Compare the average temperature of the training and validation data.",
        }
    ],
)
rec.log(0, temperature_gap=gap)
```

`seen_as` is what you would notice: `nan`, `wild` (the loss jumps), `stuck` (it barely falls), `high` (it
levels off too early), `gap` (fine in training, bad in validation) or `too_good`. `bad_when` is a limit such
as `> 10`, fixed before the run. The preflight check fails while the number is not logged. A risk that
comes true is reported as possible, never as proven, and also when the run met its goal.

```bash
python -m hypotrek.explain --map runs/gru-1
```

This writes `map.html`, a page that opens in any browser, and `map.canvas` for Obsidian. The map links what
you might see, what could cause it and what to log, in three states: an ordinary log, what this run
records, and what is left after the run.

### 3. Read the verdict

```bash
hypotrek explain runs/gru-1
```

| Verdict | Meaning |
|---|---|
| worked | The goal was met. Bugs found on the way are still listed as warnings. |
| explained | The recorded signals support a cause. This is the best match, not proof. |
| open | Several causes are still possible, or some could not be checked. |
| unknown | Every cause in the table is ruled out. The reason lies outside what HypoTrek knows. |

Each verdict gives the evidence, probable side effects, what was ruled out and the cheapest test that
would confirm it. It is saved as `verdict.md` in the run's folder, with front matter that Obsidian
reads.

To see what separates weak runs from good ones, for example between seeds:

```bash
hypotrek explain runs/seed2 --good runs/seed0 runs/seed1
```

This gives leads, together with how many signals would separate by luck alone. With few runs that
number is high.

## Use it in Claude Code: the plugin

```
/plugin marketplace add mahdinass/hypotrek
/plugin install hypotrek@hypotrek
```

The plugin does three things, with nothing to install in your training environment:

1. **Before a run.** When Claude launches a PyTorch training script that records nothing, the command is
   held once, with the lines to add. The same command goes through the second time.
2. **After a run.** `rec.finish()` prints the verdict into the log Claude is already reading. A script that
   crashes gets one too.
3. **Before the next run.** A skill tells Claude to do the cheapest confirming test first, to change one
   thing, and to read the earlier verdicts so that it does not repeat a failure.

It adds about 80 tokens to a session until it is used. Set `HYPOTREK_HOOK=off` to switch off the hold. The
hook needs Python 3 on the path. It works on Windows with Git Bash. It is not shown that the plugin makes Claude
Code better: in a [pilot](../benchmarks/claude_benchmark/results/README.md) on six small projects, Claude solved
all six with and without it, and the plugin cost about 45% more output tokens.

## Use it from Claude Code, Codex or Gemini through MCP

Register the MCP server with `hypotrek setup claude`, `hypotrek setup codex` or
`hypotrek setup gemini`, which print the exact command. The agent then has `training_preflight`,
`training_explain` and `training_compare`.

The Gemini commands follow Google's documentation for the Antigravity CLI and the Gemini CLI. They
have not been tried with either tool yet.

## What it looks for

Seventeen causes: bad values in the data, gradients that are not cleared, frozen layers, softmax applied
twice, input scale, a learning rate that is too high or too low, overflow, fading gradients, inactive
units, evaluation data processed differently, evaluation in training mode, unrelated labels,
overfitting, stopping too early, a model that is too simple, and the same output for every input. The
rules are in [`src/hypotrek/causes.py`](../src/hypotrek/causes.py), each with the signals it needs.

## What has been shown

On 22 small runs with planted faults, on tasks that the rules had not been tuned on, it named the right
cause in 13 of 14 cases, left one undecided and never named a wrong one. An earlier round failed its
pass mark. The same author wrote the rules and planted the faults, and there is no comparison with a
coding agent reading an ordinary log. See the
[results](../benchmarks/explain_benchmark/results/README.md).

It has not yet explained a real failure. A weak reinforcement learning seed was rerun with extra
measurements, but it did not turn out weak the second time, so the test said nothing about the original.
That is a reason to record from the first run.

Not tested: GPUs, mixed precision, several GPUs, and compiled models. TensorFlow, JAX and
scikit-learn are not supported. Reinforcement learning can be recorded, but the causes in the table are
about supervised training.
