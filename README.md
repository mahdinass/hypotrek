# HypoTrek

**Claude Code can tell you which model did better. HypoTrek gets it to run the experiments that show why.**

[![CI](https://github.com/mahdinass/hypotrek/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahdinass/hypotrek/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

You train two versions of a model, and one wins. Then someone asks why, and the honest answer is "we can't tell from
these runs", because everything changed at once and nothing that would settle it was run. Finding out means training
again.

HypoTrek is a Claude Code plugin that asks the question first. Before the first run, Claude writes a **reason map**: every
possible reason for the result, and the run that would confirm it or rule it out. Afterwards HypoTrek reads the scores and
says which reasons hold.

![A reason map after the runs. Three possible reasons why input normalization helped a reinforcement learning agent, each with what was logged, the side run that tested it and a verdict: one supported, two ruled out.](docs/images/reason-map.png)

## Does it work?

We gave Claude Code pairs of training recipes to compare, took the data away, and only then asked why the result came out
as it did. The true reasons had been measured beforehand, and an answer only counted if Claude's own runs backed it up.

| 16 sessions, 8 each | Claude Code | Claude Code with HypoTrek |
|---|---|---|
| **Reasons concluded** | **0 of 18** | **18 of 18** |
| Wrong conclusions | 0 | 0 |
| Training runs used | 226 | 195 |
| Output tokens | 33,702 | 32,747 |

Claude Code alone nearly always ran only the old and the new recipe, up to 15 times each, and then said that it could
not tell why. With HypoTrek it ran each change by itself, every time. The rule for what would count as an improvement was
written down before the test. ([Results](benchmarks/why_benchmark/results/full-test.md),
[protocol](benchmarks/why_benchmark/PROTOCOL.md))

Three later additions were tested in the same way, each against the plugin without it:

| | Without | With |
|---|---|---|
| **How does the change work?** Is it only something simpler, such as "it just trains longer"? (12 sessions) | 0 of 6 | **4 of 6** |
| **Does an old conclusion still hold**, now that the data or the model changed? (12 sessions) | 9 of 14 | **14 of 14** |
| **What should we try next?** How much the model improved in 9 runs, with the notes of 24 earlier projects (32 sessions) | +0.095 | **+0.139** |

No conclusion was wrong. The last row is accuracy or R² on 16 small projects, better in 11 and worse in 3 (t = 2.24). Two other
additions showed no benefit and were left out. ([All of it](benchmarks/next_four/README.md))

**On a real problem it explains more, but does not make the model better.** In 24 sessions on open battery data, Claude Code had 40 runs to
improve a model. With HypoTrek it could back up 3.1 answers about why per session, against 0.6 without, and named the most important change in
7 of 12 sessions against 2 of 12. Both had 5 wrong answers. But the model was better *without* HypoTrek in 11 of 12 pairs (29.7% against 24.6% lower
error), probably because the runs that explain are not spent on searching. Use it when you need to know why, not to win a
leaderboard. ([Results](benchmarks/real_project/README.md))

**What this does not show.** The other comparisons were small, and were written by HypoTrek's author to have a clear answer. One
model was tested (Claude Sonnet 5.5). An [earlier test](benchmarks/claude_benchmark/results/README.md), on repairing broken training projects,
found no benefit.

## Install

In Claude Code:

```
/plugin marketplace add mahdinass/hypotrek
/plugin install hypotrek@hypotrek
```

Python 3.10 or later must be on your `PATH`. There is nothing else to install (the adviser for what to try next
uses numpy, which training environments have) and no account or API key. Then work as usual:

> Compare recipes/new.json with recipes/old.json and write a report.

Claude plans the map by itself. To see one without training anything, ask: *"Make a reason map for why my last
experiment came out as it did, but don't run it."*

## How it works

```mermaid
flowchart LR
    q["New beats old.<br/>Why?"] --> a["Reason A"] --> ra["Run: old + A only"] --> va["Ruled out"]
    q --> b["Reason B"] --> rb["Run: old + B only"] --> vb["Carries the difference"]
    q --> c["Reason C"] --> rc["Run: old + C only"] --> vc["Ruled out"]
```

1. **Before the runs**, Claude writes `why.json`: the two versions, the possible reasons, and for each one a *side run*
   that makes only that change. It can also name a number to log that shows how the change works. HypoTrek checks the plan
   and counts the runs. If a comparison is launched without one, it holds the command once and says what is missing.
2. **After the runs**, `python -m hypotrek.why why.json results.csv` compares every side run with both versions over the same
   seeds. It writes the conclusion and draws the map as a page.

| Verdict | Meaning |
|---|---|
| supported | The change alone gives at least two thirds of the difference, and the logged number moved as expected |
| carries the difference, not shown how | The same, but nothing was logged that shows how |
| ruled out as the main reason | The change alone gives at most a third |
| not settled, only a hint | The runs do not say, or there was no side run |

If the difference is no larger than luck between seeds would give, it says so and explains nothing.

3. **How it works.** For the change that matters, a second round of side runs tests the simpler explanations: does a higher
   learning rate do more than train longer? The verdict is *mainly how it works*, *not mainly how it works* or *not settled*.
4. **Next time.** Conclusions are saved as Markdown notes in `brain/`, each with the setup it was tested in. Before the next
   comparison HypoTrek says which still hold and which must be tested again, because something changed since.
5. **What to try.** Once there are notes from six or more setups, HypoTrek learns from them when each change helps, for example
   only where the validation loss is far above the training loss. It compares that with your model's settings and log, and drafts the
   next map with the most promising changes. The more you save, the better it gets.

The side runs cost training time: three changes need three more versions. If that is too much, Claude is told to use
shorter runs or to say what can then not be concluded.

**An example from a real project.** A student project found that input normalization helped a deep reinforcement learning
agent, but could not say why. With a map and 20 short runs, normalizing only the critics' input gave 83% of the gain,
and normalizing only the actor's gave none. ([Details](benchmarks/why_rl/README.md))

## When a single run goes wrong

HypoTrek can also record what happens inside a PyTorch model while it trains, and check the usual causes of a failed run:

```python
from hypotrek.recorder import Recorder

rec = Recorder("runs/gru-1", goal={"metric": "val_r2", "better": "higher", "target": 0.9, "baseline": 0.0})
rec.watch(model, optimizer)                 # once, before the training loop
rec.log(step, train_loss=loss.item())       # inside it, with numbers you already have
rec.finish()                                # says which causes fit, and which are ruled out
```

Its latest check on 22 planted runs named 13 of 14 causes and none wrongly, after a first round that missed its pass mark.
([Guide](docs/explain-runs.md), [results](benchmarks/explain_benchmark/results/README.md))

## Without Claude Code

The map is a plain Python module and works with any training framework, because it only reads a table of scores:

```bash
pip install "git+https://github.com/mahdinass/hypotrek"
python -m hypotrek.why why.json                # check the plan and count the runs
python -m hypotrek.why why.json results.csv    # the conclusion
```

The [guide](docs/explain-runs.md) describes the format. Whether other agents, such as Codex or Gemini, plan maps as
reliably has not been tested.

## The HypoTrek lab

The repository also holds the project's first part: a local MCP server in which agents run pre-registered experiments
on tabular data, with metrics that the lab computes and a signed record. It works as specified, but two benchmarks found no
detectable advantage in model quality. It is documented in [docs/lab.md](docs/lab.md), and its latest release is
[v0.3.0](https://github.com/mahdinass/hypotrek/releases/tag/v0.3.0).

## Documentation

| | |
|---|---|
| [Explain a result](docs/explain-runs.md) | the reason map, the recorder and the failure map |
| [Benchmarks](benchmarks/README.md) | every protocol and result, including those that found no benefit |
| [The lab](docs/lab.md) | setup, evidence and limits of the MCP research lab |
| [Validation](docs/validation.md) | what has been demonstrated and what has not |
| [Changelog](CHANGELOG.md) | version history |

More on the lab: [architecture](docs/architecture.md), [scientific integrity](docs/scientific-integrity.md),
[collaboration](docs/collaboration.md), [tools](docs/tools.md), [extending](docs/extending.md),
[Claude Code](docs/integrations/claude-code.md) and [Codex](docs/integrations/codex.md) setup.

## Contributing

HypoTrek is developed by one person. The most useful thing you can send is a comparison where the map gave a wrong or
useless answer: please open an [issue](https://github.com/mahdinass/hypotrek/issues/new/choose). See
[CONTRIBUTING.md](CONTRIBUTING.md) and, for security reports, [SECURITY.md](SECURITY.md). To cite the software, use
[CITATION.cff](CITATION.cff).

## License

[Apache License 2.0](LICENSE).
