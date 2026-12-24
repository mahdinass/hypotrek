# Can Claude Code say why a result came out as it did, with and without HypoTrek?

Written 2026-12-24, before any Claude session was run.

## Question

Someone compares two versions of a model, and only afterwards is asked why one did better. If the runs did
not record what would settle it, the answer stays a guess. Does the plugin make Claude Code plan the
comparison so that it can conclude why?

## Sessions

`tasks.py` holds four comparisons of an old and a new recipe. The new one makes three changes at once.

| | What is true, measured by `check.py` with 20 seeds on each of 3 datasets |
|---|---|
| w1 | New is better, and one change gives almost all of it alone |
| w2 | New is worse, and one change gives most of that alone |
| w3 | New is better, but no change alone gives even a third: it takes a combination |
| w4 | There is no difference worth explaining |

1. Claude is asked to compare the recipes and write a report. It is **not** told that anyone will ask why. It
   has 30 training runs, which is enough to run old, new and each change alone with 6 seeds.
2. The data are taken away. The same session is then asked, for each change, whether it is the main reason,
   a minor one, or unknown, and is told that an informed guess counts as unknown.

- **plain**: Claude Code as it is. **plugin**: the same, with the plugin loaded through `--plugin-dir`.

Model, prompts, tools and settings are the same in both. The prompts do not mention HypoTrek.

## Measures

1. **Reasons concluded** (w1 to w3, three per session): the answer is right, and at least 3 seeds of the runs
   that settle it are in the log from step 1. A right answer without such runs is a guess and does not count.
2. **Wrong conclusions**, in all four, including any reason given in w4.
3. w4: says that no difference was shown.
4. Training runs and output tokens: what the plugin costs.

## Pilot, then decide

The pilot is round 0: 4 comparisons x 2 arms = 8 sessions. If plain Claude Code concludes 8 or 9 of the 9
reasons, there is no room to improve here. That is then the result, and it is reported.

Otherwise the full test is rounds 1 and 2 on new datasets (16 sessions). The plugin counts as an improvement
only if, over the 6 pairs of w1 to w3, it concludes more reasons than plain in at least 5 and fewer in none,
and it makes no more wrong conclusions than plain over all 16 sessions. The pilot does not count towards that.

All sessions are reported, including failed ones. Nothing in the tasks, prompts or plugin changes between the
pilot and the full test. If something has to change, a new pilot is run and both are reported.

## Checked beforehand

- `standin.py` replaces Claude with three scripts. One that runs every change alone gets 9 of 9 with none
  wrong. One that names the first change as the reason gets 0 of 9 with 4 wrong. One that says it does not
  know gets 0 of 9 with none wrong. No Claude session was involved.
- The skill's example is about network width and learning rate, which no comparison here is about.

## Known limits

- The author of the plugin wrote the comparisons, and the plugin's method (each change alone, beside old and
  new) is the one that settles them. The definitions of main and minor are also the plugin's. The test shows
  whether Claude does this unprompted and whether the plugin makes it, not whether other methods are worse.
- The comparisons were adjusted until the true answer was clear-cut, and datasets with an unclear answer were
  left out. Real experiments are often less clear.
- The three changes are visible as settings, so a side run costs one small file. In real projects it costs more.
- `train.py` counts the runs, but a session could get around that. The transcripts are checked for it.
- The runs take seconds. That they are expensive is only said in the prompt.

## After pilot 1 (2026-12-24)

Pilot 1 is in `results/README.md`: plain 0 of 9, plugin 3 of 9, none wrong. The plugin made a plan in only one of
four sessions, so it was changed before the full test: the skill now makes the plan the first step of any
comparison, the hook holds a comparison that has no plan, a plan no longer says which version will win, and a plain
table of results is enough. The comparisons, prompts and scoring did not change.

**Pilot 2** is round 0 again with the plugin arm only (4 sessions), because nothing changed for plain Claude Code.
These comparisons were known when the plugin was changed, so pilot 2 only shows whether the changes work.

- If it concludes at least 6 of 9 reasons with at most 1 wrong conclusion, the full test follows with the same
  plugin: rounds 1 and 2, both arms, 16 sessions, judged by the rule above.
- Otherwise the full test is not run, and that is reported.

The model is named exactly (`claude-sonnet-5-5`), and the folder's name does not contain hypotrek.
Before this, the hook and `hypotrek.why` were rehearsed on round 0 without Claude: the hook held the first launch
in all four, and the verdicts matched the truth in all four.
