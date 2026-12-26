# What made this finished model better?

Written on 2026-12-26, before any session. A model was improved over many runs, by somebody who was free to change what they liked.
Afterwards the team asks which of the changes matter. Is a tool that takes the model apart better at this than Claude Code alone?

**Cases.** Projects that plain Claude Code handed in in `../real_project`. The session gets the code, the first and the final recipe and the data,
but no report, no log and no other recipe. A project that trains on the validation batteries is no case, and neither is one with fewer than 4
changed settings.

**Budget.** 40 training runs, as many as the search had, for both arms.

**Questions.** For every changed setting: does the final model get clearly worse without it (by more than a tenth of the whole improvement)? Which
setting matters most? Which settings can all go back at the same time? The last one is there because two changes can cover for each
other: then neither seems to matter alone, and the model breaks when both go.

**Truth.** Separate runs with 10 seeds that no session used, on the same validation batteries. An answer within two standard errors of the line is
right either way. This says what the changes do on these batteries, not on others.

**Pilot 1**: HUST-r1, MIT-r1 and TJU-r1, plain Claude Code only, 3 sessions. If it already answers nearly everything rightly, a tool has nothing to add to
the answers, and at most to their price, and the plan changes.

Result (2026-12-26, c99b356, claude-sonnet-5-5): plain Claude Code answered all 33 settings rightly, none wrong and none unknown, and all
three of its drop lists hold (15 settings). It named the main change in 1 of 3; in MIT "unknown" was honest, as two settings tie, and in TJU
more seeds would have shown it. It put each setting back alone, spent extra seeds on the close ones and then tested a group, which is what
the tool below does. One right answer (HUST, `cycle`) counts only because it lies within the margin. So on these cases there is no gap in the
answers for a tool to fill. In the first battery test, where Claude had to search and explain within the same runs, it concluded 0.6 per session.
Three cases, all with settings by name in a recipe, and mostly little luck between seeds.

**The tool alone** (`tool.py`, no Claude): `hypotrek.takeapart` answers the same question on the pilot's cases with the same 40 runs. It
undoes each change once, then puts every further run where most is still open, and undoes together everything that seems to do nothing.
Its design was fixed on invented models before it saw a battery case.

Result (2026-12-26, 9ea3f19, 40 runs each): 31 of 33 settings right, none wrong, 2 unknown; all three drop lists hold (18 settings). Main change
right in 2 of 3 and wrong in 1 (TJU): three leading changes had one seed each and could not be told apart, but the report named one flatly. It used
no tokens and 23 minutes in all against 31. So the tool is about as good as plain Claude Code and not better, and it was surer than its runs allowed.

**Decision:** the test that counts is not run for this question. There is no gap to show on models like these. `takeapart` is not added to the plugin.

**Do the reports match the runs?** (2026-12-26, no new runs) One reader, not blind to the arm, compared 33 earlier reports with their logs: the pilot's 3, and
from `../real_project` 12 plain, 6 fresh and 12 with HypoTrek. Of about 1,240 statements that could be checked, 28 were wrong (2%), and the share was the
same with HypoTrek (12 of about 578) as without (16 of about 662). 19 of the 33 reports had at least one, and in 9 it touched a conclusion. None
changed which recipe was handed in. The most common serious kind, in both arms, was to give one setting the whole difference between two runs that differ in
more than that setting. A run that was never made was claimed once. So HypoTrek does not make the reports more reliable as it is.

**The rule for the test that counts** is written here before it runs, on cases that no pilot used.

## What do the changes do to the batteries?

Mahdi's own idea, not tested above: a cause map that says what to log, and a layer of data that shows which changes and combinations cause which kind of
effect. Looked at on the three pilot models without any Claude session (`rerun.py`, `behaviour.py`, `patterns.py`): each of the 33 changes taken out with
10 seeds, all 169 pairs with 5, every prediction kept, measured on the validation batteries and on as many that no session ever saw. The saved
predictions had one seed for most changes and no pair, so the versions were trained again. No rule was written beforehand, so this is a search for
leads and not a test. Results (2026-12-26):

- **Combinations are real.** 47 of 169 pairs have a clear effect together that the two alone do not show (5% false discoveries, over 5% of the whole
  improvement). 34 of them are clear on the unseen batteries too, and 32 of those go the same way. Example: in MIT, `epochs` and `scale_target` cost 1%
  and 9% of the improvement alone, and 48% together. The group removals made before hid this, as they held only changes that do nothing.
- **Moving the same batteries does not show them.** Overlap of the shifts finds the clear pairs no better than luck on validation (AUC 0.48) and hardly on
  unseen batteries (0.61). Pairs with an overlap over 0.7 are more often clear (5 of 10, 7 of 9), but nearly all clear pairs have less.
- **Worst batteries or the rest: mostly noise.** The split repeats between seeds, but not between sets of batteries (rank correlation -0.06). Only dropout
  in TJU clearly saves the worst batteries on both.
- **Similar changes, similar marks: only three of eleven kinds.** Scaling the target, averaging networks and weighting batteries equally leave the same mark in
  all three models, in the spread between seeds or the mean prediction. Without those three kinds nothing is left that differs from luck.
- **Verdicts depend on the batteries.** 4 of the 33 answers that pilot 1 counted as right turn on unseen batteries. All 4 were unclear once the luck in which
  batteries were drawn was counted, which needs predictions per battery. The 14 that stayed clear all hold.
- **Plain Claude Code** named none of the pairs. Two of its reports say in general that effects do not add up. It was asked only about the overall error.

Limits: three models, one task, and the two sets of batteries share the same training runs.

### Are 40 runs enough to find the important pairs?

Written before the plans were tried (2026-12-26). The table of pairs had been seen by then, so the plans are not blind, and a pass here would still
need new models. No new trainings: every plan draws its runs from the saved ones (`plan40.py`).

- **Budget:** 40 runs per model. The final model 3 times, the first model once, every change alone once, and the rest on pairs, one run each: 27 of 36
  pairs in HUST, 23 of 78 in MIT, 25 of 55 in TJU.
- **Important:** a combination effect of at least 10% of the whole improvement in the seeds that the plan did not draw, for a pair marked clear above.
- **Found:** the plan ran the pair, and its own runs show an effect of at least 10%.
- **Plans:** random pairs; the changes with the largest effects alone first; the changes with the smallest effects first; the pairs whose shifts overlap
  most; and one that learns as it goes: every change in one pair first, then the changes whose pairs surprised most so far.
- **Enough:** a plan finds at least 75% of the important pairs on average over the three models and at least 60% in each, and at least 80% of what it
  reports is important. To be worth building, it must also find at least 15 points more than random pairs on average, and not less in any model.
- Also reported: how many runs each plan would need for 75%, and how many clear pairs luck alone gives among 169.

Result (2026-12-26): **no plan passes.** Averages over the three models, with one run per pair:

| Plan | Important pairs found | HUST, MIT, TJU | Of what it reports, important | Runs needed for 75% |
|---|---|---|---|---|
| Random pairs | 45% | 69%, 25%, 41% | 64% | 61 |
| Largest effects alone first | 74% | 87%, 49%, 85% | 67% | 46 |
| Smallest effects alone first | 19% | 46%, 6%, 6% | 53% | 70 |
| Shifts that overlap most | 46% | 65%, 39%, 34% | 62% | 64 |
| Learning as it goes | 66% | 90%, 31%, 76% | 67% | 48 |

The simplest plan is the best one, 29 points over random, and needs no predictions per battery. It falls short in MIT, where 13 changes give 78 pairs (about 70 runs
for 75%), and a third of what it reports is not important, as one run per pair is too few. It also misses most backups, the pairs in which neither change seems to matter
alone: 0.2 of 3.8 in MIT. Overlap finds 2.0 of those 3.8, but does no better than random over all, so that is a lead at most.

**Luck:** if no two changes had any effect on each other, 0.4 of the 169 pairs would be called clear on average, and 2 or fewer in 95% of the cases (4,000 draws, the
seeds of a model changing sign together because its pairs share runs). 47 were seen. Without the correction for 169 tests luck alone gives about 9, against 66 seen. With
five seeds these draws are rough.

### Three leads from Gemini

Gemini read the tables and named three things that the text above missed. Rules written before they were tried (2026-12-26). The leads were found
in these same three models, so a pass is not a proof, but a failure counts.

- **A. Activity instead of overlap.** How far a change moves the predictions (`shift_size`) says whether it can take part in a combination. The table has it from 10
  seeds; a plan with 40 runs has one run per change. Two plans are added to `plan40.py`: largest product and largest sum of the two shifts, each from the
  plan's own run against its own three runs of the final model. Judged at 10% as before and at the 20% that Gemini proposes, by the same bar (75% on average, 60%
  in each model, 80% of the reports right). It is worth its predictions only if it also finds at least 10 points more than "largest alone", which needs none.
- **B. Undo the quiet but active changes together.** All changes that lose less than 10% alone and move the predictions by at least 8 cycles, in one run. If more than
  10% is lost beyond the sum of the singles, the group is made smaller step by step (delta debugging) until no part can be left out. This needs trainings that are not saved
  (sets of three and more), without Claude. Tried with each of 5 seeds per model. It works if it ends at an important pair in at least 80% of the tries in which the
  model has a backup pair, within the 40 runs.
- **C. Error over batteries.** Verdicts that are at least 2 standard errors over batteries from the 10% line should hold on other batteries. All batteries of a model
  are split in two halves 500 times; the verdict and its error come from one half and are checked on the other. It works if at least 95% of the clear ones hold, and at least
  3 points more than of equally many verdicts picked only by their distance from the line, which needs no predictions per battery.

Result (2026-12-26): **A passes only at the 20% line, B fails, C misses its bar by half a point but is the most useful of the three.**

**A. Activity, measured from the plan's own single run.** Important pairs found, average (HUST, MIT, TJU), and the share of reports that are important:

| Plan | At 10% | Right | At 20% | Right |
|---|---|---|---|---|
| Random pairs | 45% (69, 25, 41) | 64% | 45% (67, 30, 39) | 81% |
| Largest effects alone first | 74% (87, 49, 85) | 67% | 59% (85, 7, 86) | 76% |
| Largest product of the shifts | 78% (84, 57, 93) | 69% | **78% (82, 66, 86)** | **86%** |
| Largest sum of the shifts | 79% (83, 62, 93) | 69% | 72% (81, 50, 86) | 87% |

- At 10% both fail: too few reports are right, and they find only 4 to 5 points more than "largest alone".
- At 20% the product passes every part of the bar, 19 points over "largest alone". All of that lead comes from MIT, where only 2 pairs are that large; in HUST and TJU
  it is no better. The 20% line was also chosen after the tables had been read. So this is a lead that needs new models, not a result.
- Leaving out changes that move the predictions by less than 8 cycles, judged from one run, keeps 86%, 60% and 81% of the pairs (HUST, MIT, TJU) and 96%, 92% and 100% of the
  important ones at 10%. That is about a quarter fewer pairs, not the 40% that the averages over 10 seeds suggest.

**B. The quiet but active changes together** (`together.py`, sets of three and more trained for this). It ended at a real backup pair in 6 of the 10 tries in models that have one
(HUST 4 of 5, MIT 2 of 5); 8 were needed.

- In 3 of the 5 MIT tries the group of seven held two or three real backup pairs and still lost no more than the sum of its singles (-0.4% to -1.9%). One of them,
  epochs with scale_target, costs about half of the improvement when undone alone. So an undone group that looks harmless does not show that its parts are.
- In TJU, which has no backup pair, 2 of 5 tries ended at the same set of three (n_models, smooth, weight_decay). The third seed with that same starting group
  showed nothing. Whether that set is real was not checked.
- Where it works it is cheap: 4 runs in HUST, 5 and 10 in MIT.

**C. Error over batteries** (`holds.py`):

| Verdicts | Share of all | Hold on the other half |
|---|---|---|
| All | 100% | 83.6% |
| At least 2 standard errors over batteries from the line | 32% | **94.5%** (HUST 92.1, MIT 95.5, TJU 94.6) |
| As many, picked by distance from the line | 32% | 82.0% |
| As many, picked by the error over seeds | 32% | 86.8% |
| At least 2 standard errors over seeds from the line | 91% | 85.6% |

The bar was 95%, so by the letter it fails. The second part passes clearly, 12.5 points over distance from the line. Repeating seeds, which is the usual check, calls 91% of the verdicts clear, and one in seven
of those turns on other batteries. The price is that two thirds of the verdicts are left open with half of the batteries. The check on the other half is itself noisy, so 94.5% is
on the low side if anything.

### The same leads on three models that nobody has looked at

Rules written before these models were chosen or trained (2026-12-26). No Claude sessions: finished projects from the counted test, retrained with changes undone.

- **Models:** one per lab (HUST, MIT, TJU), from the sessions with plain Claude Code. The first round after round 1, in order, whose final model does not train on the validation
  batteries and differs from its first model in 7 to 14 settings that can be undone one by one. The choice is made from the recipes, before any error is seen.
- **Trainings:** as before, 10 seeds for the first model, the final model and each single change, 5 for each pair (`rerun.py`), then `behaviour.py`, `patterns.py`, `plan40.py` and `holds.py`
  unchanged.
- **A holds** if the largest product of the shifts meets the same bar at the 20% line: 75% of the important pairs on average, 60% in each model that has any, 80% of the reports right,
  and at least 10 points more than "largest effects alone first". If fewer than two of the models have a pair that large, the check says nothing.
- **C holds** if at least 95% of the verdicts that are 2 standard errors over batteries from the line hold on the other half, and at least 3 points more than as many
  verdicts picked by distance from the line.
- B is not tried again. The 10% line is reported too, and decides nothing.

Result (2026-12-26): **both leads fail on new models, and so does part of what was found above.**

- **Models:** HUST round 2 (12 settings, 66 pairs) and MIT round 2 (9 settings, 36 pairs), 760 trainings. No TJU round fits: rounds 2 and 3 train on the validation batteries, round 4
  differs in 5 settings only. Both models retrain to the error that was handed in. The choice followed the rule, but was made by a reader who had seen these models' reports before.
- **A fails.** At the 20% line the largest product of the shifts finds 59% (HUST 27%, MIT 92%; bar 75%) and 57% of its reports are right (bar 80%). "Largest effects alone first" finds 71%. HUST
  has a single pair that large, so its figure is about one pair. At 10% it is 68% against 78%.
- **C fails.** Of the verdicts at least 2 standard errors over batteries from the line, 83.2% hold on the other half (bar 95%), 7.4 points more than as many picked by distance from the line, and
  only 1.0 point more than as many picked by the error over seeds (82.2%). 16% of the verdicts are that clear. Of all verdicts 70.8% hold.
- **Combinations: there, but tied to the batteries they were measured on.** 28 of 102 pairs are clear on validation (luck alone: 0.2). On the unseen batteries only 13 of them are clear too, 7 of those
  the same way, and the rank correlation over all pairs is -0.05 (HUST -0.06, MIT 0.10). The largest, baseline with windows in MIT, goes from -54% to -17%. In the first three models 32 of 34
  went the same way. The statement above that combinations are real holds for the batteries measured. That they hold for other batteries is not shown in general.
- **Single changes too:** "matters or not" comes out the same on the unseen batteries for 12 of 21 changes, against 29 of 33 in the first three models. Of the 19 verdicts that were clear over
  seeds, 11 hold.

What is left over all five models: a verdict about which change mattered, measured on one set of validation batteries, turns on other batteries in 13 of 54 cases, and repeating
seeds does not show which. The error over batteries does not mark them reliably either. The tables are not in the repository.
