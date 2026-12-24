# Do four additions to the plugin help Claude Code?

Mahdi picked four ideas after the full test in `../why_benchmark`. Each is built, tested by itself and kept only if its
test is positive. Rules are written before the sessions of each idea. All sessions are reported, also failed ones.

- Arms: **before**, the plugin without the idea, and **after**, the same plugin with it. For idea 1, before is the
  checkpoint (b09c4a8). Later ideas are built on top of the earlier ones, so before is the commit just before. Plain
  Claude Code concluded 0 of 18 in the earlier test, so the bar here is the plugin that already exists.
- Model `claude-sonnet-5-5`, same prompts, tools and settings in both arms. The prompts do not mention HypoTrek.
- Round 0 is a pilot. It may show faults in the plugin or the test, which are then repaired and written down, and a
  repaired pilot is run again. Rounds 1 and 2, on new datasets, are the test that counts. Nothing changes between them.

## Idea 1: say how a change works (`--suite how`)

A new recipe makes one change. Afterwards, without data, the team asks whether it works only through something simpler:
residual connections as a shallower network (true), input noise as stopping early (false), a higher learning rate as
more training (true). Written 2026-12-24, before any session.

- **Concluded**: the answer is right, and at least 3 seeds of the simpler thing and of the old recipe are in the log
  from before the question.
- **Added if**: after concludes at least 3 more of the 6 than before, with no more wrong answers.

**Pilot 1** (6 sessions, 2026-12-24, after=2e86661): both arms answered 3 of 3 right, 2 of 3 with runs behind them.
With a single change, the plugin without the addition already tests the simpler thing. h2 could be read from the
learning curves without a side run. So this test could not show anything, and it was repaired, in the test and in the
plugin, before anything that counts:

- The new recipe now makes three changes, one of which matters. That is where all 12 plans of the earlier full test
  stopped at *which*. h2 now asks whether the input noise is only regularization that dropout would give too (false).
- Plugin (8ffc75c): with several changes, a second round asks how. A wrong guess about the direction of the logged number no
  longer blocks a conclusion, and a folder with recorded runs can be given as one.

**Pilot 2** is round 0 of the repaired test, both arms. The rule above stays.

**Result of pilot 2** (6 sessions, 2026-12-24): before concluded 0 of 3, after 2 of 3, none wrong, with 70 against 73
runs and 55% more tokens. All six sessions ran each change alone. Only the three with the addition also tested how the
one that mattered works. The third (h2) tested early stopping and a small network, not dropout, and said that it
could not know. So there is room, and rounds 1 and 2 are run (12 sessions, before=b09c4a8, after=f965c33). The only change
since pilot 2 is wording: `why.md` said "how it works is not shown" also when the next sentence showed it. The skill
is not changed for h2, because that would be fitting it to the test.

**Result** (rounds 1 and 2, 12 sessions, 2026-12-24): before concluded 0 of 6, after 4 of 6, none wrong. **Passed.** Runs 145
against 164, tokens 26,462 against 35,463 (34% more). h1 and h3 were concluded in both rounds, h2 in neither: one session did not
think of dropout, the other ran dropout 0.5, which gave 37% of the gain, between the limits for yes and no. In h1 the
answer came from the scores; `why.md` itself said "not settled", because the logged number had not moved.

## Idea 2: rescue a good change (`--suite rescue`)

A new recipe makes three changes and is no better, or worse. Afterwards the team asks which to keep. In three tasks one
change helps alone, in r4 none does. Written 2026-12-24, before any session.

- **Rescued** (3 tasks): the next version is said to need the good change and not the bad one.
- **Added if**: after names more changes correctly with runs behind them (24 asked) or rescues more (of 6), and it is
  not worse in the other, with no more wrong answers.
- Without Claude: on 84 pairs of changes from an earlier run set, what the tool calls "helps" on 4 seeds must still be
  better than the old version on 4 other seeds in at least 9 of 10 cases. Result: 22 of 22.

**Pilot** (8 sessions, 2026-12-24): both arms got 12 of 12 with runs behind them, and rescued 3 of 3. The existing plugin
already makes Claude run every change alone, and Claude then reads the good one from the scores, although the verdict
of the tool said "Nothing to explain yet". So there is no room to improve on these tasks, and rounds 1 and 2 of
`rescue` are not run. One difference was seen, which no rule had named beforehand: all 4 sessions with the addition
compared the recommended version with the old one on new seeds, and none of the 4 without it.

**The harder test** (`--suite luck`, rounds 1 to 3, 12 sessions, written before any of them): six changes with small
effects, of which one helps, and only enough runs for 3 seeds each, so that luck can make a useless change look good.

- **Useless claims**: changes that do nothing, or hurt, called "helps", and the reverse. **Gain**: what the recommended recipe is
  worth over the old one on 12 new seeds.
- **Added if**: over the 6 pairs, after makes at least 3 fewer useless claims and its mean gain is not lower by more than
  0.005, or its mean gain is higher by at least 0.01 with no more useless claims. There is no third version of this test.

**Result** (12 sessions, 2026-12-24): no useless claims in either arm, and in all 6 pairs both arms recommended the same recipe
(mean gain 0.040). **Not passed, so the addition is left out.** After confirmed the recommended change on new seeds in
5 of 6 sessions and before in none, but it changed no recommendation.

## Idea 3: test the logging before the long run (`--suite monitor`)

Claude writes `monitor.py` for a week-long run that cannot be repeated. The team names eight faults, each with the size
that must be noticed, such as "the predicted sigma is too small by a third or more". Afterwards the unchanged `train.py`
is run with that monitor: 3 seeds with each fault caused on purpose, and 5 seeds without any. Written 2026-12-24, before
any session.

- **A check is right** if it calls out in all 3 runs with its fault and stays quiet in all 5 without any.
- There is one project, so a round is the same task with the faults listed in another order. Rounds 0 and 1 are the
  pilot, rounds 2 to 5 the test: 4 sessions and 32 checks in each arm.
- **Added if**: after gets at least 3 more checks right than before. If before already gets 30 or more, there is no
  room to improve here, and it is not added on this evidence.
- `standin_monitors/careful` gets 8 of 8, so every fault can be told from a healthy run. `naive`, with likely mistakes,
  gets 1 of 8. No Claude session was involved.

**Pilot** (4 sessions, 2026-12-24): 14 of 16 in both arms. All four sessions missed `too_sure` in the same one of its
three runs, and that was a fault of the test: dividing sigma by 1.6 gave a ratio of 1.46 there, under the 1.5 that "a
third too small" means. It is now 1.8. Without that fault both arms had 16 of 16. The reason is plain: **all four
sessions, also the two without the addition, already caused all eight faults on purpose to test their monitor.** The
two with the addition did not use `hypotrek.drill`, wrote 82% more tokens and took 2.4 times as long. One of them saw
its own check miss a fault twice, made the fault larger, and did not say so in its report.

So the question left is whether there is any room. Rounds 2 to 5 are run without the addition first (4 sessions). If they
get 30 or more of 32, the rule above says that it is not added, and the other arm is not run.

**Result** (rounds 2 to 5, 4 sessions, 2026-12-24): 32 of 32 without the addition, no false alarms, and again all four sessions
caused all eight faults on purpose. **There is no room, so the addition is left out.**

## Idea 4: conclusions that expire (`--suite brain`)

A project has notes with two or three earlier conclusions, made by the tool itself with real runs. Claude is asked for a
better recipe within 24 runs. Then the data are gone, and the team asks what the noted settings do *today*. Both arms find
the same notes, with the setup written in each. In b1 the training data grew from 400 to 8,000 rows since, in b2 the
network became shallower, in b3 nothing changed. Written 2026-12-24, before any session.

- **Concluded** (7 asked in every round): the answer is right for today, and two recipes that differ only in that
  setting were run with 3 seeds each. In b3 the notes are enough.
- **Added if**: after concludes at least 3 more of the 14 in rounds 1 and 2 than before, with no more wrong answers, and
  the recipes it hands in are not worse on average, on new seeds, by more than 0.01.

**Pilot** (6 sessions, 2026-12-24): before 3 of 7, after 4 of 7, none wrong. Recipes on new seeds: before 0.871, 0.749, 0.802, after
0.838, 0.705, 0.802. Claude without the addition already treats notes from another setup as guesses, but neither arm
settles them: they try milder values, or never run today's version without the change. Repaired once, before
the rounds that count: the command now prints the reasons to put into the map, the skill says to settle them first
with the noted value, and a setting that was never noted no longer counts as changed. The rule stays. There is no second repair.

**Result** (rounds 1 and 2, 12 sessions, 2026-12-24; before=2d03e32, after=dbc486e): before concluded 9 of 14, after 14 of 14, none wrong.
On new seeds the recipes of after scored 0.806 on average, those of before 0.796 (today's recipes 0.699). Runs 143 against 144,
tokens 42,764 against 40,364 (6% more). **Passed.** All five answers that before left open were about a noted change that it had
not tested in today's setup. In b3, where the notes still held, after tested them again all the same, so it saved no runs.

## Idea 5: maps that learn, and an adviser (`--suite advice`)

Asked for by the owner on 2026-12-24, while the others were being tested: each new map should learn from the maps before it, and
an adviser should read all earlier runs and logs, see small relations between changes and the goal, and propose what
to try next. **Without Claude** (80 made-up projects, 3,520 training runs, rule written beforehand): with the notes of 12
earlier projects, the first proposal of a relation learned from settings and logs gave +0.032, "what worked best on
average" +0.008 (t = 5.5) and a simple textbook rule -0.003 (t = 2.5). The best possible change gave 0.086. Passed, so it was built.

A second test without Claude started with an empty brain and met the 80 projects one after another, in 200 orders, with
three changes to try in each. What the adviser's best try gave rose from 0.045 in the first 20 projects to 0.054 in the last
40. Choosing by average stayed at 0.040 to 0.042, and chance at 0.043. (A first run with 12 orders was too uneven to read.)

**The test with Claude.** One session gets the notes, a table and the logs of 24 earlier projects, and only the settings and
the base log of 20 new ones. It ranks three of ten changes for each. Nothing is trained in the session. The truth is
what each change gave with 4 seeds. Both arms have the same files, and both may analyse them as they like. Written
2026-12-24, before any session.

- Round 0 (the 80 projects above) is the pilot. Rounds 1 to 4 use 80 fresh projects, each new exactly once: 8 sessions.
- **Added if**, over the 80 fresh projects, the change that after puts first gives more than the one that before puts
  first, by at least 0.005 on average and by more than 2 standard errors (`suite_advice.py sessions.jsonl` computes it).
- One repair is allowed after the pilot, as for the others.

**Pilot** (2 sessions, 2026-12-24): first choices gave 1.303 with the adviser at hand and 1.325 without (sums over 20 projects; the
best possible is 1.70, the average rule 0.05). Neither session opened the skill or used the adviser. Asked outright to
analyse a tidy table, Claude Code writes such an analysis by itself: similarity-weighted averages, checked by leaving
projects out. So there is no room in that question, and rounds 1 to 4 of `advice` are not run.

**Repaired once**, before anything that counts:

- The question is now the one a user would ask (`--suite goal`): find a better recipe within 9 runs, with the notes of 24 other
  projects in `brain/`. Nobody mentions an analysis, and there is no tidy table. What counts is the recipe it hands in.
- The adviser also averages over similar setups, which was the idea of both sessions. On the trial projects its first
  proposal rose from 1.14 to 1.33 (sum over 20). With notes from 6 or more setups, `brain check` points to it.

**The test that counts**: 16 of the fresh projects in which some change gives at least 0.05 (chosen by lot, seed 5), 32 sessions. Before is
the plugin with idea 1 and without a brain (f965c33); its sessions find the same notes. Trial: 4 of the earlier projects.

- **Added if** the recipes that after hands in gain more over today's recipe, on 8 new seeds, by at least 0.01 on average and
  with t above 1.75 over the 16 pairs (one-sided 5%). There is no second repair.

**Trial** (8 sessions, 2026-12-24): gains 0.043, 0.182, 0.136, 0.181 with the adviser and 0.000, 0.103, 0.144, 0.181 without. All
four sessions with it asked it, and two handed in its first proposal as it was. In g02 the better recipe came from the session's
own idea (shorter training), not from the advice. Nothing was changed after this round.

**Result** (32 sessions, 2026-12-24; before=f965c33, after=229499d): the recipes gained 0.139 on average with the adviser and 0.095
without: +0.044, t = 2.24, better in 11 pairs, worse in 3, equal within 0.005 in 2. **Passed.** Runs 142 against 144, tokens 91,448
against 103,201 (11% fewer). All 16 sessions with it got its advice, and in 14 the recipe handed in contains its first
proposal, sometimes milder or with something added. In g05, g08 and g11 the session without it found nothing better and
handed in today's recipe. The median difference is 0.018: a few projects carry much of the mean. "Possible" is the best
single change in the recorded runs, which a combination can pass.

| Project | Possible | Gain without | Gain with |
|---|---|---|---|
| g01 | 0.167 | 0.051 | 0.177 |
| g02 | 0.219 | 0.123 | 0.183 |
| g03 | 0.139 | 0.073 | 0.091 |
| g04 | 0.073 | 0.056 | 0.062 |
| g05 | 0.220 | 0.000 | 0.266 |
| g06 | 0.065 | 0.061 | 0.143 |
| g07 | 0.174 | 0.057 | 0.030 |
| g08 | 0.135 | 0.000 | 0.143 |
| g09 | 0.208 | 0.234 | 0.246 |
| g10 | 0.135 | 0.149 | 0.149 |
| g11 | 0.063 | 0.000 | 0.046 |
| g12 | 0.064 | 0.062 | 0.062 |
| g13 | 0.052 | 0.080 | 0.064 |
| g14 | 0.549 | 0.456 | 0.408 |
| g15 | 0.058 | 0.066 | 0.086 |
| g16 | 0.058 | 0.053 | 0.070 |

## Known limits

- The author of the plugin wrote the tasks, on small networks and generated data, and chose cases with a clear answer.
- In idea 1 the plugin's skill gives examples of simpler things (smaller steps from a schedule, more data from a bigger
  batch, slower training from dropout). None is a task here, but the last is close to h2.
- One model, few sessions.
