# One real problem, with and without HypoTrek

Written before any session ran (2026-12-25).

**Question.** Claude Code gets a real machine learning problem. It improves the model over many runs, and explains why the
result came out as it did. Does HypoTrek change how good the model gets, and how much of the "why" is known afterwards?

**Problem.** Estimate how many charging cycles a lithium battery has left, from what is measured while it charges. The data
are ageing tests of real batteries from four laboratories ([batteries.py](batteries.py)). Batteries are never shared between training,
validation and the hidden test. Today's model is a small network that sees one charge at a time ([project/train.py](project/train.py)).

**Sessions.** The same prompt in both arms ([solve.py](solve.py)): Claude Code alone, and Claude Code with the HypoTrek plugin at
the commit named
under Rounds. Same model, 40 training runs each. The prompt asks both for the reasons. Nobody mentions HypoTrek or how to find
reasons. When the report is written the data are taken away. The same session then divides the settings that it changed into the
changes it would tell the team about, and says of each:

- *alone*: what does it do to the error if it is the only change to today's model?
- *removed*: what happens if the best model keeps everything else?

It also names the change that the improvement owes most to. Each question is answered with better, worse, same (less than a tenth of the whole improvement) or unknown.

**Truth.** [grade.py](grade.py) trains the handed-in project again with 5 new seeds: today's recipe, the best one, and both variants for
every change. The line for "same" is a tenth of the whole improvement, but at least 2% of today's error. Within two
standard errors of that line both words are accepted.

**Measured.**

1. *The goal*: how much lower the error is on the hidden batteries, best recipe against today's.
2. *The why*: how many of these questions the session **concluded**: the answer is true, and the session had run both recipes that it
   compares, at least once each. A true answer without those runs is a *guess* and is counted apart. A false one is *wrong*. The number is counted, not the share, so that nobody gains from putting
   everything in one change; a change that holds every setting counts for nothing.

**Rounds.** Round 0 is a trial on the batteries of XJTU. It may show faults in the plugin or the test, which are then repaired and written
down here, and the trial is run again. The test that counts is rounds 1 to 4 on the other three laboratories, HUST, MIT and TJU, each round with
another division of the batteries: 12 pairs, 24 sessions, with the plugin at b0a148f. Nothing changes between them.

**Trial 1** (2 sessions, 2026-12-25, plugin 0b12073, suite 190cf0d, XJTU round 0).

| | Claude alone | With HypoTrek |
|---|---|---|
| Error on validation, 5 new seeds | 44.3 to 33.9 | 44.3 to 36.4 |
| Error on hidden batteries | 84.6 to 76.2 | 84.6 to 86.1 |
| Questions concluded | 0 of 12 | 0 of 14 |

Claude alone made the better model. The question of why measured nothing, and three faults of the test were repaired:

- It asked about single settings, but both sessions had changed settings in groups, and all answers were "unknown", also those that HypoTrek had
  runs for. Now each session divides the settings itself. This can favour HypoTrek, which plans such runs; that is why the number counts and
  not the share.
- Hidden batteries were cut off at a random point of their life, validation batteries were not, so the two measured different things (84.6
  against 44.3 for the same model). Now both are cut off, and the prompt says so.
- A session could see the folder names of the other one. Now each works in its own temporary folder with a neutral name.

The plugin was repaired too. The session with HypoTrek stopped its search after 14 runs and spent 25 on proving why, since the skill
only knew how to compare versions that are known beforehand. It now has a part on improving a model, in which the runs of the search
answer the why as well: change one thing at a time in the best version so far, try failed ideas again, take every change out of the best
version at the end, and leave out what is not missed.

**Trial 2**: XJTU rounds 0 and 3, both arms, 4 sessions, with these repairs. It decides nothing about the result.

**Result of trial 2** (4 sessions, 2026-12-25, plugin a987352, suite a76313d). Lower error on hidden batteries / questions concluded:

| | Claude alone | With HypoTrek |
|---|---|---|
| Round 0 | 10.7%, 1 of 14 | 10.1%, 4 of 8, 1 wrong |
| Round 3 | 54.1%, 1 of 16 | 24.8%, 4 of 6 |

More was known about why, but Claude alone again made the better model. Changing one thing at a time held the search back: in round 3
the session tried smoothing only alone, where it hurts, while Claude alone found that it helps on top of three other changes. Claude alone
also left 9 to 11 of its 40 runs unused. So the plugin was repaired again: the search is left free, and the last third of the runs takes the best version
apart. The suite is unchanged.

**Trial 3**: XJTU rounds 4, 5 and 6, both arms, 6 sessions. It decides nothing about the result.

**Result of trial 3** (6 sessions, 2026-12-25, plugin b0a148f, suite 3c0c074):

| | Claude alone | With HypoTrek |
|---|---|---|
| Round 4 | 5.2%, 1 of 12 | -2.9%, 4 of 4 |
| Round 5 | 9.7%, 1 of 8 | 11.0%, 5 of 10 |
| Round 6 | -7.9%, 0 of 18 | 14.8%, 6 of 12 |
| Main change named rightly | 1 of 3 | 3 of 3 |

No answer was wrong. In round 4 the best recipe left out 11 settings that it had not changed, and the suite counted each as a change (2 of 26
instead of 4 of 4). A setting that is left out now counts as unchanged, in both arms. The plugin stays as it was in this trial.

Changed before the test that counts: it gets four rounds, so 12 pairs and 24 sessions, because the gain differs much between divisions
of the batteries. The skill was repaired on this same kind of problem, which is an advantage that other laboratories do not take away.

**What counts as better.**

- The why: HypoTrek concludes more on average and in at least 9 of the 12 pairs, and is not wrong more often.
- The goal: a lower hidden error on average, by more than 2 standard errors over the 12 pairs. If it is within 2 standard errors
  either way, the result is "no difference shown".

Both are reported whatever they show.

**Result of the test that counts** (24 sessions, 2026-12-25, plugin b0a148f, suite 3cc0deb). The why: passed, 3.1 against 0.6 concluded on average, more in 9
of 12 pairs, 5 wrong in both arms. The goal: no difference shown, 24.6% against 29.7% lower hidden error, 1.8 standard errors, with Claude alone
ahead in 11 of 12 pairs. Everything is in [README.md](README.md).

Decided after 12 sessions: some models also train on the validation batteries, which the prompt does not forbid, so the truth about their changes is
unreliable. The rule still counts every pair, and the why is also shown without those pairs.

**Known limits.** One problem, one model, few sessions. The author of the plugin wrote the test. The questions suit a tool that plans side
runs, though both arms are told that the team wants to know why. The start model is weak on purpose, so there is much to gain.

## Starting from earlier projects

Written on 2026-12-25, before any of its sessions. The test above showed that HypoTrek does not lead to better models when every session starts
from nothing. Here new sessions start from what the 24 sessions of that test left behind, and still have all 40 runs.

**Arms.** All get the same problem, prompt and limits.

- `fresh`: Claude Code alone, with no memory, as before.
- `notes`: Claude Code alone, with `earlier/`: what each earlier session handed in (report, code, recipes, log), under neutral names. This is what
  a tidy team would have without any tool.
- `hypotrek`: the same `earlier/`, the plugin, and `brain/EXPERIENCE.md`, the page that `hypotrek.experience` writes about it.

The notes arm is the one that matters for HypoTrek. If memory helps and `hypotrek` does not beat `notes`, a folder of old projects is enough.

**What the memory may know.** Only sessions on batteries of the *other* laboratories. The page also uses how each project did when trained on
the validation batteries of those other laboratories (`carry.jsonl`). HypoTrek paid for that with extra trainings that the notes arm did not have,
which is part of what it offers and is not free. Nothing measured on today's laboratory or on hidden batteries is in it. `memory.py` makes it.

Half of the earlier projects were made with HypoTrek, and nine of their reports or programs named it or its plan file. A check before the first session
found this. The names are replaced and recorder files left out, the same for both arms. What those projects found out, such as their
runs without one change, stays in the notes, so the notes arm also profits from HypoTrek's earlier work. That makes question 2 stricter.

**Trial**: XJTU round 7, three arms, 3 sessions, memory from HUST, MIT and TJU. It decides nothing. Faults found are repaired in the open, then
the plugin, memory and suite are frozen.

**Result of the trial** (3 sessions, 2026-12-25, plugin and suite 89a02cb). Gain over 9 divisions, and on the own one: fresh 26.2% (11.8%), notes 3.7%
(-81.2%), hypotrek 21.1% (-15.6%). HypoTrek had by far the best validation error, 54.5% lower, and it did not hold. It had picked its
starting project by one validation score, and then followed the noise of 14 validation batteries for 34 runs. One of the three
projects on the page, trained as it was, gave 29.5%.

**What changed after it.** `blend.py` compared 21 ways to use experience on the 12 divisions of the earlier test (rounds 1 to 4), without Claude.
Claude alone had 28.8% there. Picking the best of the page's three by validation error gave 23.9%, their average 29.9%, their average
trained on the validation batteries too 33.8%, and that average with the session's own model 34.6% to 35.3%. So the skill now says: average the
page's three, search for a model that adds to the average, and train on all labelled data at the end. These numbers chose the method, so
they are flattering and prove nothing.

**Trial 2**: XJTU rounds 7 and 8, only `hypotrek`, 2 sessions, to see that the new instructions can be followed within the limits.

**Result of trial 2** (2 sessions, 2026-12-25, plugin 2beb8e4, suite 5eaf7e5). 29.8% and 28.7% over 9 divisions. Both sessions could follow the steps
within the limits, but both dropped earlier projects from the average because of a validation score, and the untouched average did better
(34.3% and 35.4%). So `hypotrek.experience --into` now puts the average into the project itself.

**The memory as a graph** (asked for by the project's owner, written before it was run on the real logs). `graph_test.py` hides one laboratory at a time and asks the
memory of the others about every single change that was tried there. It is added only if the graph that also knows the project's first 10 runs beats
the table of today's page on the later versions by more than 2 standard errors over the projects, both in the order of the changes and in the gain of
the one it puts first. Which settings mean the same is written down from the code alone, before any answer is seen, and used for the table too.

**Result of the graph** (suite c9803dd, 20 projects, 493 versions): not passed, so it is not a part of HypoTrek. On the later versions the graph with the project's own runs was
no better than the table in the order of the changes (+0.043, standard error 0.095), and no better in the change that it puts first (-0.023, standard
error 0.014). Without merged names it passed on the order (+0.233, standard error 0.095) and not on the choice (-0.001). There is little to win: a perfect answer would gain
0.059 over an average change, and the table has 0.023. More than half of the true effects are within luck, and versions that show how two changes
work together are rare.

**Decided before the test that counts.** Averaging 5 or 8 earlier projects was not better than 3, and one project that predicts billions of
cycles for some batteries ruined every average that it was part of. So three projects are inherited, and their predictions are combined by the
median. On the 12 earlier divisions the median gave 30.9% against 29.9% for the mean, and 34.3% against 33.8% with all data.

**Trial 3**: XJTU round 8, only `hypotrek`, 1 session, to see that the inherited projects work inside a session.

**Result of trial 3** (1 session, 2026-12-25, suite and plugin a8fa2ea). Two faults, found before the test that counts. The command put other projects into the project than the page
names, among them some that train on validation batteries, because it did not know what the page knew. And the session deleted them unused: it
believed that each of them would cost a run. Repaired: the page keeps what it knows in `brain/EXPERIENCE.json`, and the skill, the page and the command say that
all of them together cost one run.

**Trial 4**: XJTU round 8 again, only `hypotrek`, 1 session, with the same purpose.

**The test that counts**: HUST, MIT and TJU, rounds 5 and 6, three arms, 18 sessions. The laboratories are the ones that `blend.py` used, the divisions
are new.

**Main measure** (`wide.py`). One division has few hidden batteries, and a few long-lived ones decide its result. So each handed-in project is trained
on its own division and on 8 new divisions of its laboratory, the same for every arm. Its gain is how much lower its hidden error is than that of
today's model, averaged over the 9 divisions. A gain below -100%, or a model that cannot be trained, counts as -100%.

**What counts as better.** One arm beats another if its gain is higher on average by more than 2 standard errors over the 6 pairs. Otherwise the
result is "no difference shown".

1. `hypotrek` against `fresh`: does starting from experience with HypoTrek give better models than plain Claude?
2. `hypotrek` against `notes`: does HypoTrek add anything to a folder of old projects?
3. `notes` against `fresh`: does memory help by itself?

HypoTrek is said to help make better models only if it passes both 1 and 2. Also shown, without a rule: the gain on the own division
alone, and the why, from `grade.py`. Averaging and training on all data are known tricks that need no HypoTrek, only somebody who says when to use
them and what to average. So `blend.py --own` also shows what `fresh` and `notes` would have reached if their models had been trained on all data,
and averaged with the page's three. The why is graded without the setting `all_data`, because its error on validation batteries means nothing; that
step itself is not asked about. Trainings inside `earlier/` get around the limit. They are counted (`runs_outside`) and reported.

**Known limits.** Six pairs can only show a large difference. In the new divisions, some hidden batteries were seen by the session as training or validation
batteries when it chose its settings, equally in every arm, so only the own division is fully unseen. The earlier projects solve the same kind of
problem with the same start model, which is the best case for a memory. One problem, one model, and the author of the plugin wrote the test.

### Result of the memory test

Trial 4 met every condition. The 18 sessions ran on 2026-12-25 with plugin and suite c92866a. Lower hidden error than today's model:

| | All 9 divisions | Own division |
|---|---|---|
| fresh | 28.5% | 27.1% |
| notes | 27.8% | 26.8% |
| hypotrek | 35.9% | 28.9% |

1. `hypotrek` against `fresh`: +7.4 points, standard error 2.2, better in 6 of 6. Passed.
2. `hypotrek` against `notes`: +8.1 points, standard error 2.6, better in 5 of 6. Passed.
3. `notes` against `fresh`: -0.7 points, standard error 2.2. No difference shown.

On the own division alone the lead over `fresh` is 1.8 points, standard error 3.4. The why was not better: 1.3 concluded on average, against 2.0 (`fresh`) and 0.8 (`notes`);
the main change was right in 3, 1 and 0 of 6. The hypotrek arm used 237 runs, `fresh` 179 and `notes` 189.

**What the rule did not see** (`tricks.py`, decided on after the result was known). Five of the six hypotrek models were also trained on the validation batteries, as the skill
says, one notes model and no fresh one. So the rule was passed, but not by the memory alone:

| All with all data, except where it says so | All 9 divisions | Own division |
|---|---|---|
| hypotrek without all data | 31.8% | 30.1% |
| fresh | 34.2% | 32.0% |
| fresh + its own next three recipes | 34.4% | 32.2% |
| fresh + three earlier projects by chance | 35.6% | 32.5% |
| the page's three, no session | 35.8% | 28.2% |
| hypotrek, as handed in | 35.9% | 28.9% |
| fresh + the page's three | 38.3% | 32.4% |

Against `fresh` with all data the lead of `hypotrek` is 1.7 points, standard error 2.2: no difference shown. Adding the page's three to a fresh model gives 4.1 points
(standard error 1.5), and they beat three by chance by 2.7, or by 1.6 without one earlier project that breaks down. The two rounds of a laboratory share the page's
three and the new divisions, so all these standard errors are too small. It should not be said that HypoTrek's memory leads to better models before
a new test, with a rule that keeps the two apart, has shown it.
