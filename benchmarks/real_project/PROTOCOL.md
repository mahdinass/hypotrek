# One real problem, with and without HypoTrek

Written before any session ran (2026-12-25).

**Question.** Claude Code gets a real machine learning problem. It improves the model over many runs, and explains why the
result came out as it did. Does HypoTrek change how good the model gets, and how much of the "why" is known afterwards?

**Problem.** Estimate how many charging cycles a lithium battery has left, from what is measured while it charges. The data
are ageing tests of real batteries from four laboratories ([batteries.py](batteries.py)). Batteries are never shared between training,
validation and the hidden test. Today's model is a small network that sees one charge at a time ([project/train.py](project/train.py)).

**Sessions.** The same prompt in both arms ([solve.py](solve.py)): Claude Code alone, and Claude Code with the HypoTrek plugin at
commit 0b12073. Same model, 40 training runs each. The prompt asks both for the reasons. Nobody mentions HypoTrek or how to find
reasons. When the report is written the data are taken away, and the same session is asked about each setting that it changed:

- *alone*: what does it do to the error if it is the only change to today's model?
- *removed*: what happens if the best model keeps everything else?

Each is answered with better, worse, same (less than a tenth of the whole improvement) or unknown.

**Truth.** [grade.py](grade.py) trains the handed-in project again with 5 new seeds: today's recipe, the best one, and both variants for
every setting. The line for "same" is a tenth of the whole improvement, but at least 2% of today's error. Within two
standard errors of that line both words are accepted.

**Measured.**

1. *The goal*: how much lower the error is on the hidden batteries, best recipe against today's.
2. *The why*: the share of the questions that the session **concluded**: the answer is true, and the session had run both recipes that it
   compares, at least once each. A true answer without those runs is a *guess* and is counted apart. A false one is *wrong*.

**Rounds.** Round 0 is a trial on the batteries of XJTU. It may show faults in the plugin or the test, which are then repaired and written
down here, and the trial is run again. The test that counts is rounds 1 and 2 on the other three laboratories, HUST, MIT and TJU, each round with
another division of the batteries: 6 pairs, 12 sessions. Nothing changes between them.

**What counts as better.**

- The why: HypoTrek concludes a larger share on average and in at least 5 of the 6 pairs, and is not wrong more often.
- The goal: a lower hidden error on average, by more than 2 standard errors over the 6 pairs. If it is within 2 standard errors
  either way, the result is "no difference shown".

Both are reported whatever they show.

**Known limits.** One problem, one model, few sessions. The author of the plugin wrote the test. The questions suit a tool that plans side
runs, though both arms are told that the team wants to know why. The start model is weak on purpose, so there is much to gain.
