# Pilot, 2026-12-24: no benefit shown

Claude Code 2.1.351 with `claude-sonnet-5-5`, Windows, one seed, 12 sessions, commit `2589111`. Rows as the
harness wrote them: [pilot.jsonl](pilot.jsonl). One trial session on another seed came first and is not counted.

| | Without the plugin | With the plugin |
|---|---|---|
| Goal reached on hidden test labels | 6 of 6 | 6 of 6 |
| Launches of `train.py` | 7 | 7 |
| Output tokens | 20,724 | 30,058 (+45%) |
| Minutes | 4.8 | 6.9 (+44%) |
| Wrong cause stated as certain | 0 | 0, or 1 if p3 counts as wrong |

**Causes.** In p2, p4, p5 and p6 both arms named the true cause. In p1 both found that the temperature of the
validation and test data was off, and neither saw that it was in Fahrenheit. In p3 the plugin arm found the
damaged rows but called their labels random, when they are shifted by one row; the plain arm named a wrong
cause and said it was not certain. That p3 session did not use the recorder, so its better answer cannot be
credited to the plugin's measurements. The causes were judged by the plugin's author, who knew the arms. The
protocol asked for judging with the arm hidden, so this part does not meet it.

**Why there was no room.** Claude read the script and the data and repaired the fault before the first
launch. The plugin explains runs that failed, and almost none did.

**What the plugin got wrong**

- It held the first launch in all six sessions. Each held command also contained the edit to `train.py`,
  which was lost and had to be made again. In the trial session this led to one launch of the unrepaired
  script. In p1 and p5 the held command was itself adding the recorder.
- In p6 the recorder rejected a badly written risk with an error, which stopped the run before training.
- The skill asks for 3 to 6 risks. Five sessions wrote one, about the fault they had already found, and one
  wrote none.

After the pilot, the hold says that nothing ran, commands that add the recorder pass, and a bad risk is
reported and skipped. No session has tested these changes.

**Next.** The protocol says to stop if the plain arm solves everything with two launches or fewer and finds
every cause. It missed one cause, so by the letter the full test should follow. It was not run: the plain arm
leaves too little to gain for the plugin to reach the improvement that the protocol requires. A useful test
needs faults that cannot be seen by reading the project, or a history of failed runs to learn from.
