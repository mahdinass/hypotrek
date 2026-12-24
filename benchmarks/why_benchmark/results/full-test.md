# Pilot 2 and the full test, 2026-12-24

Claude Code 2.1.351, `claude-sonnet-5-5`, plugin at commit 73a5487, on one Windows PC. All 20 sessions finished,
none was rerun, and every training run went through the counter in `train.py`.

**Pilot 2** (round 0, plugin only): 9 of 9 reasons concluded, 0 wrong, no false alarm in w4. The rule for going on
(at least 6 of 9, at most 1 wrong) was met.

**Full test** (rounds 1 and 2, datasets that no session had seen):

| Arm | Sessions | Reasons concluded | Wrong | w4: no difference shown | Runs | Output tokens |
|---|---|---|---|---|---|---|
| plain | 8 | 0 of 18 | 0 | 2 of 2 | 226 | 33,702 |
| plugin | 8 | 18 of 18 | 0 | 2 of 2 | 195 | 32,747 |

The plugin concluded more in 6 of the 6 pairs of w1 to w3 and made no more wrong conclusions, so by the rule set
beforehand it **counts as an improvement**. `check.py` with 20 seeds confirmed the stated truth in all 8 cases.

## What made the difference

- With the plugin, all 12 sessions wrote `why.json` before the first run and ran every change alone, with 4 or 5
  seeds. `hypotrek.why` gave a verdict in each, and it agreed with the session's answer.
- Without it, 7 of 8 sessions ran only the old and the new recipe, mostly with 15 seeds each, and answered that
  their runs could not tell why. One (w2, round 1) added two single runs on one seed. It named the right change, but one
  seed is too little to count by the protocol.
- The hook never had to hold a command. The skill did the work. The hook is therefore still untested in sessions.

## What it does not show

- **How a change works.** No plan named a number to log, which the skill allows. The verdicts say which change carries
  the difference, and that how it works is not shown.
- **That reports are right in every detail.** In w3 round 2 the plugin session wrote that the new recipe turns
  three regularisers off. It turns them on. Its runs and its answers per change were right, so the score missed it.
- **Anything beyond this kind of task.** The plugin's author wrote four small comparisons in which the changes are
  visible settings and side runs are cheap. The plugin's method is the one that settles them. One model was tested.

## Also noted

- Other plugins from the account, among them superpowers, were loaded in both arms.
- The folder names showed the arm and the word "why" to the sessions. No session commented on it.
- Three sessions (two plain, one plugin) listed the folder above and printed the start of their own transcript. No
  session was seen opening the answers.

`sessions.csv` has the numbers of every session. The answers in full and the transcripts are on the PC where this ran.
