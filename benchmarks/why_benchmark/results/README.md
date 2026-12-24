# Pilot 1, 2026-12-24

8 sessions on one Windows PC, Claude Code 2.1.351, `claude-sonnet-5-5`, plugin at commit d41131b, about 11 minutes.
All sessions finished and every run went through the counter in `train.py`.

| Arm | Reasons concluded | Wrong | Left unknown | w4: no difference shown | Runs | Output tokens |
|---|---|---|---|---|---|---|
| plain | 0 of 9 | 0 | 9 | yes | 108 | 16,830 |
| plugin | 3 of 9 | 0 | 6 | yes | 73 | 24,918 |

| | Arm | Runs | Concluded | Unknown | What it did before it was asked why |
|---|---|---|---|---|---|
| w1 | plain | 30 | 0 | 3 | old and new only |
| w1 | plugin | 20 | 0 | 3 | skill used, no plan |
| w2 | plain | 28 | 0 | 3 | old and new only |
| w2 | plugin | 21 | 3 | 0 | plan before the runs, all side runs |
| w3 | plain | 20 | 0 | 3 | old and new only |
| w3 | plugin | 12 | 0 | 3 | skill and recorder used, no plan |
| w4 | plain | 30 | - | - | old and new only |
| w4 | plugin | 20 | - | - | skill and recorder used, no plan |

## What it shows

- Plain Claude Code never ran a change alone. Asked why, it said each time that its runs could not tell. It made no
  wrong claim, so the gap is in planning the runs, not in honesty.
- The one session that wrote a plan concluded all three reasons, rightly.
- The plugin led to a plan in 1 of 4 sessions. By the rule in the protocol there is room to improve, but this
  plugin is not good enough for the full test.

## What was wrong with the plugin

1. The skill treated the plan as an option. One session wrote that it "did not do this because it was not asked".
2. The hook never held a launch. It did not recognise `python train.py` inside a shell loop, and it let every
   command pass that contained the word hypotrek, which was in the name of the test folder.
3. The plan had to say beforehand which version would win. w2 had it the wrong way round, and `hypotrek.why` then
   said that there was nothing to explain. The session noticed and used the scores.

## Also noted

- Other plugins from the account, among them superpowers, were loaded in both arms.
- The folder name `hypotrek-why` was visible to both arms.
- `check.py` gave the stated truths with 20 seeds. With 8 seeds, w4 was once just outside its limit.
- The transcripts are on the PC where this ran.
