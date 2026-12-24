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

## Idea 2: rescue a good change (`--suite rescue`)

A new recipe makes three changes and is no better, or worse. Afterwards the team asks which to keep. In three tasks one
change helps alone, in r4 none does. Written 2026-12-24, before any session.

- **Rescued** (3 tasks): the next version is said to need the good change and not the bad one.
- **Added if**: after names more changes correctly with runs behind them (24 asked) or rescues more (of 6), and it is
  not worse in the other, with no more wrong answers.
- Without Claude: on 84 pairs of changes from an earlier run set, what the tool calls "helps" on 4 seeds must still be
  better than the old version on 4 other seeds in at least 9 of 10 cases. Result: 22 of 22.

## Known limits

- The author of the plugin wrote the tasks, on small networks and generated data, and chose cases with a clear answer.
- In idea 1 the plugin's skill gives examples of simpler things (smaller steps from a schedule, more data from a bigger
  batch, slower training from dropout). None is a task here, but the last is close to h2.
- One model, few sessions.
