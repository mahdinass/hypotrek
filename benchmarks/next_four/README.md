# Five additions, tested one by one

After the [full test](../why_benchmark/results/full-test.md) five additions to the reason map were built. Each was compared with
the plugin without it, in new Claude Code sessions (Claude Sonnet 5.5), and added only if it met a rule that was
written down first. All rules, trial rounds, repairs and results are in [PROTOCOL.md](PROTOCOL.md). Every session is in
[results](results/README.md), one line each.

| Addition | Asked | Without | With | Decision |
|---|---|---|---|---|
| **1. How does a change work?** Side runs that test simpler explanations | Can it be concluded? 12 sessions | 0 of 6 | 4 of 6 | **Added** |
| 2. Rescue a good change from a version that did no better | Which changes to keep? 8 + 12 sessions | the same recipe | in every pair | Left out |
| 3. Test the logging on planted faults before the long run | Does the monitoring catch 8 faults? 4 + 4 sessions | 32 of 32 | not run | Left out |
| **4. Conclusions that expire**, the start of a second brain | What do old conclusions say today? 12 sessions | 9 of 14 | 14 of 14 | **Added** |
| **5. An adviser** that learns from the notes of many projects what to try next | How much better is the model after 9 runs? 32 sessions | +0.095 | +0.139 | **Added** |

In additions 1 and 4 no answer was wrong, with or without the addition: what was unproven, the session called unknown.
Addition 5 is measured on validation scores (accuracy or R²) over new seeds, t = 2.24 over 16 projects, better in 11 and worse in 3.

## What was learned

- **Claude Code needed help with planning runs, not with reading results.** Where it had the numbers it drew the right
  conclusion with or without the addition. The additions that helped made it run something that it would not have run.
- **It already distrusts its own monitoring.** Asked to write checks for a training script, it caused every fault on purpose to
  see whether the check caught it, in all 8 sessions, without being told.
- **Small tests are easily too easy.** In the first trial round of four of the five, both arms did equally well, and the test
  had to be made harder or the question changed. Those rounds are reported, and never counted.

- **An adviser helps when nobody asks for an analysis.** Told outright to analyse a tidy table of earlier results, Claude Code wrote
  an equally good analysis itself. Told only to make the model better, with the same knowledge lying in 240 notes, it
  searched them in its own way and chose less well.
- **The notes get more useful as they grow, but an average of them does not.** In a simulation without Claude that started from
  an empty brain, the adviser's best try rose from 0.045 in the first 20 projects to 0.054 in the last 40, while "what worked
  best on average" stayed at 0.040 to 0.042, no better than chance.

## Cost

| Rounds that counted | Training runs | Output tokens |
|---|---|---|
| Addition 1 | 164 against 145 | 35,463 against 26,462 |
| Addition 4 | 143 against 144 | 42,764 against 40,364 |
| Addition 5 | 142 against 144 | 91,448 against 103,201 |

## Limits

The author of the plugin wrote the tests: small networks, mostly generated data, and cases chosen to have a clear answer. One
model was used, with few sessions. Addition 1 answers only what is in the map: in the case it missed, the team later
asked about a simpler explanation (dropout) that one session had not thought of, and that the other had tested with a result in
between. Addition 4 did not save runs where the old conclusions still held. Addition 5 had 24 earlier projects that
all tried the same ten changes on similar small networks, which is tidier than a real history. The projects were chosen to have room to
improve, the median difference (0.018) is smaller than the mean (0.044), and with few notes the advice is weak.

## Repeat it

The sessions need a signed-in `claude` and use your plan. Training needs PyTorch, and `goal` scikit-learn.

```bash
python benchmarks/next_four/truth.py how                    # measure the true answers again
python benchmarks/next_four/compare.py OUT --suite how --model claude-sonnet-5-5 \
    --arms before=b09c4a8,after=f965c33 --rounds 1,2
```

The compared versions are commits: PROTOCOL.md names them. f965c33 is on the branch `idea-1` and 2d03e32 on `before-4`.
