# Five additions, tested one by one

After the [full test](../why_benchmark/results/full-test.md) five additions to the reason map were built. Each was compared with
the plugin without it, in new Claude Code sessions (Claude Sonnet 5.5), and added only if it met a rule that was
written down first. All rules, trial rounds and repairs are in [PROTOCOL.md](PROTOCOL.md), every session in [results](results).

| Addition | Asked | Without | With | Decision |
|---|---|---|---|---|
| **1. How does a change work?** Side runs that test simpler explanations | Can it be concluded? 12 sessions | 0 of 6 | 4 of 6 | **Added** |
| 2. Rescue a good change from a version that did no better | Which changes to keep? 8 + 12 sessions | the same recipe | in every pair | Left out |
| 3. Test the logging on planted faults before the long run | Does the monitoring catch 8 faults? 4 + 4 sessions | 32 of 32 | not run | Left out |
| **4. Conclusions that expire**, the start of a second brain | What do old conclusions say today? 12 sessions | 9 of 14 | 14 of 14 | **Added** |
| 5. An adviser that learns from all notes what to try next | IDEA5 | IDEA5 | IDEA5 | IDEA5 |

No answer that a session gave was wrong in any of these rounds. What was unproven, it called unknown.

## What was learned

- **Claude Code needed help with planning runs, not with reading results.** Where it had the numbers it drew the right
  conclusion with or without the addition. The additions that helped made it run something that it would not have run.
- **It already distrusts its own monitoring.** Asked to write checks for a training script, it caused every fault on purpose to
  see whether the check caught it, in all 8 sessions, without being told.
- **Small tests are easily too easy.** In the first trial round of three of the five, both arms did equally well, and the test
  had to be made harder or the question changed. Those rounds are reported, and never counted.

## Cost

| Rounds that counted | Training runs | Output tokens |
|---|---|---|
| Addition 1 | 164 against 145 | 35,463 against 26,462 |
| Addition 4 | 143 against 144 | 42,764 against 40,364 |

## Limits

The author of the plugin wrote the tests: small networks, mostly generated data, and cases chosen to have a clear answer. One
model was used, with few sessions. Addition 1 answers only what is in the map: in the case it missed, the team later
asked about a simpler explanation (dropout) that one session had not thought of, and that the other had tested with a result in
between. Addition 4 did not save runs where the old conclusions still held.

## Repeat it

The sessions need a signed-in `claude` and use your plan. Training needs PyTorch, and `goal` scikit-learn.

```bash
python benchmarks/next_four/truth.py how                    # measure the true answers again
python benchmarks/next_four/compare.py OUT --suite how --model claude-sonnet-5-5 \
    --arms before=b09c4a8,after=f965c33 --rounds 1,2
```
