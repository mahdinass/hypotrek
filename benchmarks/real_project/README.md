# One real problem, with and without HypoTrek

Claude Code (Sonnet 5.5) got a real problem: estimate how many charging cycles a battery has left, from open ageing tests of real batteries.
It had 40 training runs to improve today's model and explain the result. One arm had HypoTrek and the other did not. Afterwards
the data were taken away, and each session was asked what each of its changes did. Every answer was checked by training again on new
seeds, and every model was tested on batteries that no session had seen. The rules were written first: [PROTOCOL.md](PROTOCOL.md).

## Result: 24 sessions, 12 pairs

**HypoTrek helped Claude Code explain its result. It did not help it make a better model.**

| | Claude Code alone | With HypoTrek | By the rule |
|---|---|---|---|
| Answers about "why" that were true and backed by its own runs, per session | 0.6 | **3.1** | Passed, with nothing to spare: more in 9 of 12 pairs, and 9 were needed |
| Named the change that mattered most | 2 of 12 | **7 of 12** | |
| Wrong answers | 5 | 5 | |
| Lower error on unseen batteries | **29.7%** | 24.6% | No difference shown: 1.8 standard errors, and 2 were needed |
| Training runs used | 374 | 478 | |
| Output tokens | 218,349 | 249,276 | |

Claude Code alone had the better model in **11 of 12 pairs**. The rule looks at the average, which one pair (HUST 4) pulls up, so the fairest
reading is that HypoTrek costs a little in the model: 5 points on average, 6 in the median pair.

| Laboratory, round | Lower error, alone | Lower error, HypoTrek | Concluded, alone | Concluded, HypoTrek |
|---|---|---|---|---|
| HUST 1 | 28.7% | 8.1% | 2 of 14 | 0 of 12 |
| MIT 1 | 30.3% | 24.1% | 0 of 18 | 3 of 22 |
| TJU 1 | 36.0% | 29.9% | 0 of 22 | 6 of 26, 1 wrong |
| HUST 2 | 22.6% | 20.9% | 0 of 20 | 0 of 16 |
| MIT 2 | 37.0% | 29.5% | 0 of 16 | 3 of 20 |
| TJU 2 (*) | 41.4% | 34.4% | 0 of 24, 2 wrong | 1 of 10 |
| HUST 3 | 17.1% | 3.1% | 0 of 14 | 6 of 18, 1 wrong |
| MIT 3 | 24.9% | 20.7% | 3 of 18 | 2 of 16 |
| TJU 3 (*) | 19.8% | 8.5% | 0 of 16, 3 wrong | 1 of 6, 1 wrong |
| HUST 4 (*) | 16.0% | 35.9% | 1 of 16 | 3 of 14 |
| MIT 4 | 37.8% | 35.7% | 1 of 21 | 7 of 18 |
| TJU 4 | 44.4% | 44.0% | 0 of 10 | 5 of 16, 2 wrong |
| **Mean** | **29.7%** | **24.6%** | **0.6** | **3.1** |

(*) A session in this pair handed in a model that also trains on the validation batteries. That is allowed and does not touch the unseen ones, but
"better" and "worse" are judged on the validation error, so the truth about its changes is not reliable. **Without these three pairs**
HypoTrek concludes 3.6 against 0.7, more in 6 of 9 pairs, and names the main change in 6 of 9 against 2 of 9, but it also has
4 wrong answers against none. This second count was decided when half of the sessions were done.

## What was learned

- **Claude Code alone leaves the why open.** It said "unknown" to 166 of 209 questions. It improves the model by changing several things at once, and
  then cannot tell what each did.
- **Runs spent on explaining are not spent on improving.** With HypoTrek nearly all 40 runs were used, and the skill asks for the last third to take the best model apart. Alone,
  Claude Code used 31 on average, nearly all to search.
- **One seed is too little.** Four of HypoTrek's five wrong answers rested on a single seed.
- **The first version of the skill was harmful here.** It made the search too careful: in the trials Claude Code alone reached 32.4% against 17.5%. The skill now
  leaves the search free. That made the loss smaller and did not remove it.
- **The second brain was not tested.** Every session started without notes from the others.

## Limits

One problem, one model, and a test written by the author of HypoTrek. The skill was repaired twice on trials with the same kind of problem (12 sessions, all in
the protocol). With 12 pairs only a large difference in the model could be shown. The questions suit a tool that plans runs for
them. One session's tokens were recorded too low (1,911 instead of 17,092); the sum above is corrected.

## Repeat it

```bash
python benchmarks/real_project/batteries.py      # fetches the battery data, which are not in this repository
python benchmarks/real_project/solve.py OUT --model claude-sonnet-5-5 --labs HUST,MIT,TJU --rounds 1,2,3,4 --plugin b0a148f
python benchmarks/real_project/grade.py OUT
```

It needs a signed-in `claude`, PyTorch and pandas.
