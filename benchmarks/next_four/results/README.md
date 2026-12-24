# Every session of the five additions

One line of JSON per Claude Code session, 112 in all, as [`compare.py`](../compare.py) wrote it: which project, with
(`after`) or without (`before`) the addition, what the session answered and how it was graded, training runs and
output tokens. The rules and what each round led to are in [PROTOCOL.md](../PROTOCOL.md). Only the rounds that counted are in the
summary; the trial rounds are here so that nothing is left out.

| File | Addition | Sessions | Round |
|---|---|---|---|
| `one.jsonl` | 1. How a change works | 6 | trial 1 |
| `one-b.jsonl` | 1 | 6 | trial 2, after the test was repaired |
| `one-c.jsonl` | 1 | 12 | **counted** |
| `two.jsonl` | 2. Rescue a good change | 8 | trial |
| `two-b.jsonl` | 2 | 12 | harder test |
| `three.jsonl` | 3. Test the logging first | 4 | trial |
| `three-b.jsonl` | 3 | 4 | without the addition only: 32 of 32, so there was nothing to improve |
| `four.jsonl` | 4. Conclusions that expire | 6 | trial |
| `four-b.jsonl` | 4 | 12 | **counted** |
| `five.jsonl` | 5. The adviser, asked for an analysis | 2 | trial |
| `five-b.jsonl` | 5. The adviser, asked for a better model | 8 | trial |
| `five-c.jsonl` | 5 | 32 | **counted** |

`"problem": "no usable answer: FileNotFoundError"` is expected in files three and five-b/five-c. Those sessions hand in a
script or a recipe instead of `answer.json`, and that is what is graded.

Count the adviser's result again:

```bash
python benchmarks/next_four/suite_goal.py benchmarks/next_four/results/five-c.jsonl
```
