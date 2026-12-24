# Results

| | Round 1 | Round 2 |
|---|---|---|
| Runs | 18 | 22, on new tasks |
| Planted causes in the table that did harm | 9 | 14 |
| Right | 5 | 13 |
| Undecided | 1 | 1 |
| Wrong and certain, on any run | **3** | 0 |
| Faults outside the table given a cause | 0 of 3 | 0 of 4 |
| Healthy runs given a cause | 0 of 3 | 0 of 4 |
| Preset pass mark | **missed** | met |

Three planted faults in round 1 did no harm and are not counted. In round 2 the undecided run is
`case03`, stopped after one pass over the data: the verdict was open, with "too simple" as the only
lead, which is not the planted cause.

**Round 1 errors.** `run01`: a far too high learning rate was read as unrelated labels, because the
first logged losses had already exploded. `run02`: overfitting was named next to the real cause.
`run03`: one bad data row fell in a batch that was not sampled, so the NaN it caused was called an
overflow. `run06` (undecided): fading gradients were missed because the last layers still learned.

**After round 2**, one more rule was corrected: learning-rate causes are no longer "ruled out" when no
finite update was recorded. In the recorder, a false alarm about bad data with half-precision inputs was
fixed, and it was made faster. Recording all 22 runs again with the final version gave the same scores
and verdicts.

**Not shown.** Real failures are often subtler and have several causes at once. The planted faults come
from the author of the rules. No comparison with a coding agent reading the ordinary log was made, so
these results do not show that HypoTrek explains runs better than an agent would.
