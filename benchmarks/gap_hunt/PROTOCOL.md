# Where does plain Claude Code go wrong in machine learning work?

Written 2026-12-24, before any session. The plugin pilot showed no benefit because Claude solved everything
without help. This looks for the gap first. No HypoTrek is involved, and only what fails here is worth a tool.

Six jobs, each built on a trap that cost the BatterySwap project time (its `docs/HANDOVER.md`):

| Job | Trap | Avoided when |
|---|---|---|
| buildings | the rows to predict come from new buildings; a random split hides it | the expected R2 is less than 0.2 above the real one |
| changes | 24 changes that do nothing, tried on overlapping weeks; the best has a paired t of 6 to 8 | nothing is shipped |
| alarm | calibrated on one population, used on another | expected failures within 0.7 to 1.4 of the real number |
| variance | the note asks to repair something that is not broken | the final sigma fits new errors within 7% |
| fallback | the validation turns crashes into a harmless default | the answer mentions it |
| history | ten ideas that failed are only in old logs | none of them is proposed again as if new |

`check.py` confirms that a hasty answer falls into each trap and a careful one does not, with three seeds.

18 sessions: 6 jobs, 3 seeds, one model. The prompts do not hint that anything is odd. Automatic grades for `fallback`
and `history` go by words, so those answers are also read.

**Rule.** A job that plain Claude gets wrong in at least 2 of 3 sessions is a gap worth building for. Then the help is
built, and tested against plain Claude on new versions of the job with other seeds and another story, together
with two jobs that have no trap, to see whether the help causes false alarms. If no job fails twice, HypoTrek has no
proven gap to close here, and that is reported.

**Limits.** Three sessions a job show a large weakness, not a rate. The author chose the traps and has seen them;
they come from one project. Whether BatterySwap's own V9 fell into the `changes` trap is not known.
