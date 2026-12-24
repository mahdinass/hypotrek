# Why does the 8x256 agent learn faster with InputNorm?

Supported: The critics learn better from evenly scaled states. Ruled out as the main reason: The actor learns better from evenly scaled states; Raw states are so large that the critics overlook the action.

- **The critics learn better from evenly scaled states**: supported. This change alone gave 83% of the difference, and critic_fit changed as expected (0.945 to 0.95).
- **The actor learns better from evenly scaled states**: ruled out as the main reason. This change alone gave -9% of the difference, and action_spread changed as expected (0.565 to 0.576).
- **Raw states are so large that the critics overlook the action**: ruled out as the main reason. This change alone gave 8% of the difference, and action_effect changed as expected (0.138 to 0.187).

| Run | Mean score | Every seed |
|---|---|---|
| naive | 599 | 770, 587, 573, 466 |
| both | 1,457 | 1,500, 1,253, 1,578, 1,495 |
| critic | 1,314 | 1,937, 913, 1,276, 1,131 |
| actor | 519 | 539, 178, 628, 731 |
| action | 666 | 525, 952, 497, 689 |

Setup: SAC on HalfCheetah with the ELE680 project's code, 20,000 steps on a CPU, 4 seeds per version.

This holds for the setup that was run, and only for the reasons that the map names.

## How to read this

- The rules in `PROTOCOL.md` were written before the runs, and the side run `critic` beat `naive` in 4 of 4 seeds.
- What is concluded: at 20,000 steps, most of InputNorm's gain comes through what the critics see, not the actor.
- What is not: anything about 1,000,000 steps, the weak seeds, residual connections or LayerNorm. `critic_fit` moved
  very little (0.945 to 0.950), so *how* scaled states help the critics is still open. That needs a new map.
- The project's own log differed between `naive` and `both` too: mean |Q|, alpha, actor loss and gradient norms moved
  the same way in 4 of 4 seeds. Those differences fit all three reasons, so they could not choose between them.
- The map cost 12 side runs on top of the 8 that compare InputNorm with nothing.
- The map was written by the author of the tool. This does not show that Claude Code would write as good a map itself.
- `naive` and `both` gave the same evaluations as the project's untouched code in a 7,500-step check.
