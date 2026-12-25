# Benchmarks

Recorded evaluations of HypoTrek with real agents and real hardware. Each folder holds its
protocol, the harness that ran it, and the results, including negative findings. These are
historical records: protocols and results are not edited after the fact (corrections are added as
errata), and rerunning them needs signed-in agent CLIs and, for the GPU check, a rented GPU. None
of this runs in CI.

The agent and collaboration benchmarks and the GPU validation were run against the lab of that time. To rerun
one, check out the tag of its version (`v0.2.0` or `v0.3.0`): the lab has since moved, and the agent teams are removed.

| Benchmark | Version | What it asks | Result | Files |
|---|---|---|---|---|
| **Why benchmark** | unreleased | Can Claude Code say why a result came out as it did, with and without the plugin? | **Improvement by the rule set beforehand**: 18 of 18 reasons concluded with the plugin, 0 of 18 without, none wrong, similar cost. Small comparisons written by the plugin's author, one model. A first pilot gave 3 of 9 against 0 of 9 and led to changes | [full test](why_benchmark/results/full-test.md), [first pilot](why_benchmark/results/README.md), [protocol](why_benchmark/PROTOCOL.md) |
| **One real problem** | unreleased | Real battery data, 40 runs: does the plugin give a better model, and more knowledge of why? 12 pairs of sessions | **Why: yes**, 3.1 against 0.6 questions concluded per session, main change named in 7 of 12 against 2 of 12. **Better model: no**, 24.6% against 29.7% lower error on unseen batteries; Claude Code alone was ahead in 11 of 12 pairs | [results](real_project/README.md), [protocol](real_project/PROTOCOL.md) |
| **Five additions** | unreleased | Which additions to the reason map make Claude Code better? Each against the plugin without it, by a rule set beforehand | **How a change works**: 4 of 6 concluded against 0 of 6, added. **Conclusions that expire**: 14 of 14 against 9 of 14, added. Rescuing a good change and testing the logging showed no benefit and were left out. **An adviser that learns from the notes of many projects**: models improved by 0.139 against 0.095 in 9 runs (16 projects, t = 2.24), added. | [results](next_four/README.md), [protocol](next_four/PROTOCOL.md) |
| Reason map on a real project | unreleased | Why did input normalization help a deep SAC agent? 20 short runs | Its critics carry 83% of the gain; two other reasons ruled out | [results](why_rl/README.md), [protocol](why_rl/PROTOCOL.md) |
| Agent benchmark | 0.2.0 | Does one agent do better research with HypoTrek than with an ordinary Python environment? 36 sessions, Claude Code and Codex, 3 tasks × 3 seeds | No detectable difference in external regret (pooled −0.17, 95% CI [−0.84, 0.43]); about 2× output tokens for Claude Code | [README](agent_benchmark/README.md), [protocol](agent_benchmark/PROTOCOL.md), [results](agent_benchmark/results/summary.md) |
| GPU validation | 0.2.0 | Does PyTorch training work end to end on a GPU, reproducibly? | Passed on one NVIDIA RTX 2000 Ada after one bug was found and fixed; about $0.04 spent | [results](gpu_validation/RESULTS.md) |
| Collaboration, Stage 1 | 0.3.0 | Does a real Claude Code + Codex study over A2A work end to end? | Yes, after it exposed a protocol gap that was fixed; a demonstration, not a comparison | [record](collab_benchmark/results/stage1/README.md) |
| Collaboration, Stage 2 | 0.3.0 | Pilots of the 2 × 2 design | Ceiling effect, and the original team protocol cost 2 to 7× one agent; protocol, replication and tasks redesigned before Stage 3 | [pilot](collab_benchmark/results/stage2-pilot.md), [engineering pilot](collab_benchmark/results/stage3-engineering-pilot.md) |
| Collaboration, Stage 3 | 0.3.0 | Pre-registered 2 × 2: one agent or a team of two, with or without HypoTrek. 32 cells, 107 agent sessions | No arm detectably better on any outcome; teams used about 5× the agent sessions; replication contradicted 6 of 24 verdicts | [protocol](collab_benchmark/PROTOCOL.md), [results](collab_benchmark/results/stage3.md), [tables](collab_benchmark/results/stage3/summary.md) |
| Explanation benchmark | unreleased | Does `hypotrek explain` name the planted cause of a broken training run? | Round 1 missed its pass mark (5 of 9 right, 3 wrong). After corrections, round 2 on 22 new runs passed: 13 of 14 right, 1 undecided, none wrong. Written and judged by the same author | [results](explain_benchmark/results/README.md), [round 1](explain_benchmark/PROTOCOL.md), [round 2](explain_benchmark/PROTOCOL_ROUND2.md) |
| Claude Code plugin benchmark | unreleased | Does the plugin make Claude Code better at getting a model to work? | Pilot only: no benefit shown. Claude Code solved 6 of 6 projects in both arms with 7 launches each; the plugin cost 45% more output tokens | [pilot](claude_benchmark/results/README.md), [protocol](claude_benchmark/PROTOCOL.md) |
| Gap hunt | unreleased | Where does plain Claude Code go wrong in machine learning work? | Not run | [protocol](gap_hunt/PROTOCOL.md) |

Raw agent transcripts are not published, because they can contain machine-specific paths and
account details. The labs that produced the runs stayed on the machine that ran them; run ids in
the records are for traceability. See [docs/validation.md](../docs/validation.md) for the
combined interpretation.
