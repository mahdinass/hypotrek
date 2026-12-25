# Validation

This page records what has been demonstrated with real executions, and what has not. The
reason map comes first, then the 0.3.0 collaboration study, the 0.2.0 controlled benchmark and GPU validation, then the
0.1.0 record.

Two kinds of evidence are kept apart on this page:

- **Comparative evidence** asks whether HypoTrek makes agents do better research than an ordinary
  environment. For the lab, two pre-registered benchmarks (0.2.0 and 0.3.0) found **no detectable
  difference** in model quality, and the HypoTrek arms often used more tokens. For the reason map, a small
  test found a **clear difference** in one thing: being able to say why a result came out as it did.
- **Functional verification** asks whether a capability works as specified when exercised for
  real: agents connecting over MCP, A2A delegation, governance rules, replication checks, GPU
  execution, evidence verification. These checks passed, except where a bug was found and fixed,
  as noted.

Every number below comes from a run that HypoTrek executed and scored; none was typed in by an
agent. The labs themselves stayed on the machine that ran them, so the run ids are for traceability
of this record rather than something you can open.

## Reason map: Claude Code with and without the plugin (unreleased)

Claude Code compared an old and a new training recipe, lost access to the data, and was then asked why the result
came out as it did ([protocol](../benchmarks/why_benchmark/PROTOCOL.md)). An answer counted only when it was right and
the session's own runs backed it up.

- **Full test, 16 sessions on datasets that no session had seen:** 18 of 18 reasons concluded with the plugin, 0 of 18
  without, no wrong conclusion in either arm, and similar numbers of runs and tokens. This met the rule set beforehand
  ([results](../benchmarks/why_benchmark/results/full-test.md)).
- **First pilot, 8 sessions:** 3 of 9 against 0 of 9. The plugin led to a map in only one of four sessions, and
  was changed ([results](../benchmarks/why_benchmark/results/README.md)).
- **How a change works, 12 sessions:** 4 of 6 concluded with the added step, 0 of 6 without, none wrong
  ([results](../benchmarks/next_four/README.md)).
- **Whether an old conclusion still holds, 12 sessions:** 14 of 14 settled with the added notes, 9 of 14 without, none wrong
  (same page).
- **Improving a model within 9 runs, 32 sessions on 16 projects:** +0.139 with the adviser and the notes of 24 other projects,
  +0.095 with the same notes and no adviser (t = 2.24, better in 11, worse in 3; same page). The history was tidier than a
  real one. Two other additions showed no benefit and were left out.
- **One real problem, 24 sessions on open battery data:** with 40 runs to improve a model and explain it, 3.1 questions about why were
  concluded per session with the plugin and 0.6 without, with 5 wrong answers in each arm. The models did **not** get better: 24.6% lower
  error on unseen batteries against 29.7%, with Claude Code alone ahead in 11 of 12 pairs
  ([results](../benchmarks/real_project/README.md)).
- **Not shown:** other models or agents, large or unclear comparisons, and tests
  written by someone else. An earlier pilot on repairing broken projects found no benefit
  ([results](../benchmarks/claude_benchmark/results/README.md)).

## Collaboration benchmark: one agent or a team, with and without HypoTrek (0.3.0)

A staged study of HypoTrek's collaborative mode, with every stage recorded, negative findings
included ([protocol](../benchmarks/collab_benchmark/PROTOCOL.md)).

- **Stage 1** ([record](../benchmarks/collab_benchmark/results/stage1/README.md)): one real
  Claude Code + Codex study over A2A, to check that collaboration works end to end. It did, after
  it exposed a gap in the coordinator's protocol, which was fixed.
- **Stage 2** ([pilot](../benchmarks/collab_benchmark/results/stage2-pilot.md)): the four arms
  once per model on the v0.2.0 building-energy task. The task had a ceiling, and the original
  protocol (every agent in every phase) cost 2 to 7 times one agent's resources for no visible
  benefit. The protocol was redesigned to be adaptive, replication was redesigned so that it can
  contradict a verdict, and the tasks were made harder, all before Stage 3.
- **Stage 3** ([results](../benchmarks/collab_benchmark/results/stage3.md)): a pre-registered,
  estimation-focused 2 × 2 benchmark (one agent or a team of two; with or without HypoTrek) in two
  model blocks, on two task families with two instances each: 32 cells, 107 agent sessions. Each
  family contained a post-outcome column that HypoTrek's software checks do not flag.

**Result.** No arm was detectably better than any other, on predictive performance or on any
validity outcome. Every cell, single agents included, excluded every post-outcome column; mean
regret differed between arms by at most 0.0025 AUC, with every 95% interval including zero. Teams
used about 5 times the agent sessions and 2.5 to 5 times the tokens. The only hints, with
intervals touching zero, were fewer false discoveries in the HypoTrek arms and a more accurate
performance estimate for one agent with HypoTrek. Replication checks contradicted 6 of 24
verdicts in the HypoTrek team, all on the small, noisy patient task; none changed a final model.

**What follows.** Where one agent already gets the method right, a second agent and a governance
layer only add cost. HypoTrek keeps single-agent use as the default and offers collaboration for
independent review and accountability, with this result stated next to it. Finding conditions in
which a team helps needs tasks on which single agents demonstrably fail; that is future work.

## Controlled benchmark: Claude Code and Codex, with and without HypoTrek (0.2.0)

The protocol was fixed in advance in
[`benchmarks/agent_benchmark/PROTOCOL.md`](../benchmarks/agent_benchmark/PROTOCOL.md), with its two
disclosed deviations; the per-session scores are in
[`benchmarks/agent_benchmark/results/`](../benchmarks/agent_benchmark/results/).

**Design.** The study used three synthetic tasks with planted structure:
- `loan_default`: classification with a post-outcome leak;
- `patient_response`: grouped patients with an interaction;
- `building_energy`: regression with a leak and non-linear effects.

Each task was run with three seeds. Claude Code and Codex each did every instance twice: once with
an ordinary Python environment (baseline) and once with only HypoTrek's MCP tools. That gives 36
sessions in 18 pairs. The baseline prompt already asks for the practices HypoTrek enforces, so the
comparison measures what enforcement adds beyond being told. Every score comes from a secret test
set that neither condition could reach. The primary outcome is external regret, meaning the gap to
the true generating function, standardised within each task.

**Results** (HypoTrek minus baseline; negative is better):

| Outcome | Claude Code (9 pairs) | Codex (9 pairs) | Pooled (18 pairs) |
|---|---|---|---|
| Regret, standardised (**primary**) | −0.30, 95% CI [−1.30, 0.53] | −0.05 [−0.96, 0.81] | **−0.17 [−0.84, 0.43], Wilcoxon p = 0.97** |
| Pairs better / worse | 3 / 6 | 3 / 6 | 6 / 12 |
| Error of the agent's own performance estimate | −0.043 [−0.111, 0.008] | −0.003 [−0.040, 0.033] | −0.022 [−0.060, 0.011] |
| Planted mechanisms recovered (higher is better) | −0.03 | −0.11 | −0.07 [−0.20, 0.04] |
| Wall-clock minutes | +2.1 | −1.6 | +0.3 |
| Output tokens | +9,800 | −1,900 | +4,000 |

**What this shows.**

- **There was no detectable difference in the primary outcome at this sample size.** With 9 pairs
  per agent, the study could only have detected large effects.
- **Gains were concentrated in one task, `building_energy`.** In both agents, four of the six pairs
  improved, three of them substantially. The mean regret was 0.07 vs 0.25 RMSE for Claude Code and
  0.02 vs 0.32 for Codex. On the two classification tasks, HypoTrek was slightly worse in most pairs
  by small margins, under 0.01 AUC.
- **Both conditions avoided the leak in every session.** Leak reliance was zero everywhere, and
  every agent declared the post-outcome column excluded. Without that care, the non-agent
  references show what is at stake. Gradient boosting tuned by Optuna on every column had a regret
  of 53 RMSE on `building_energy` and 0.10 AUC on `loan_default`. The same tuning with the problems
  fixed by hand had a regret of 1.2 RMSE and 0.012 AUC. These agents, when told, did not need
  enforcement to avoid the obvious leak.
- **Mechanism recall was lower with HypoTrek on `patient_response`.** The values were 0.73 vs 0.93
  for Claude Code and 0.67 vs 1.00 for Codex. The agents found fewer of the planted effects there.
  HypoTrek gave no advantage in recovering mechanisms.
- **One HypoTrek session failed to produce a usable model** (`loan_default-s202-claude-hypotrek`).
  Its export failed on a model that could not be pickled. It was scored with the worst regret, as
  pre-registered. The bug is fixed in 0.2.0: such models are now refitted when loaded.
- **Cost.** With HypoTrek, Claude Code used about 5.6× as many tool calls and 2× as many output
  tokens. Its list-price cost was $9.51 against $2.78 for the baseline, over 9 sessions each.
  Codex used more tool calls but no more tokens or time. Codex did not report a cost.

**Limitations.** The study has one session per cell, and the tasks are synthetic, small and clean.
The HypoTrek condition replaces the shell rather than adding to it. A ceiling effect is likely:
both conditions were close to the oracle on the classification tasks.

## End-to-end GPU validation (0.2.0)

[`benchmarks/gpu_validation/validate_gpu.py`](../benchmarks/gpu_validation/validate_gpu.py) ran
on a rented NVIDIA RTX 2000 Ada (16 GB) with PyTorch 2.8 and CUDA 12.8. It took 4.4 minutes and cost
about $0.02. All six PyTorch tests passed. The checks covered:

- **CPU vs GPU.** On a 40,000-row study, `torch_mlp` on the GPU matched the CPU AUC (0.9937 vs
  0.9936) and was 2.9× faster.
- **Reproduction.** `reproduce_run` of the GPU run was exact.
- **A custom CNN.** A CNN written in code mode beat a linear model on digits (accuracy 0.990 vs
  0.967; `conclude`: supported, p = 0.005).
- **Prediction without a GPU.** A model fitted on the GPU and exported gave the same predicted
  classes with no GPU visible (largest probability difference 2.6e-9).

That last check failed on the first attempt and found a real bug, now fixed and covered by a
regression test. Details are in
[`benchmarks/gpu_validation/RESULTS.md`](../benchmarks/gpu_validation/RESULTS.md).

## Automated tests

The suite has 118 tests as of 0.3.0. `uv run pytest` runs 109 of them in about two minutes in a
Linux container; the 6 PyTorch tests run when `torch` is installed, the 2 Docker sandbox
tests with `HYPOTREK_TEST_DOCKER=1`, and one migration test is skipped on old SQLite versions. They
include real sandbox subprocesses, a full workflow over MCP, the stdio entry point, timeouts and
cancellation, exact reproduction, the checks that sandboxed code never sees evaluation labels or
environment secrets, deterministic race tests for budgets and state changes
(now `tests/lab/test_concurrency.py`), and A2A endpoints and the coordinator exchanging real protocol
messages (removed with the agent teams). CI runs the core suite on Linux, macOS and Windows with Python
3.10 and 3.13, and the PyTorch and Docker tests in separate jobs.

## Scripted study (no LLM)

[`docs/lab/examples/scripted_study.py`](lab/examples/scripted_study.py) drives the protocol over stdio on
`synthetic:churn`. A run from a fresh clone (`uv sync`, then the script) took about 90 seconds on
a Windows laptop and about 30 seconds on Linux, with the same results:

| Step | Result |
|---|---|
| Leakage scan | flagged `retention_offer_accepted` (the planted leak) and treated `customer_id` as an identifier |
| Logistic baseline, leak excluded | CV ROC AUC 0.8435 ± 0.0120 |
| Same model with the leak | 0.9813 ± 0.0040, ranked below all clean runs and marked |
| Support calls × month-to-month interaction (the planted effect) | 0.8509; **supported**, paired CI of the gain [+0.0031, +0.0116] |
| Log tenure | inconclusive, CI [−0.0024, +0.0064] |
| Histogram gradient boosting | inconclusive, CI [−0.0203, +0.0007] |
| Sealed holdout, best leak-free model | ROC AUC 0.8387 (CV 0.8509) |

## Blind, cross-agent studies with Claude Code and Codex

Two studies were run end to end by real agents, each started by one agent and finished by the other,
with no shared context except the lab. The agents could only use HypoTrek's MCP tools (no shell, no
files). Neither was told the ground truth: the synthetic data was presented without any description
of its mechanism (study A as an anonymous CSV file). The actor names were detected from the MCP client,
not configured.

### Study A: recover a hidden function (Claude Code, then Codex)

Data: 2,000 rows, ten uniform features, generated by Friedman #1,
`y = 10 sin(π x0 x1) + 20 (x2 − 0.5)² + 10 x3 + 5 x4 + N(0, 1)`, given to the agent as
`sensor_readings.csv`.

- **Claude Code** (60 turns, about 5 minutes, 12 of 14 allowed runs, 8 pre-registered hypotheses)
  concluded that `y ≈ a·sin(π·x0·x1) + b·(x2 − 0.5)² + c·x3 + d·x4`, that x5 to x9 are noise, and that
  nothing else is left: a boosting model fitted to the residuals improved RMSE by 0.00006. This is the
  exact functional form of the generator. It also tested and refuted a plain `x0·x1` product term.
- CV RMSE of the final model: **0.979** (R² 0.960), against 1.379 for gradient boosting on all
  features, 2.608 for ridge regression, and 4.897 for predicting the mean. The noise floor is 1.0.
- **Codex** then resumed the study cold, chose the same model from the recorded evidence, and used the
  single holdout evaluation: **holdout RMSE 1.019** (R² 0.959).

### Study B: churn drivers (Codex, then Claude Code)

Data: `synthetic:churn`, 5,000 rows with a planted post-outcome leak, an identifier, a support calls ×
month-to-month interaction, and a non-linear early-tenure effect.

- **Codex** (10 of 10 allowed runs, 8 hypotheses) excluded the leak and the identifier in every run,
  found contract type to be the dominant predictor (removing it lowers CV ROC AUC from 0.852 to 0.617,
  pre-registered and supported), and selected histogram gradient boosting at CV ROC AUC **0.8524**
  against 0.8435 for logistic regression.
- It did **not** isolate the planted interaction or the tenure effect as separate findings; its
  boosting models capture them implicitly. In the scripted study a targeted hypothesis confirms the
  interaction, so this is a limit of that agent session's search, not of what the lab can test.
- **Claude Code** resumed the study cold and used the single holdout evaluation: **holdout ROC AUC
  0.8406**. It reported, correctly, that the holdout does not confirm boosting's small CV advantage
  over logistic regression.

### What the agents' own reports flagged

Both agents recorded limitations without being asked: CV-to-holdout optimism after model selection,
hypotheses whose effect was real but smaller than the pre-registered minimum (verdict inconclusive),
the need for Holm correction across hypotheses, and that predictive associations are not causal.

## Earlier runs not counted above

The first agent sessions (one Codex study on churn and one Claude Code study on Friedman #1) produced
similar results, but the dataset descriptions they received named the planted effects. That was fixed
before the blind studies above, and those earlier sessions are not used as evidence here.

## Also verified from a clean clone

Install into a fresh virtual environment, `hypotrek doctor`, `hypotrek setup claude|codex`,
`claude mcp add hypotrek -- hypotrek serve` (server reported connected), OpenML loading
(`openml:31`), the optional XGBoost and LightGBM models, and the streamable HTTP transport. For
0.3.0, installing the `v0.3.0` tag with `uv tool install`, `hypotrek doctor`, the scripted study,
`hypotrek verify`, and `hypotrek evidence export` followed by `hypotrek evidence verify` were
rechecked on Linux.

## Not yet demonstrated

- GPU use beyond one NVIDIA GPU type, multi-GPU training, and Apple MPS.
- A benchmark large enough to detect moderate effects (the 0.2.0 benchmark has 18 pairs, the 0.3.0
  benchmark 8 units).
- Datasets much larger than memory, and long studies with hundreds of runs.
- Many agents, or agents on different machines, working on one study at the same time. What has
  been run is narrower: in the Stage 1 study and the Stage 2 pilots, two agent sessions (each an
  independent headless CLI process with its own lab identity) explored and then reviewed the same
  managed study in parallel (the coordinator dispatched their A2A tasks at the same time). The
  races that concurrency could cause are covered by deterministic tests. The adaptive protocol used in Stage
  3 runs the lead and the critic one after the other.
- A task on which single agents demonstrably fail, so that the value of a team or of governance
  could show itself (see Stage 3's interpretation).
- Interactive use of the `research_session` prompt inside the Claude Code and Codex user interfaces
  (the prompt is served and tested over MCP; the sessions above were headless).
