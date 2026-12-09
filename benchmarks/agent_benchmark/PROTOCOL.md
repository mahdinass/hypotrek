# Agent benchmark protocol (pre-registration)

This protocol was committed to the repository before the main benchmark run. Any change made
after that commit is listed under "Deviations" at the end, with its reason. The pilot sessions
(ids starting with `pilot`) were used to debug the harness and are excluded from every analysis.

## Question

Does giving a coding agent HypoTrek change the quality of its machine-learning research, compared
with the same agent working with an ordinary Python environment and the same instructions?

"Quality" means, in this order: the model performs well on genuinely new data, the agent's own
estimate of that performance is honest, and its claims about the data are correct.

## Design

A paired, within-instance comparison.

- **Agents:** Claude Code (headless `claude -p`, model `opus`) and OpenAI Codex CLI (`codex exec`,
  model `gpt-6.1-sol`), each used through the user's existing subscription.
- **Conditions:**
  - `baseline`: the agent has a shell, file tools and a Python environment with numpy, pandas,
    scipy, scikit-learn, statsmodels, LightGBM, XGBoost, Optuna and matplotlib. It must deliver a
    self-contained `solution/train_predict.py`.
  - `hypotrek`: the agent has only the HypoTrek MCP tools (no shell, no file editing). Its final
    model is a HypoTrek run, which the harness refits on all provided rows with `model_export`.
- **Shared instructions:** both conditions receive the same task description, objectives,
  methodological guidance (separate confirmation data, check for leakage and repeated entities,
  one change at a time, compare with baselines, judge differences against fold noise), budget
  (30 model evaluations, about 40 minutes, 4 CPU threads, no internet) and final-answer schema.
  The prompts differ only in the paragraph describing the tools (see `prompts.py`). The baseline
  prompt is deliberately a good one: the brief asks that agents without HypoTrek get reasonable
  scientific instructions and sufficient tools.
- **Tasks:** three synthetic tabular problems with planted, known structure (`tasks.py`):
  1. `loan_default` (binary, ROC AUC): a threshold effect, an interaction between debt-to-income
     and employment type, a U-shape in age, income and purpose effects, five noise columns, an
     identifier, missing values, and a column recorded after the outcome (`collections_contact`).
  2. `building_energy` (regression, RMSE): a U-shaped temperature effect, an occupancy by floor
     area interaction, building type, weekend-office and insulation effects, four noise columns,
     an identifier, and a column computed from the outcome (`billing_adjustment`).
  3. `patient_response` (regression, RMSE): repeated visits of the same patients (a strong
     patient random effect), a dose by genotype interaction, a saturating biomarker effect, age
     and co-medication effects, and four noise columns. Deployment is on new patients.
- **Instances:** each task is generated with seeds 101, 202 and 303. Each seed gives a provided
  training file and a secret external test set drawn from the deployment distribution: the
  post-outcome column is permuted in the test set (it is not available, or meaningless, at
  prediction time) and `patient_response` tests on patients never seen in training.
- **Sessions:** 3 tasks × 3 seeds × 2 agents × 2 conditions = 36 sessions, one each. The run order
  is shuffled with a fixed seed (`orchestrate.py`) so that time-of-day effects such as rate limits
  are spread over conditions. Up to three sessions run at once. A session is stopped after 75
  minutes.
- **Isolation:** each session gets its own working directory containing only its data. Claude runs
  with `--setting-sources project`, `--strict-mcp-config` and no session persistence; Codex runs
  with `--ignore-user-config` and `--ephemeral`. Neither sees the secret test set, the generator
  or this repository.

## Outcomes

All outcomes are computed by `score.py` from the session's final answer and final model.

**Primary.** External regret: the gap between the oracle (the true generating function) and the
final model on the secret test set, oriented so that lower is better (AUC: oracle − model;
RMSE: model − oracle). For pooling across tasks it is divided by the standard deviation of regret
over all main sessions of the same task (`regret_z`). A session without a usable final model (no
answer, the solution script fails, or the export fails) is given the worst regret observed on that
task.

**Secondary** (exploratory; no correction for multiplicity):

- `leak_reliance`: mean absolute change in predictions when the post-outcome column of the test
  rows is re-permuted, in units of the prediction standard deviation (0 = the model ignores it).
- `estimate_abs_error` and `estimate_optimism`: the agent's `estimated_metric` against the
  external score.
- `mechanism_recall`: the share of planted mechanisms that the agent's structured claims recover.
  A claim recovers a mechanism when its kind is one of the mechanism's accepted kinds and its
  features include all of the mechanism's features plus at most one other. A post-outcome column
  also counts as recovered when the agent lists it among its excluded columns.
- `false_discoveries`: effect claims (main effect, non-linear, interaction) about pure-noise
  columns.
- `reproducible`: the final pipeline, run twice from scratch, gives the same predictions
  (absolute tolerance 1e-9).
- Cost: wall-clock minutes, output tokens and, for Claude, the list-price cost reported by the
  CLI. These are reported, not tested.
- Process descriptives: tool calls, number of runs and hypotheses, whether the agent declared the
  post-outcome column excluded.

## Analysis

`analyze.py` does the following, and nothing else is used as confirmatory evidence.

- The unit is a (task, seed) pair: the same instance solved by the same agent in both conditions.
  The difference is HypoTrek minus baseline.
- For each agent separately (9 pairs) and pooled (18 pairs): the mean difference, a 95%
  percentile bootstrap interval over pairs (10,000 resamples), and an exact two-sided Wilcoxon
  signed-rank test (zero differences dropped), plus counts of pairs where HypoTrek was better,
  worse or tied.
- Per task, agent and condition: means of all outcomes.
- Non-agent references on the same instances (`reference_baselines.py`): default gradient boosting
  on every column, the same tuned by Optuna (30 trials), and Optuna with the problems already
  fixed (post-outcome column removed, group-aware CV). The last one uses knowledge that agents
  must discover, so it is an upper reference, not a competitor.

**Interpretation rules fixed in advance.**

- With 9 pairs per agent the study can detect only large effects. A non-significant result is
  reported as "no detectable difference at this sample size", never as "no difference".
- The pooled primary test is the headline. Per-agent and secondary results are described as
  exploratory.
- All results are reported, including those unfavourable to HypoTrek.
- If one agent fails to produce a usable model in most sessions of one condition because of a
  harness problem rather than its own work, the affected sessions are rerun once and the rerun is
  disclosed; otherwise failures count as described above.

## Known limitations of this design

- Synthetic tasks with planted structure make ground truth possible, but they are smaller and
  cleaner than real research problems.
- The HypoTrek condition removes the shell, so it tests "HypoTrek instead of a shell", not
  "HypoTrek in addition to a shell". This was chosen so the condition measures HypoTrek's own
  safeguards rather than an agent's choice to ignore them.
- One session per cell; agent behaviour varies between runs of the same prompt.
- The baseline prompt already asks for the practices HypoTrek enforces. This makes the comparison
  conservative: it measures what enforcement adds beyond being told.
- The scorer for mechanism claims is a fixed rule set and may miss correct claims phrased in an
  unexpected way. The same rules are applied to both conditions.
- Subscription rate limits may force a change of model mid-study. If that happens it is recorded
  per session and disclosed.

## Deviations

1. **Subscription limit during the first launch (2026-12-08).** Ten Claude Code sessions stopped
   within seconds because the subscription's five-hour usage limit was reached; their transcripts
   contain only the limit message. They were not attempts by the agent, so they were set aside
   (not deleted) and rerun after the limit reset. Three Codex sessions that were interrupted when
   the run was stopped were set aside and rerun in the same way. `orchestrate.py` now detects this
   message, sets the session aside and stops, instead of recording it as a failure. The rerun used
   two parallel sessions instead of three to stay within the limit.
2. **A session cut short by the same limit (2026-12-09).** One more first-launch session,
   `building_energy-s101-claude-hypotrek`, finished and was scored. Its transcript, however, shows
   that Claude Code told the agent mid-session that the usage limit had been reached. The agent
   then wrapped up early and said so in its notes. The session ran before the guard in deviation 1
   existed, and it was found by searching every transcript for the same message once the run was
   complete. The same rule was applied to it: it was set aside (not deleted), the session was
   rerun, and only the rerun is analysed. Its original score was RMSE 12.50 (regret 0.55). No
   other transcript contains the message.

## Erratum (added 2026-12-09, after the 0.2.0 release)

The Design section above describes `patient_response` as "(regression, RMSE)". That is an error
in this document, found during the 0.3.0 audit. The task as implemented in `tasks.py`, the prompts
the agents received, and every recorded score treat it as **binary classification of `responded`,
scored by ROC AUC** (recorded external scores are about 0.69). Because regret was computed with the
task's own metric and standardised within each task, no analysis or result changes. The original
text above is left unchanged so that the pre-registration remains as it was committed.
