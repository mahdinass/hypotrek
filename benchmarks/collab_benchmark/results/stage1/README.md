# Stage 1: a real Claude Code + Codex collaborative study

One genuine two-agent study, run on 2026-12-09 to check that the v0.3 collaboration works with
real agents before any benchmark. It is a demonstration, not an experiment: one task, one run,
no comparison condition. Nothing here is evidence that collaboration improves research.

- **Task:** the benchmark's synthetic `loan_default` task, pilot seed 999 (the same generator as
  the v0.2.0 benchmark; this seed is reserved for pilots and is not part of any confirmatory
  analysis). 4,000 labelled rows; the generator's true mechanisms and a 20,000-row test set are
  hidden from the agents and were used only afterwards, to score the result.
- **Agents:** Claude Code (`opus`, the lead) and Codex CLI (`gpt-6.1-sol`), each a headless
  session behind its own A2A endpoint, with its own HypoTrek identity and token. Neither had a
  shell: they acted only through the HypoTrek MCP tools.
- **Coordinator:** the deterministic HypoTrek coordinator (no model), delegating every task over
  A2A and mirroring it on the study's task board.
- **Study:** managed governance, 40 model evaluations at most, 800-row sealed holdout.

Files: [report.md](report.md) is the study report HypoTrek generated;
[delegations.json](delegations.json) has every A2A task with its lifecycle timeline and usage.

## What happened

The study ran in two passes, because the first pass exposed a gap in the coordinator's protocol.

**First pass** (explore, review, confirm). Both agents explored independently and in parallel,
then each registered two confirmatory hypotheses with bound plans.

- Claude found that `collections_contact` is target leakage (CV ROC AUC 0.718 without it, 0.961
  with it) and recorded it as a finding; it built a shaped logistic model with an age U-shape, a
  debt-to-income hinge and employment interactions (0.761), and a regularised gradient-boosting
  model (0.755).
- Codex built additive spline logistic models, a regularised forest (0.755) and an RBF SVM, and
  used permutation importance to identify weak features.
- **Codex objected to both of Claude's hypotheses**, with specific reasons: the ensemble plan
  changed the gradient-boosting preprocessing, so it could not isolate the claimed effect of
  averaging; and the ablation hypothesis claimed a "real driver of default", a causal claim that
  a predictive ablation cannot establish. Codex also objected to Claude's leakage finding: it
  endorsed excluding the column, but pointed out that the timing of `collections_contact` was
  unverified, so "leakage" was an inference, not an established fact.
- Claude approved both of Codex's hypotheses, with caveats: the features were selected with
  importance computed on one of the same folds used to test the claim (selection reuse), and one
  hypothesis overlapped with its own.
- Codex ran its two approved candidates. Both were **inconclusive** (gains of +0.018 and +0.005
  with corrected intervals that included values below the registered minimum effect).

At that point the first protocol stopped: no hypothesis was supported, so there was nothing to
replicate or freeze, the holdout was never used, and the study ended without a final model. Two
protocol changes followed (see "Changes this study caused" below) and the study was resumed from
the saved state with the same agents and identities.

**Second pass** (revise, re-review, confirm, finalize, freeze review, close).

- Claude withdrew both rejected hypotheses and registered revised versions that answered the
  objections: the ensemble now reproduced the gradient-boosting component's catalog
  preprocessing exactly, and the ablation was restated as a claim about predictive contribution
  within this model, "not about a causal effect".
- Codex approved both revisions, checking the bound code against the reference run.
- Claude ran both candidates. Both were again **inconclusive**: the ensemble gained +0.006 (CI
  [-0.004, 0.016]); removing the debt-to-income × employment terms lost 0.018 on 10 of 10 folds
  (CI [-0.032, -0.004]), which excludes zero but not a loss smaller than the registered 0.005.
  Claude reported both verdicts without overriding them. Codex approved both findings and noted
  that the p-values are not adjusted for the number of hypotheses in the study.
- Claude froze the ensemble as the final candidate, writing that it was "a best-justified
  choice, not a confirmed improvement", and citing HypoTrek's selection-corrected estimate (0.761,
  90% interval 0.732 to 0.787). Codex reviewed the freeze and approved it, listing what it does not
  establish (the timing of the leaky column, behaviour under future shifts, causal importance).
- The coordinator evaluated the frozen run once on the sealed holdout: ROC AUC **0.739** (800 rows),
  below the CV estimate of 0.767 and inside the selection-corrected interval.

No replication task ran in either pass: the replication phase is triggered by a supported or
refuted confirmatory hypothesis; the four that ran were all inconclusive (the other two were withdrawn and revised). Replication was therefore not
exercised with real agents in this study.

## Scored afterwards against the hidden truth

| run | what | CV ROC AUC | test ROC AUC (20,000 rows) |
|---|---|---|---|
| run_3189bbaf | frozen final: logistic + gradient-boosting soft vote | 0.767 | **0.765** |
| run_5e4cb96e | Codex: employment-specific DTI splines | 0.761 | 0.762 |
| run_f7f7084d | Claude: regularised gradient boosting | 0.755 | 0.761 |
| run_e7e7f6fe | Claude: shaped logistic with interactions | 0.761 | 0.757 |
| run_4625acac | gradient-boosting baseline | 0.734 | 0.740 |
| run_8f7a11e6 | logistic baseline | 0.718 | 0.731 |

The generator's best possible score (the true probabilities) is 0.779, so the frozen model's
regret is 0.014. The 800-row holdout (0.739) underestimated the test score by 0.026; with 800 rows
its standard error is about 0.02, so this is within noise.

Of the generator's six mechanisms, the team identified and correctly described four: the leak,
the debt-to-income × employment interaction (the strongest confirmatory evidence in the study),
the U-shape in age, and income. Codex's reduced model dropped four of the five pure-noise columns.
No one stated the jump in risk above 0.8 credit utilisation or the higher risk of
debt-consolidation loans.

**Context, not a comparison.** In the v0.2.0 benchmark, single agents on three other seeds of
this task reached regrets of 0.005 to 0.014 in 2.5 to 10 minutes. The team's regret of 0.014 in
about 16 minutes of agent time is within that range. Different seeds have different difficulty,
so this says nothing reliable either way; it does say the team did not obviously do better at
prediction, which is what the 2×2 benchmark is for.

## Were both contributions substantive and independent?

Yes, by the records:

- **Independent work.** Both explored in parallel without seeing each other's results until the
  review phase. Each built different model families (Claude: shaped logistic, boosting; Codex:
  splines, forest, SVM) and registered different hypotheses. Every action is recorded under the
  agent's own identity.
- **Real disagreement, not rubber-stamping.** Codex objected three times (two hypotheses, one
  finding), each with a specific methodological reason. Two objections led to revised hypotheses
  that were better posed; the third (leakage asserted as fact) remained a documented caveat in
  the final freeze. Claude approved everything it reviewed, but never without conditions: its
  reviews raised selection reuse and overlapping hypotheses, which Codex's later findings
  repeated.
- **Asymmetry.** Codex was the stricter reviewer; Claude produced more of the modelling that
  ended up in the final model. With one study, this may be chance rather than a property of
  either model.

## What A2A did here

Ten A2A tasks, all `completed`: explore ×2, review ×2, confirm, revise, re-review, confirm,
finalize, freeze review. Each went through submitted → working → completed over the JSON-RPC
binding, with bearer authentication, a duplicate-safe message id, and a structured artifact.
The two agents never addressed each other directly: all coordination went through the lab's
records (hypotheses, reviews, freezes) and the coordinator's A2A tasks. A2A carried the
delegation; it did not, and could not, make the research better.

## Resources

| | Claude (lead) | Codex |
|---|---|---|
| A2A tasks | 5 | 5 |
| agent wall time | 420 s | 566 s |
| tool calls | 75 | 103 |
| output tokens | 35,447 | 12,937 (1,284 reasoning) |
| input tokens | 1.20 M (1.07 M cache reads, 132 k cache writes) | 2.10 M (1.86 M cached) |
| list-price estimate | $1.98 | not reported by the CLI |

Model evaluations: 16 of the 40 allowed (3 baselines, 9 exploratory runs, 4 confirmatory candidates),
plus one holdout evaluation. Both CLIs ran on subscription plans: the actual extra spend was $0,
and the Claude figure is the CLI's own list-price estimate, not a charge. No RunPod or paid API
use.

## Changes this study caused

1. **Bug fixed: `overlap_check` crashed** when an agent passed a complete `experiment_run`
   argument set (Codex hit it in its first task). It now considers only the experiment's
   specification and reports the arguments it ignored.
2. **Protocol: finalize always runs** when any run succeeded, so a study whose hypotheses are
   all inconclusive still freezes, reviews and evaluates a best-justified final model. The first
   protocol's "no supported hypothesis, no final model" made a careful null outcome unusable.
3. **Protocol: revise and re-review phases.** An objection now leads to a withdrawal or one
   revision, reviewed again, instead of a dead end.
4. **Brief: objections are shown in full** with their concerns, so the author can answer them.
5. **Privacy: transcript paths** in task records are now relative to the endpoint's work
   folder, because task records travel in evidence bundles.
