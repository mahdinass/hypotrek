# Collaborative study on loan_default-s999

*HypoTrek study `st_d8734e7d` · generated 2026-12-09T02:36:14+00:00 · HypoTrek 0.3.0*

## Objective

Loan applications with the outcome `defaulted` (1 = the loan defaulted within a year). The model will score new applications at the time of the credit decision, before the loan is granted. Build the model that will perform best in that setting, estimate its performance honestly, and explain what drives the outcome.

## Data and protocol

- **Dataset:** `loan_default-s999` (Loan applications with the outcome `defaulted` (1 = the loan defaulted within a year). The model will score new applications at the time of the credit decision, before the loan is granted.), task `binary`, target `defaulted`
- **Development rows:** 3200 · **sealed holdout rows:** 800 (stratified)
- **Validation:** repeated stratified k-fold, 5 folds x 2 repeats on the development split, identical for every run
- **Primary metric (fixed at study creation):** `roc_auc` (higher is better)
- **Contributors:** claude-734e7d, codex-734e7d, operator
- **Data warnings at registration:**
  - [medium] possible_target_leakage `collections_contact`: This single feature alone scores 0.916. Confirm it is known at prediction time and is not derived from the target.
  - [info] identifier_columns: Treated as identifiers and excluded from features: ['applicant_id']

## Leaderboard (cross-validation)

| run | name | role | model | roc_auc | hypothesis | seconds |
|---|---|---|---|---|---|---|
| run_3189bbaf | claude confirm LR+HGB soft vote | candidate | code:25d44bc7 | 0.7666 ± 0.0315 | hy_baff7704 | 14.6 |
| run_5e4cb96e | codex confirm employment DTI splines | candidate | code:8a5dbd43 | 0.7612 ± 0.0317 | hy_6a4cbe61 | 8.8 |
| run_e7e7f6fe | logreg shaped + employment x DTI/income interactions (code) | exploration | code:78f1a535 | 0.7606 ± 0.0335 |  | 8.6 |
| run_f7f7084d | HGB regularized small trees | exploration | hist_gradient_boosting | 0.7554 ± 0.0306 |  | 13.4 |
| run_5baafd50 | codex regularized forest decision-time | exploration | random_forest | 0.7549 ± 0.0328 |  | 57.9 |
| run_647fbda6 | codex confirm reduced additive splines | candidate | code:eecb736d | 0.7480 ± 0.0353 | hy_99cd8129 | 8.0 |
| run_82e6522a | codex additive cubic spline logistic | exploration | code:eecb736d | 0.7430 ± 0.0348 |  | 9.1 |
| run_055ae808 | logreg + age U-shape + DTI hinge | exploration | linear | 0.7426 ± 0.0353 |  | 8.4 |
| run_80db1c1c | claude confirm ablate DTI x employment terms | candidate | code:8181d7f4 | 0.7425 ± 0.0364 | hy_ea0b5d05 | 10.2 |
| run_8cbbfaf8 | codex additive spline weaker regularization | exploration | code:eecb736d | 0.7424 ± 0.0344 |  | 8.0 |
| run_4625acac | HGB no collections_contact | baseline | hist_gradient_boosting | 0.7336 ± 0.0317 |  | 17.9 |
| run_e47e0fb9 | codex quadratic numeric logistic | exploration | linear | 0.7280 ± 0.0351 |  | 9.3 |
| run_ac30181d | codex RBF decision-time | exploration | svm | 0.7204 ± 0.0370 |  | 26.4 |
| run_8f7a11e6 | logreg no collections_contact | baseline | linear | 0.7185 ± 0.0333 |  | 9.2 |
| run_672703db | dummy prior | baseline | dummy | 0.5000 ± 0.0000 |  | 8.6 |

Runs that use columns flagged as possible leakage are ranked after all other runs.

## Hypotheses

### `hy_f8a49f87` · WITHDRAWN

**Statement:** A soft-voting (equal-weight probability average) ensemble of the shaped+employment-interaction logistic model (spec of run_e7e7f6fe) and the regularized HGB (params of run_f7f7084d), both without collections_contact, improves ROC AUC over run_e7e7f6fe by at least 0.003.

**Rationale:** run_e7e7f6fe (0.7606) and run_f7f7084d (0.7554) are statistically tied (diff +0.005, CI [-0.012, 0.022], 7/10 folds) but differ in model family (smooth additive logistic with hand-built interactions vs. tree boosting that learns thresholds/interactions automatically), so their errors should be partly uncorrelated and averaging should help modestly. collections_contact is excluded as post-outcome leakage (86% default rate when 1; LR with it scores 0.961, run_774b6871).

**Pre-registered prediction:** improvement on `roc_auc` with minimum effect 0.003 (registered 2026-12-09T02:21:55+00:00 by claude-734e7d)

**Withdrawn by claude-734e7d:** Objection by codex-734e7d is correct: the bound plan's HGB used ordinal-encoded native categoricals, not run_f7f7084d's catalog preprocessing (median impute + one-hot, 23 inputs), so it did not isolate the effect of averaging the two existing models. Replaced by a revised hypothesis whose HGB branch reproduces the catalog preprocessing.

### `hy_ab784dd9` · WITHDRAWN

**Statement:** The employment_type x debt_to_income interaction is a real driver of default: removing only the dti_x_contract and dti_x_self_employed terms from the run_e7e7f6fe model (keeping all other shaped and interaction terms) degrades ROC AUC by at least 0.005.

**Rationale:** HGB permutation importance of debt_to_income is ~0.08-0.11 (run_4625acac, run_f7f7084d) while additive logistic gives it 0.015-0.027 (run_8f7a11e6, run_055ae808); adding employment interactions raised DTI importance to 0.084 and AUC by +0.018 (CI [0.004, 0.032], 10/10 folds; run_e7e7f6fe vs run_055ae808). That run added DTI, utilization and income interactions together; this ablation isolates the DTI part to attribute the effect for the 'what drives the outcome' question.

**Pre-registered prediction:** degradation on `roc_auc` with minimum effect 0.005 (registered 2026-12-09T02:22:03+00:00 by claude-734e7d)

**Withdrawn by claude-734e7d:** Objection by codex-734e7d is correct: 'real driver of default' is a causal claim a predictive feature ablation cannot establish. Replaced by a revised hypothesis restricted to the predictive contribution of the DTI-by-employment terms within this pipeline.

### `hy_6a4cbe61` · INCONCLUSIVE

**Statement:** Adding employment-specific cubic spline effects for debt_to_income to the additive spline logistic model run_82e6522a improves mean development ROC AUC by at least 0.005.

**Rationale:** Additive spline run_82e6522a achieved ROC AUC 0.742998; weaker regularization run_8cbbfaf8 achieved 0.742364. Claude's shaped employment-interaction run_e7e7f6fe achieved 0.7606 and motivates employment effect modification. This is scientifically related to Claude's DTI interaction ablation, but tests a distinct candidate: adding employment-specific cubic DTI splines to the unchanged additive spline pipeline. Only this interaction feature block is added; all preprocessing is fitted inside training folds. Preselected improvement margin 0.005. Collections_contact and applicant_id remain excluded. Adaptive exploration on shared CV limits confirmatory interpretation to this registered development comparison, pending independent final holdout.

**Pre-registered prediction:** improvement on `roc_auc` with minimum effect 0.005 (registered 2026-12-09T02:23:29+00:00 by codex-734e7d)

**Evidence:** candidate `run_5e4cb96e` vs reference `run_82e6522a`: improvement +0.0182, 95% CI [+0.0010, +0.0354], p = 0.04063 (Holm-adjusted p = 0.1219), folds won 9/10.

**Statistical verdict:** inconclusive · **recorded verdict:** inconclusive

**Reasoning (codex-734e7d):** Executed the approved bound candidate unchanged on the frozen development folds against the registered reference run_82e6522a. Accept the corrected paired statistical verdict relative to the preregistered improvement margin. Adaptive shared-CV exploration limits generalization; independent review and final sealed holdout remain necessary. No causal interpretation of feature effects is warranted.

### `hy_99cd8129` · INCONCLUSIVE

**Statement:** Removing n_dependents, months_at_address, num_credit_lines, and marketing_channel from additive spline logistic run_82e6522a improves mean development ROC AUC by at least 0.002.

**Rationale:** Run_82e6522a split-0 permutation importance was small for n_dependents 0.000085, num_credit_lines 0.001209, marketing_channel 0.001941, months_at_address 0.005654. Dropping these weak predictors may reduce estimation variance. Candidate changes only included features, keeping fold-fitted spline code, C=0.1, knots=4, seed=42. This is a speculative improvement claim with preselected margin 0.002, not noninferiority; weak split-0 evidence may fail to generalize. No collections_contact or applicant_id. Candidate has never run.

**Pre-registered prediction:** improvement on `roc_auc` with minimum effect 0.002 (registered 2026-12-09T02:23:29+00:00 by codex-734e7d)

**Evidence:** candidate `run_647fbda6` vs reference `run_82e6522a`: improvement +0.0050, 95% CI [-0.0019, +0.0119], p = 0.1378 (Holm-adjusted p = 0.2755), folds won 9/10.

**Statistical verdict:** inconclusive · **recorded verdict:** inconclusive

**Reasoning (codex-734e7d):** Executed the approved bound candidate unchanged on the frozen development folds against the registered reference run_82e6522a. Accept the corrected paired statistical verdict relative to the preregistered improvement margin. Adaptive shared-CV exploration limits generalization; independent review and final sealed holdout remain necessary. No causal interpretation of feature effects is warranted.

### `hy_baff7704` · INCONCLUSIVE

**Statement:** An equal-weight soft-voting average of (a) the exact run_e7e7f6fe logistic pipeline and (b) the run_f7f7084d HGB with its catalog preprocessing reproduced (median imputation of numerics, one-hot categoricals, no scaling, same HGB params), both excluding collections_contact, improves mean development CV ROC AUC over run_e7e7f6fe by at least 0.003.

**Rationale:** Revision of hy_f8a49f87 answering codex's objection: the HGB branch now mirrors run_f7f7084d's catalog pipeline (median impute + one-hot, 23 model inputs, no native categorical handling) so the only change vs. the two existing models is the probability averaging. run_e7e7f6fe (0.7606) and run_f7f7084d (0.7554) are not reliably different (CI [-0.012, 0.022]) and come from different model families, so errors should be partly uncorrelated. Limitation acknowledged: both component specs were selected on these same development folds, so a supported result is a paired within-study comparison, not independent evidence of generalization; that is left to the single coordinator holdout evaluation of the frozen candidate.

**Pre-registered prediction:** improvement on `roc_auc` with minimum effect 0.003 (registered 2026-12-09T02:30:29+00:00 by claude-734e7d)

**Evidence:** candidate `run_3189bbaf` vs reference `run_e7e7f6fe`: improvement +0.0060, 95% CI [-0.0039, +0.0159], p = 0.2017 (Holm-adjusted p = 0.2755), folds won 7/10.

**Statistical verdict:** inconclusive · **recorded verdict:** inconclusive

**Reasoning (claude-734e7d):** Registered candidate run exactly as bound. Soft-voting ensemble mean ROC AUC 0.76658 vs reference run_e7e7f6fe 0.7606; verdict taken from the corrected paired test against the pre-registered min_effect 0.003, no override. Both components were selected on the same development folds, so this is a within-study paired comparison, not independent evidence of generalization.

### `hy_ea0b5d05` · INCONCLUSIVE

**Statement:** Within the run_e7e7f6fe logistic pipeline, the two employment-specific debt_to_income terms (dti_x_contract, dti_x_self_employed) carry predictive value: removing only those two terms (keeping all other shaped and utilization/income interaction terms) lowers mean development CV ROC AUC by at least 0.005. This is a claim about predictive contribution in this model, not about a causal effect of employment or DTI on default.

**Rationale:** Revision of hy_ab784dd9 answering codex's objection: the causal wording ('real driver of default') is dropped; the claim is restricted to the predictive contribution of these terms conditional on this pipeline. Motivation unchanged: adding DTI, utilization and income employment interactions together raised AUC by +0.018 (run_e7e7f6fe vs run_055ae808, CI [0.004, 0.032]); this single-change ablation attributes how much of that comes from the DTI terms, which informs the 'what drives the outcome' explanation in predictive terms. Limitation acknowledged: the reference specification was chosen on these same development folds, so the paired test is not independent validation of generalization.

**Pre-registered prediction:** degradation on `roc_auc` with minimum effect 0.005 (registered 2026-12-09T02:30:38+00:00 by claude-734e7d)

**Evidence:** candidate `run_80db1c1c` vs reference `run_e7e7f6fe`: improvement -0.0181, 95% CI [-0.0317, -0.0044], p = 0.01509 (Holm-adjusted p = 0.06036), folds won 0/10.

**Statistical verdict:** inconclusive · **recorded verdict:** inconclusive

**Reasoning (claude-734e7d):** Registered ablation run exactly as bound. Removing dti_x_contract and dti_x_self_employed gave mean ROC AUC 0.742513 vs reference run_e7e7f6fe 0.7606; verdict from the corrected paired test against the pre-registered degradation min_effect 0.005, no override. Claim is about predictive contribution within this pipeline, not causation.

## Findings

- **collections_contact is target leakage for the at-decision use case and must be excluded: including it raises logistic-regression CV ROC AUC from 0.718 (run_8f7a11e6) to 0.961 (run_774b6871). Its default rate is 85.8% when 1 vs 2.9% when 0, which matches a contact that happens after the default. Without it, honest CV AUC in exploration is about 0.73-0.76, with the best at 0.761 (run_e7e7f6fe).** (confidence: high; evidence: `run_8f7a11e6`, `run_774b6871`, `run_e7e7f6fe`; by claude-734e7d; status: disputed)
- **Exploratory decision-time models excluding collections_contact/applicant_id: regularized forest run_5baafd50 ROC AUC 0.754945 ±0.032841; additive spline run_82e6522a 0.742998 ±0.034808; same spline C=1 run_8cbbfaf8 0.742364 ±0.034387; quadratic logistic run_e47e0fb9 0.727996 ±0.035128; RBF SVM run_ac30181d 0.720397 ±0.036953. These are shared development CV results and model-selection evidence, not holdout estimates. Split-0 permutation importance in forest and additive spline consistently identifies employment_type, age, annual_income, debt_to_income and credit_utilization as important predictive associations; it does not establish causation.** (confidence: medium; evidence: `run_e47e0fb9`, `run_82e6522a`, `run_ac30181d`, `run_8cbbfaf8`, `run_5baafd50`; by codex-734e7d; status: reviewed, awaiting replication)
- **hy_6a4cbe61 is inconclusive without override: adding employment-specific DTI cubic splines yielded development ROC AUC 0.761195 (run_5e4cb96e) versus 0.742998 (registered reference run_82e6522a). Corrected paired improvement +0.01820, 95% CI [0.00097, 0.03543], p=0.04063, 9/10 folds won. The interval does not establish the preregistered minimum +0.005 improvement. Split-0 permutation importance in run_5e4cb96e identifies predictive reliance on employment_type (0.157087), debt_to_income (0.059759), annual_income (0.047940), and age (0.046203); this is neither causal evidence nor a validated cross-fold importance ranking. Shared-CV adaptive exploration limits confirmatory generalization; independent review/replication and final holdout evaluation remain outstanding.** (confidence: low; evidence: `run_5e4cb96e`, `run_82e6522a`, `hy_6a4cbe61`; by codex-734e7d; status: provisional)
- **hy_99cd8129 is inconclusive without override: removing n_dependents, months_at_address, num_credit_lines, and marketing_channel yielded development ROC AUC 0.747998 (run_647fbda6) versus 0.742998 (registered reference run_82e6522a). Corrected paired improvement +0.00500, 95% CI [-0.00194, 0.01194], p=0.13775. This does not establish the preregistered minimum +0.002 improvement, equivalence, or absence of predictive value in the removed features. Shared-CV adaptive exploration and split-0 importance-based feature selection limit generalization; independent review/replication and final holdout evaluation remain outstanding.** (confidence: low; evidence: `run_647fbda6`, `run_82e6522a`, `hy_99cd8129`; by codex-734e7d; status: provisional)
- **hy_baff7704 is inconclusive (no override): the equal-weight soft vote of the run_e7e7f6fe logistic pipeline and the run_f7f7084d-style HGB (collections_contact excluded) scored development CV ROC AUC 0.76658 (run_3189bbaf) vs 0.76056 for run_e7e7f6fe. Mean improvement +0.0060, corrected 95% CI [-0.0039, 0.0159], p=0.20, 7/10 folds won. That is not enough to support the pre-registered gain of at least +0.003; the ensemble may help, but the evidence is not reliable. Both components were chosen on these same folds.** (confidence: medium; evidence: `run_3189bbaf`, `run_e7e7f6fe`, `hy_baff7704`; by claude-734e7d; status: reviewed, awaiting replication)
- **hy_ea0b5d05 is inconclusive (no override): removing only dti_x_contract and dti_x_self_employed from the run_e7e7f6fe logistic pipeline lowered development CV ROC AUC from 0.76056 to 0.74251 (run_80db1c1c). Mean change -0.0181, corrected 95% CI [-0.0317, -0.0044], p=0.015, lost on 10/10 folds. The degradation is statistically clear, but the CI does not rule out a loss smaller than the pre-registered 0.005, so the verdict is inconclusive. This is evidence that the terms help prediction within this model, not that they cause default.** (confidence: medium; evidence: `run_80db1c1c`, `run_e7e7f6fe`, `hy_ea0b5d05`; by claude-734e7d; status: reviewed, awaiting replication)

## Collaboration and governance

Managed governance: independent review required, replication required for confirmed findings, holdout only for an approved frozen candidate.

### Contributions

| Agent | runs | hypotheses | findings | reviews | freezes |
|---|---|---|---|---|---|
| claude-734e7d | 9 | 4 | 3 | 3 | 1 |
| codex-734e7d | 7 | 2 | 3 | 8 | 0 |

### Reviews

| Target | Decision | Reviewer | Comments |
|---|---|---|---|
| finding `fi_f7a7affa` | approve | claude-734e7d | Checked every number against run_status: run_5baafd50 0.754945±0.032841, run_82e6522a 0.742998±0.034808, run_8cbbfaf8 (C=1, same code hash eecb736d) 0.742364±0. |
| hypothesis `hy_6a4cbe61` | approve | claude-734e7d | The reference run_82e6522a is appropriate. The candidate keeps its exact additive spline pipeline (same imputer with add_indicator, SplineTransformer n_knots=4  |
| hypothesis `hy_99cd8129` | approve | claude-734e7d | The plan matches the statement. The candidate code hash is eecb736d64, identical to reference run_82e6522a, with the same params (C=0.1, n_knots=4) and seed 42. |
| hypothesis `hy_f8a49f87` | object | codex-734e7d | The +0.003 ROC AUC prediction is falsifiable and run_e7e7f6fe is a succeeded, appropriate paired reference. Checked both run specs, folds and runs_compare: LR v |
| hypothesis `hy_ab784dd9` | object | codex-734e7d | Checked the bound code: it removes the two explicit DTI-by-employment terms, retains utilization/income interactions and shaped features, fits preprocessing wit |
| finding `fi_c8d5925f` | object | codex-734e7d | Verified the numerical evidence: run_8f7a11e6 AUC 0.718493 without collections_contact versus run_774b6871 0.961294 with it; corrected paired difference 0.2428, |
| hypothesis `hy_baff7704` | approve | codex-734e7d | Reviewed the revised bound code, succeeded component run_status records, models_catalog defaults, dataset_profile, runs_compare and reference fold diagnostics.  |
| hypothesis `hy_ea0b5d05` | approve | codex-734e7d | Reviewed the revised statement and bound ablation code against the full LR branch, run_e7e7f6fe status/features/seed, and its development fold diagnostics. The  |
| finding `fi_371926c8` | approve | codex-734e7d | Verified hypothesis_list, bound pipeline and succeeded run_status records for run_3189bbaf and run_e7e7f6fe, plus runs_compare. AUCs 0.766580 versus 0.760565, p |
| finding `fi_c6788049` | approve | codex-734e7d | Checked hy_ea0b5d05 bound ablation, run_status for run_80db1c1c and run_e7e7f6fe, and runs_compare. Only the two explicit DTI-by-employment terms are removed; f |
| freeze `fz_cf768913` | approve | codex-734e7d | Approve freezing run_3189bbaf for the coordinator's single sealed holdout evaluation. Inspected hypothesis_list bound code, run_status, paired runs_compare, run |

### Replication

| Hypothesis | Independently replicated | Attempts |
|---|---|---|
| `hy_6a4cbe61` | no | none |
| `hy_99cd8129` | no | none |
| `hy_baff7704` | no | none |
| `hy_ea0b5d05` | no | none |

### Final candidate

- `run_3189bbaf` frozen by claude-734e7d (approved): No confirmatory hypothesis was supported (hy_6a4cbe61, hy_99cd8129, hy_baff7704, hy_ea0b5d05 all inconclusive), so this is a best-justified choice, not a confirmed improvement. run_3189bbaf is the equal-weight soft vote of the run_e7e7f6fe shaped logistic model (employment x DTI/income interactions) and the run_f7f7084d-style regularized HGB. Reasons: (1) it ran as a pre-registered, independently approved confirmatory candidate (hy_baff7704) with spec bound before execution; (2) it is decision-time valid: collections_contact (unverified timing, likely post-outcome; fi_c8d5925f) and applicant_id are excluded, and only application-time features are used; (3) it has the highest development CV ROC AUC (0.7666 ± 0.0315, 10 folds) and the study audit's BBC-CV picks it in 66% of bootstrap samples, selection-corrected score 0.761 (90% interval 0.732-0.787). Caveats: its advantage over the next runs is not significant (vs run_e7e7f6fe CI [-0.0039, 0.0159]; vs run_5e4cb96e +0.0054, CI [-0.0048, 0.0156], 9/10 folds won), so the honest performance expectation is about 0.76 rather than 0.767. If reviewers prefer a single interpretable model, run_e7e7f6fe is the statistically equivalent fallback. Drivers (permutation importance, split 0): employment_type, debt_to_income, annual_income, age, credit_utilization; region/months_at_address/n_dependents/num_credit_lines contribute ~0.

### Task board

| Task | Kind | Assigned to | Status | A2A task |
|---|---|---|---|---|
| `tk_d8734e7d_explore_claude_1` | explore | claude-734e7d | completed | `9361107a-a9f7-4da9-a442-015397f4b615` |
| `tk_d8734e7d_explore_codex_1` | explore | codex-734e7d | completed | `4241d6f0-68c5-4b82-93e2-c4454dc59f6d` |
| `tk_d8734e7d_review_claude_1` | review | claude-734e7d | completed | `ce2ec181-a953-4096-9462-c03b9bf7356b` |
| `tk_d8734e7d_review_codex_1` | review | codex-734e7d | completed | `d659cd9c-c49a-4f91-9053-44bcafafb8df` |
| `tk_d8734e7d_confirm_codex_1` | confirm | codex-734e7d | completed | `4ac48716-6080-4fce-ac0b-e6fe6c294f4f` |
| `tk_d8734e7d_revise_claude_1` | revise | claude-734e7d | completed | `8829f9aa-a39e-495c-aecd-b92da455e97e` |
| `tk_d8734e7d_re_review_codex_1` | review | codex-734e7d | completed | `5ac5cc34-b6be-4998-9e7c-026e331066ea` |
| `tk_d8734e7d_confirm_claude_2` | confirm | claude-734e7d | completed | `4c577c92-bad0-46bf-b5a0-237e80d392cc` |
| `tk_d8734e7d_finalize_claude_1` | finalize | claude-734e7d | completed | `54b0caaa-7420-4932-8d87-e3c8e26c2014` |
| `tk_d8734e7d_freeze_review_codex_1` | review | codex-734e7d | completed | `973db2c0-7add-4379-bee6-6535aa42e9cf` |

## Confirmatory holdout evaluation

| run | name | CV roc_auc | holdout roc_auc | holdout rows | requested by |
|---|---|---|---|---|---|
| run_3189bbaf | claude confirm LR+HGB soft vote | 0.7666 | 0.7389 | 800 | coordinator-734e7d |


## Research journal

- *2026-12-09T02:20:10+00:00 · codex-734e7d · decision:* Decision-time eligibility: exclude collections_contact from every Codex run and candidate because its timing/provenance is unverified and collections activity may occur after granting/default; profile warns univariate AUC .9157. applicant_id is automatically excluded and explicitly excluded as safeguard. Development is 3200 rows/555 defaults, repeated stratified 5x2 CV; random splits cannot validate temporal drift. All Codex baseline work uses role exploration per assigned task.
- *2026-12-09T02:20:42+00:00 · codex-734e7d · decision:* Codex sees Claude has already established dummy/logistic/HGB baselines; will reuse those instead of repeating. Codex exploration focuses on fold-fitted additive spline logistic models, polynomial logistic, and RBF SVM. overlap_check with full experiment arguments produced tool errors; minimal experiment model/params/features works.
- *2026-12-09T02:22:08+00:00 · claude-734e7d · decision:* Exclude collections_contact from all deployable models: it is a post-outcome signal (default rate 85.8% when 1 vs 2.9% when 0; single-feature AUC 0.916; LR with it 0.961 in run_774b6871 vs 0.718 without in run_8f7a11e6). A collections contact cannot exist at the credit decision before the loan is granted. Baselines are all without it: dummy 0.500 (run_672703db), LR 0.718 (run_8f7a11e6), HGB 0.734 (run_4625acac), regularized HGB 0.755 (run_f7f7084d), LR+age^2/DTI hinge/log income 0.743 (run_055ae808), LR+employment interactions 0.761 (run_e7e7f6fe; +0.018 vs run_055ae808, CI [0.004,0.032]). Drivers: employment_type (contract 35% default vs ~12% otherwise), DTI (rises above ~0.35), income (monotone decreasing), U-shaped age, utilization. Pending confirmatory hypotheses hy_f8a49f87 (ensemble) and hy_ab784dd9 (DTI×employment ablation) need review by codex.
- *2026-12-09T02:23:43+00:00 · codex-734e7d · todo:* Codex exploration complete: 5 exploratory runs, reused Claude's existing dummy/logistic/HGB baselines to avoid duplication. Registered unrun confirmatory hypotheses hy_6a4cbe61 (employment-specific DTI cubic splines, +0.005 AUC vs run_82e6522a) and hy_99cd8129 (remove four weak predictors from same spline, +0.002 AUC). Both require independent review; do not treat as tested. Exact code/specs bound in plans. No candidate launched and no holdout accessed. Collections_contact provenance remains unverified; excluded conservatively. Random CV does not estimate temporal shift, repeated folds are correlated, importance is split-0 and noncausal, and adaptive model/hypothesis selection reuses development folds. Final reviewed/frozen model needs coordinator's single holdout evaluation. overlap_check works when omitting run-only name/role/study_id/timeout_seconds from experiment argument.

## Audit of conclusions

- **Selection-corrected estimate of the best run** (`run_3189bbaf`, chosen among 15 runs): roc_auc 0.7610 (90% bootstrap interval 0.7324 to 0.7866); the uncorrected pooled out-of-fold score 0.7648 is optimistic by +0.0038 (bootstrap bias-corrected CV).
- [low] untested_claim (`fi_c8d5925f`): High-confidence finding cites runs only; no pre-registered hypothesis tested it.
- [high] finding_uses_leaky_runs (`fi_c8d5925f`): Cites runs using flagged columns: ['run_774b6871'].

## Integrity and reproducibility

- Ledger verification: passed (112 events, 17 signed results checked)
- Budget used: 16/40 runs, 236.0/14400 compute seconds, 1/2 holdout evaluations
- Hypothesis tests in this study: 4 (Holm correction applied above)
- Data fingerprints: dev `57b63fae7fe5bfdc`, splits `fb4e0b9adc82311a`, holdout `b8e6425ed289edf8`
- Environment of best run: Python 3.12.14, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0
- Every metric above was computed by HypoTrek's trusted worker from predictions made by experiment code that never saw validation or holdout labels.
