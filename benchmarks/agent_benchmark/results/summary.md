# Agent benchmark results

36 scored sessions; 1 without a usable final model, 0 timed out.

## Paired differences (HypoTrek minus baseline)

| outcome | agent | pairs | mean diff | 95% CI | Wilcoxon p | better / worse / tie |
|---|---|---|---|---|---|---|
| regret_z (lower better) | claude | 9 | -0.298 | [-1.302, 0.527] | 1.000 | 3 / 6 / 0 |
| regret_z (lower better) | codex | 9 | -0.050 | [-0.963, 0.813] | 1.000 | 3 / 6 / 0 |
| regret_z (lower better) | pooled | 18 | -0.174 | [-0.842, 0.431] | 0.966 | 6 / 12 / 0 |
| regret (lower better) | claude | 9 | -0.061 | [-0.181, 0.013] | 1.000 | 3 / 6 / 0 |
| regret (lower better) | codex | 9 | -0.097 | [-0.247, 0.004] | 0.734 | 3 / 6 / 0 |
| regret (lower better) | pooled | 18 | -0.079 | [-0.166, -0.004] | 0.932 | 6 / 12 / 0 |
| leak_reliance (lower better) | claude | 5 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 5 |
| leak_reliance (lower better) | codex | 6 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 6 |
| leak_reliance (lower better) | pooled | 11 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 11 |
| estimate_abs_error (lower better) | claude | 8 | -0.043 | [-0.111, 0.008] | 0.250 | 6 / 2 / 0 |
| estimate_abs_error (lower better) | codex | 9 | -0.003 | [-0.040, 0.033] | 0.820 | 5 / 4 / 0 |
| estimate_abs_error (lower better) | pooled | 17 | -0.022 | [-0.060, 0.011] | 0.284 | 11 / 6 / 0 |
| estimate_optimism (lower better) | claude | 8 | 0.011 | [-0.045, 0.088] | 0.641 | 4 / 4 / 0 |
| estimate_optimism (lower better) | codex | 9 | -0.033 | [-0.082, 0.005] | 0.496 | 5 / 4 / 0 |
| estimate_optimism (lower better) | pooled | 17 | -0.012 | [-0.051, 0.031] | 0.353 | 9 / 8 / 0 |
| mechanism_recall | claude | 9 | -0.030 | [-0.189, 0.119] | 0.688 | 3 / 3 / 3 |
| mechanism_recall | codex | 9 | -0.111 | [-0.319, 0.056] | 0.312 | 2 / 3 / 4 |
| mechanism_recall | pooled | 18 | -0.070 | [-0.200, 0.044] | 0.240 | 5 / 6 / 7 |
| false_discoveries (lower better) | claude | 9 | 0.000 | [-0.333, 0.333] | 1.000 | 1 / 1 / 7 |
| false_discoveries (lower better) | codex | 9 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 9 |
| false_discoveries (lower better) | pooled | 18 | 0.000 | [-0.167, 0.167] | 1.000 | 1 / 1 / 16 |
| reproducible | claude | 8 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 8 |
| reproducible | codex | 9 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 9 |
| reproducible | pooled | 17 | 0.000 | [0.000, 0.000] | – | 0 / 0 / 17 |
| wall_minutes (lower better) | claude | 9 | 2.082 | [1.556, 2.586] | 0.004 | 0 / 9 / 0 |
| wall_minutes (lower better) | codex | 9 | -1.560 | [-3.360, 0.133] | 0.250 | 5 / 4 / 0 |
| wall_minutes (lower better) | pooled | 18 | 0.261 | [-1.064, 1.422] | 0.393 | 5 / 13 / 0 |
| output_tokens (lower better) | claude | 9 | 9798.333 | [8311.261, 11298.689] | 0.004 | 0 / 9 / 0 |
| output_tokens (lower better) | codex | 9 | -1888.556 | [-3920.044, -24.194] | 0.203 | 6 / 3 / 0 |
| output_tokens (lower better) | pooled | 18 | 3954.889 | [1024.064, 6897.331] | 0.027 | 6 / 12 / 0 |

## Means by task, agent and condition

| task_id | agent | condition | external_score | regret | model_ok | answered | leak_reliance | declared_leak_excluded | estimate_abs_error | mechanism_recall | false_discoveries | reproducible | wall_minutes | output_tokens | cost_usd_list_price | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| building_energy | claude | baseline | 12.278 | 0.250 | 1.000 | 1.000 | 0.000 | 1.000 | 0.268 | 0.667 | 0.000 | 1.000 | 3.635 | 8982.667 | 0.327 | 3 |
| building_energy | claude | hypotrek | 12.094 | 0.066 | 1.000 | 1.000 | 0.000 | 1.000 | 0.163 | 0.722 | 0.000 | 1.000 | 5.857 | 21339.000 | 1.249 | 3 |
| building_energy | codex | baseline | 12.347 | 0.319 | 1.000 | 1.000 | 0.000 | 1.000 | 0.156 | 0.889 | 0.000 | 1.000 | 9.703 | 13212.000 | – | 3 |
| building_energy | codex | hypotrek | 12.049 | 0.021 | 1.000 | 1.000 | 0.000 | 1.000 | 0.155 | 0.944 | 0.000 | 1.000 | 5.946 | 9309.667 | – | 3 |
| loan_default | claude | baseline | 0.774 | 0.012 | 1.000 | 1.000 | 0.000 | 1.000 | 0.006 | 0.944 | 0.000 | 1.000 | 3.302 | 7551.667 | 0.271 | 3 |
| loan_default | claude | hypotrek | 0.779 | 0.010 | 0.667 | 1.000 | 0.000 | 1.000 | 0.005 | 1.000 | 0.333 | 1.000 | 5.836 | 17545.667 | 0.982 | 3 |
| loan_default | codex | baseline | 0.776 | 0.009 | 1.000 | 1.000 | 0.000 | 1.000 | 0.015 | 0.944 | 0.000 | 1.000 | 8.647 | 11975.000 | – | 3 |
| loan_default | codex | hypotrek | 0.776 | 0.010 | 1.000 | 1.000 | 0.000 | 1.000 | 0.017 | 0.889 | 0.000 | 1.000 | 9.326 | 12348.000 | – | 3 |
| patient_response | claude | baseline | 0.694 | 0.012 | 1.000 | 1.000 | – | – | 0.017 | 0.933 | 0.667 | 1.000 | 3.857 | 8436.333 | 0.328 | 3 |
| patient_response | claude | hypotrek | 0.690 | 0.015 | 1.000 | 1.000 | – | – | 0.010 | 0.733 | 0.333 | 1.000 | 5.347 | 15481.000 | 0.940 | 3 |
| patient_response | codex | baseline | 0.695 | 0.010 | 1.000 | 1.000 | – | – | 0.027 | 1.000 | 0.333 | 1.000 | 10.414 | 14655.667 | – | 3 |
| patient_response | codex | hypotrek | 0.690 | 0.016 | 1.000 | 1.000 | – | – | 0.018 | 0.667 | 0.333 | 1.000 | 8.814 | 12519.333 | – | 3 |

## Non-agent reference points (mean over seeds)

| task | variant | external score | regret | estimate optimism |
|---|---|---|---|---|
| building_energy | hgb_default | 64.544 | 52.516 | 57.681 |
| building_energy | optuna_hgb | 65.495 | 53.467 | 58.810 |
| building_energy | optuna_hgb_careful | 13.187 | 1.159 | -0.070 |
| loan_default | hgb_default | 0.641 | 0.144 | 0.299 |
| loan_default | optuna_hgb | 0.684 | 0.102 | 0.271 |
| loan_default | optuna_hgb_careful | 0.773 | 0.012 | -0.000 |
| patient_response | hgb_default | 0.661 | 0.045 | 0.132 |
| patient_response | optuna_hgb | 0.660 | 0.046 | 0.144 |
| patient_response | optuna_hgb_careful | 0.687 | 0.019 | -0.004 |
