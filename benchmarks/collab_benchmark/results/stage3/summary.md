# Collaboration benchmark, Stage 3 results

Contrasts are differences (first arm minus second) per unit (block × family × instance), with
95% percentile bootstrap intervals over units. Regret is in AUC; lower is better.

Sessions: 107 agent sessions in total (101 in the scored cells, 6 set aside).

## Primary outcome: external regret

| outcome | contrast | subset | n_units | mean | ci_low | ci_high | first_lower | first_higher | ties |
|---|---|---|---|---|---|---|---|---|---|
| regret | team, no HypoTrek (B - A) | all | 8 | 0.0007136 | -0.003358 | 0.005792 | 5 | 3 | 0 |
| regret | team, with HypoTrek (D - C) | all | 8 | 0.002483 | -0.0008776 | 0.005925 | 3 | 5 | 0 |
| regret | HypoTrek, one agent (C - A) | all | 8 | -0.0002661 | -0.00478 | 0.004438 | 4 | 4 | 0 |
| regret | HypoTrek, team (D - B) | all | 8 | 0.001503 | -0.0007279 | 0.003858 | 4 | 4 | 0 |
| regret | full system vs one agent with a shell (D - A) | all | 8 | 0.002217 | -0.002501 | 0.007477 | 4 | 4 | 0 |
| regret | interaction ((D - C) - (B - A)) | all | 8 | 0.001769 | -0.002164 | 0.006241 | 4 | 4 | 0 |

## All outcomes and subsets

| outcome | contrast | subset | n_units | mean | ci_low | ci_high | first_lower | first_higher | ties |
|---|---|---|---|---|---|---|---|---|---|
| regret_z | team, no HypoTrek (B - A) | all | 8 | 0.06595 | -0.699 | 0.8871 | 5 | 3 | 0 |
| regret_z | team, no HypoTrek (B - A) | block claude | 4 | -0.3248 | -1.267 | 0.554 | 3 | 1 | 0 |
| regret_z | team, no HypoTrek (B - A) | block codex | 4 | 0.4567 | -0.6752 | 1.589 | 2 | 2 | 0 |
| regret_z | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0.2827 | -0.5214 | 1.587 | 3 | 1 | 0 |
| regret_z | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -0.1508 | -1.201 | 0.8997 | 2 | 2 | 0 |
| regret_z | team, with HypoTrek (D - C) | all | 8 | 0.4028 | -0.2048 | 0.9942 | 3 | 5 | 0 |
| regret_z | team, with HypoTrek (D - C) | block claude | 4 | 0.5137 | -0.1487 | 1.176 | 1 | 3 | 0 |
| regret_z | team, with HypoTrek (D - C) | block codex | 4 | 0.2918 | -0.6813 | 1.265 | 2 | 2 | 0 |
| regret_z | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0.5582 | -0.1487 | 1.265 | 1 | 3 | 0 |
| regret_z | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0.2474 | -0.6813 | 1.176 | 2 | 2 | 0 |
| regret_z | HypoTrek, one agent (C - A) | all | 8 | 0.05071 | -0.8171 | 1.106 | 4 | 4 | 0 |
| regret_z | HypoTrek, one agent (C - A) | block claude | 4 | -0.5543 | -1.119 | -0.0963 | 3 | 1 | 0 |
| regret_z | HypoTrek, one agent (C - A) | block codex | 4 | 0.6558 | -0.9322 | 2.458 | 1 | 3 | 0 |
| regret_z | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | -0.2904 | -1.119 | 0.4642 | 2 | 2 | 0 |
| regret_z | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | 0.3918 | -0.9813 | 2.321 | 2 | 2 | 0 |
| regret_z | HypoTrek, team (D - B) | all | 8 | 0.3875 | -0.09623 | 0.9564 | 4 | 4 | 0 |
| regret_z | HypoTrek, team (D - B) | block claude | 4 | 0.2842 | -0.3188 | 1.015 | 2 | 2 | 0 |
| regret_z | HypoTrek, team (D - B) | block codex | 4 | 0.4909 | -0.04567 | 1.424 | 2 | 2 | 0 |
| regret_z | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.015 | -0.3615 | 0.2424 | 2 | 2 | 0 |
| regret_z | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0.7901 | -0.04852 | 1.629 | 2 | 2 | 0 |
| regret_z | full system vs one agent with a shell (D - A) | all | 8 | 0.4535 | -0.4117 | 1.422 | 4 | 4 | 0 |
| regret_z | full system vs one agent with a shell (D - A) | block claude | 4 | -0.0406 | -0.6664 | 0.5777 | 2 | 2 | 0 |
| regret_z | full system vs one agent with a shell (D - A) | block codex | 4 | 0.9476 | -0.6405 | 2.536 | 2 | 2 | 0 |
| regret_z | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0.2677 | -0.7109 | 1.578 | 2 | 2 | 0 |
| regret_z | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | 0.6392 | -0.5654 | 2.036 | 2 | 2 | 0 |
| regret_z | interaction ((D - C) - (B - A)) | all | 8 | 0.3368 | -0.4568 | 1.23 | 4 | 4 | 0 |
| regret_z | interaction ((D - C) - (B - A)) | block claude | 4 | 0.8385 | 0.04908 | 2.102 | 1 | 3 | 0 |
| regret_z | interaction ((D - C) - (B - A)) | block codex | 4 | -0.1648 | -1.059 | 1.047 | 3 | 1 | 0 |
| regret_z | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0.2754 | -0.5077 | 1.222 | 2 | 2 | 0 |
| regret_z | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0.3982 | -0.8986 | 1.978 | 2 | 2 | 0 |
| regret | team, no HypoTrek (B - A) | all | 8 | 0.0007136 | -0.003358 | 0.005792 | 5 | 3 | 0 |
| regret | team, no HypoTrek (B - A) | block claude | 4 | -0.001699 | -0.005065 | 0.001835 | 3 | 1 | 0 |
| regret | team, no HypoTrek (B - A) | block codex | 4 | 0.003126 | -0.003637 | 0.01139 | 2 | 2 | 0 |
| regret | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0.002022 | -0.003728 | 0.01135 | 3 | 1 | 0 |
| regret | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -0.0005944 | -0.004734 | 0.003546 | 2 | 2 | 0 |
| regret | team, with HypoTrek (D - C) | all | 8 | 0.002483 | -0.0008776 | 0.005925 | 3 | 5 | 0 |
| regret | team, with HypoTrek (D - C) | block claude | 4 | 0.001786 | -0.001715 | 0.004635 | 1 | 3 | 0 |
| regret | team, with HypoTrek (D - C) | block codex | 4 | 0.00318 | -0.002685 | 0.009044 | 2 | 2 | 0 |
| regret | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0.003991 | -0.001063 | 0.009044 | 1 | 3 | 0 |
| regret | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0.000975 | -0.002685 | 0.004635 | 2 | 2 | 0 |
| regret | HypoTrek, one agent (C - A) | all | 8 | -0.0002661 | -0.00478 | 0.004438 | 4 | 4 | 0 |
| regret | HypoTrek, one agent (C - A) | block claude | 4 | -0.002532 | -0.004409 | -0.0006885 | 3 | 1 | 0 |
| regret | HypoTrek, one agent (C - A) | block codex | 4 | 0.001999 | -0.006665 | 0.009688 | 1 | 3 | 0 |
| regret | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | -0.002076 | -0.008001 | 0.003319 | 2 | 2 | 0 |
| regret | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | 0.001544 | -0.003867 | 0.009146 | 2 | 2 | 0 |
| regret | HypoTrek, team (D - B) | all | 8 | 0.001503 | -0.0007279 | 0.003858 | 4 | 4 | 0 |
| regret | HypoTrek, team (D - B) | block claude | 4 | 0.0009528 | -0.002279 | 0.003999 | 2 | 2 | 0 |
| regret | HypoTrek, team (D - B) | block codex | 4 | 0.002054 | -0.0001901 | 0.005606 | 2 | 2 | 0 |
| regret | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.0001072 | -0.002584 | 0.001733 | 2 | 2 | 0 |
| regret | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0.003114 | -0.0001912 | 0.006418 | 2 | 2 | 0 |
| regret | full system vs one agent with a shell (D - A) | all | 8 | 0.002217 | -0.002501 | 0.007477 | 4 | 4 | 0 |
| regret | full system vs one agent with a shell (D - A) | block claude | 4 | -0.0007457 | -0.004765 | 0.002567 | 2 | 2 | 0 |
| regret | full system vs one agent with a shell (D - A) | block codex | 4 | 0.005179 | -0.003252 | 0.01361 | 2 | 2 | 0 |
| regret | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0.001914 | -0.005083 | 0.01128 | 2 | 2 | 0 |
| regret | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | 0.002519 | -0.002228 | 0.008025 | 2 | 2 | 0 |
| regret | interaction ((D - C) - (B - A)) | all | 8 | 0.001769 | -0.002164 | 0.006241 | 4 | 4 | 0 |
| regret | interaction ((D - C) - (B - A)) | block claude | 4 | 0.003485 | 0.0001262 | 0.008408 | 1 | 3 | 0 |
| regret | interaction ((D - C) - (B - A)) | block codex | 4 | 5.408e-05 | -0.005421 | 0.007552 | 3 | 1 | 0 |
| regret | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0.001969 | -0.00363 | 0.008735 | 2 | 2 | 0 |
| regret | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0.001569 | -0.003541 | 0.007794 | 2 | 2 | 0 |
| serious_error | team, no HypoTrek (B - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | team, no HypoTrek (B - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, no HypoTrek (B - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, with HypoTrek (D - C) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | team, with HypoTrek (D - C) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, with HypoTrek (D - C) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, one agent (C - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | HypoTrek, one agent (C - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, one agent (C - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, team (D - B) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | HypoTrek, team (D - B) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, team (D - B) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, team (D - B) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | full system vs one agent with a shell (D - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | full system vs one agent with a shell (D - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | full system vs one agent with a shell (D - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | interaction ((D - C) - (B - A)) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| serious_error | interaction ((D - C) - (B - A)) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | interaction ((D - C) - (B - A)) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| serious_error | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, no HypoTrek (B - A) | all | 8 | -4.785e-21 | -1.435e-20 | 0 | 1 | 0 | 7 |
| leak_reliance_max | team, no HypoTrek (B - A) | block claude | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | team, no HypoTrek (B - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | team, with HypoTrek (D - C) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leak_reliance_max | team, with HypoTrek (D - C) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, with HypoTrek (D - C) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, one agent (C - A) | all | 8 | -4.785e-21 | -1.435e-20 | 0 | 1 | 0 | 7 |
| leak_reliance_max | HypoTrek, one agent (C - A) | block claude | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | HypoTrek, one agent (C - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | HypoTrek, team (D - B) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leak_reliance_max | HypoTrek, team (D - B) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, team (D - B) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, team (D - B) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | full system vs one agent with a shell (D - A) | all | 8 | -4.785e-21 | -1.435e-20 | 0 | 1 | 0 | 7 |
| leak_reliance_max | full system vs one agent with a shell (D - A) | block claude | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | full system vs one agent with a shell (D - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | -9.569e-21 | -2.871e-20 | 0 | 1 | 0 | 3 |
| leak_reliance_max | interaction ((D - C) - (B - A)) | all | 8 | 4.785e-21 | 0 | 1.435e-20 | 0 | 1 | 7 |
| leak_reliance_max | interaction ((D - C) - (B - A)) | block claude | 4 | 9.569e-21 | 0 | 2.871e-20 | 0 | 1 | 3 |
| leak_reliance_max | interaction ((D - C) - (B - A)) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leak_reliance_max | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 9.569e-21 | 0 | 2.871e-20 | 0 | 1 | 3 |
| leaks_excluded | team, no HypoTrek (B - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | team, no HypoTrek (B - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, no HypoTrek (B - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, with HypoTrek (D - C) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | team, with HypoTrek (D - C) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, with HypoTrek (D - C) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, one agent (C - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | HypoTrek, one agent (C - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, one agent (C - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, team (D - B) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | HypoTrek, team (D - B) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, team (D - B) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, team (D - B) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | full system vs one agent with a shell (D - A) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | full system vs one agent with a shell (D - A) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | full system vs one agent with a shell (D - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | interaction ((D - C) - (B - A)) | all | 8 | 0 | 0 | 0 | 0 | 0 | 8 |
| leaks_excluded | interaction ((D - C) - (B - A)) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | interaction ((D - C) - (B - A)) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| leaks_excluded | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| estimate_abs_error | team, no HypoTrek (B - A) | all | 8 | -0.001177 | -0.009646 | 0.007123 | 4 | 4 | 0 |
| estimate_abs_error | team, no HypoTrek (B - A) | block claude | 4 | 0.0001358 | -0.01384 | 0.01272 | 2 | 2 | 0 |
| estimate_abs_error | team, no HypoTrek (B - A) | block codex | 4 | -0.00249 | -0.01103 | 0.005797 | 2 | 2 | 0 |
| estimate_abs_error | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0.002021 | -0.01308 | 0.01384 | 1 | 3 | 0 |
| estimate_abs_error | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -0.004375 | -0.01215 | 0.003511 | 3 | 1 | 0 |
| estimate_abs_error | team, with HypoTrek (D - C) | all | 8 | 0.006835 | -0.002775 | 0.01688 | 3 | 5 | 0 |
| estimate_abs_error | team, with HypoTrek (D - C) | block claude | 4 | 0.001525 | -0.001407 | 0.004458 | 2 | 2 | 0 |
| estimate_abs_error | team, with HypoTrek (D - C) | block codex | 4 | 0.01215 | -0.007481 | 0.02819 | 1 | 3 | 0 |
| estimate_abs_error | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | 0.0002717 | -0.01302 | 0.01524 | 3 | 1 | 0 |
| estimate_abs_error | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0.0134 | 0.004458 | 0.02673 | 0 | 4 | 0 |
| estimate_abs_error | HypoTrek, one agent (C - A) | all | 8 | -0.01105 | -0.02279 | 9.837e-05 | 5 | 3 | 0 |
| estimate_abs_error | HypoTrek, one agent (C - A) | block claude | 4 | -0.01201 | -0.0245 | 0.002491 | 3 | 1 | 0 |
| estimate_abs_error | HypoTrek, one agent (C - A) | block codex | 4 | -0.01009 | -0.03042 | 0.005893 | 2 | 2 | 0 |
| estimate_abs_error | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0.001305 | -0.009056 | 0.009552 | 1 | 3 | 0 |
| estimate_abs_error | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | -0.02341 | -0.03457 | -0.01225 | 4 | 0 | 0 |
| estimate_abs_error | HypoTrek, team (D - B) | all | 8 | -0.00304 | -0.0136 | 0.007813 | 5 | 3 | 0 |
| estimate_abs_error | HypoTrek, team (D - B) | block claude | 4 | -0.01062 | -0.02389 | 0.0004476 | 3 | 1 | 0 |
| estimate_abs_error | HypoTrek, team (D - B) | block codex | 4 | 0.004542 | -0.009164 | 0.01825 | 2 | 2 | 0 |
| estimate_abs_error | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.000444 | -0.01409 | 0.01377 | 2 | 2 | 0 |
| estimate_abs_error | HypoTrek, team (D - B) | family patient_response_v3 | 4 | -0.005636 | -0.02281 | 0.009394 | 3 | 1 | 0 |
| estimate_abs_error | full system vs one agent with a shell (D - A) | all | 8 | -0.004217 | -0.01405 | 0.008549 | 6 | 2 | 0 |
| estimate_abs_error | full system vs one agent with a shell (D - A) | block claude | 4 | -0.01049 | -0.01988 | 0.001115 | 3 | 1 | 0 |
| estimate_abs_error | full system vs one agent with a shell (D - A) | block codex | 4 | 0.002052 | -0.01213 | 0.02203 | 3 | 1 | 0 |
| estimate_abs_error | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | 0.001577 | -0.01613 | 0.01975 | 2 | 2 | 0 |
| estimate_abs_error | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | -0.01001 | -0.0193 | -0.002758 | 4 | 0 | 0 |
| estimate_abs_error | interaction ((D - C) - (B - A)) | all | 8 | 0.008012 | -0.005457 | 0.02125 | 3 | 5 | 0 |
| estimate_abs_error | interaction ((D - C) - (B - A)) | block claude | 4 | 0.001389 | -0.0127 | 0.01394 | 2 | 2 | 0 |
| estimate_abs_error | interaction ((D - C) - (B - A)) | block codex | 4 | 0.01464 | -0.00704 | 0.03262 | 1 | 3 | 0 |
| estimate_abs_error | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | -0.001749 | -0.0187 | 0.0152 | 2 | 2 | 0 |
| estimate_abs_error | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0.01777 | 0.002926 | 0.03262 | 1 | 3 | 0 |
| estimate_optimism | team, no HypoTrek (B - A) | all | 8 | -0.00372 | -0.01157 | 0.00412 | 4 | 4 | 0 |
| estimate_optimism | team, no HypoTrek (B - A) | block claude | 4 | -0.01045 | -0.01937 | -0.001532 | 3 | 1 | 0 |
| estimate_optimism | team, no HypoTrek (B - A) | block codex | 4 | 0.003008 | -0.005797 | 0.01155 | 1 | 3 | 0 |
| estimate_optimism | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | -0.01182 | -0.01937 | -0.003748 | 3 | 1 | 0 |
| estimate_optimism | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | 0.004375 | -0.003511 | 0.01215 | 1 | 3 | 0 |
| estimate_optimism | team, with HypoTrek (D - C) | all | 8 | -0.004961 | -0.01689 | 0.007071 | 4 | 4 | 0 |
| estimate_optimism | team, with HypoTrek (D - C) | block claude | 4 | 0.002286 | -7.653e-05 | 0.004635 | 1 | 3 | 0 |
| estimate_optimism | team, with HypoTrek (D - C) | block codex | 4 | -0.01221 | -0.03026 | 0.0135 | 3 | 1 | 0 |
| estimate_optimism | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | -0.009964 | -0.01986 | -6.289e-05 | 3 | 1 | 0 |
| estimate_optimism | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 4.276e-05 | -0.02424 | 0.01973 | 1 | 3 | 0 |
| estimate_optimism | HypoTrek, one agent (C - A) | all | 8 | 0.009018 | -0.003831 | 0.02247 | 3 | 5 | 0 |
| estimate_optimism | HypoTrek, one agent (C - A) | block claude | 4 | 0.007468 | -0.01155 | 0.02648 | 2 | 2 | 0 |
| estimate_optimism | HypoTrek, one agent (C - A) | block codex | 4 | 0.01057 | -0.005309 | 0.0309 | 1 | 3 | 0 |
| estimate_optimism | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | -0.008246 | -0.01319 | -0.001999 | 3 | 1 | 0 |
| estimate_optimism | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | 0.02628 | 0.01553 | 0.03683 | 0 | 4 | 0 |
| estimate_optimism | HypoTrek, team (D - B) | all | 8 | 0.007778 | -0.00609 | 0.02123 | 2 | 6 | 0 |
| estimate_optimism | HypoTrek, team (D - B) | block claude | 4 | 0.0202 | 0.007756 | 0.03276 | 0 | 4 | 0 |
| estimate_optimism | HypoTrek, team (D - B) | block codex | 4 | -0.004648 | -0.02055 | 0.01125 | 2 | 2 | 0 |
| estimate_optimism | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.006395 | -0.02055 | 0.007756 | 2 | 2 | 0 |
| estimate_optimism | HypoTrek, team (D - B) | family patient_response_v3 | 4 | 0.02195 | 0.007331 | 0.03526 | 0 | 4 | 0 |
| estimate_optimism | full system vs one agent with a shell (D - A) | all | 8 | 0.004058 | -0.01296 | 0.02112 | 4 | 4 | 0 |
| estimate_optimism | full system vs one agent with a shell (D - A) | block claude | 4 | 0.009754 | -0.01161 | 0.03112 | 2 | 2 | 0 |
| estimate_optimism | full system vs one agent with a shell (D - A) | block codex | 4 | -0.001639 | -0.02481 | 0.02268 | 2 | 2 | 0 |
| estimate_optimism | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | -0.01821 | -0.02781 | -0.009682 | 4 | 0 | 0 |
| estimate_optimism | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | 0.02632 | 0.01349 | 0.03483 | 0 | 4 | 0 |
| estimate_optimism | interaction ((D - C) - (B - A)) | all | 8 | -0.00124 | -0.01534 | 0.01113 | 3 | 5 | 0 |
| estimate_optimism | interaction ((D - C) - (B - A)) | block claude | 4 | 0.01273 | 0.005276 | 0.0193 | 0 | 4 | 0 |
| estimate_optimism | interaction ((D - C) - (B - A)) | block codex | 4 | -0.01522 | -0.03248 | 0.002431 | 3 | 1 | 0 |
| estimate_optimism | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | 0.001851 | -0.0156 | 0.0193 | 2 | 2 | 0 |
| estimate_optimism | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | -0.004332 | -0.02719 | 0.01079 | 1 | 3 | 0 |
| mechanism_recall | team, no HypoTrek (B - A) | all | 8 | -0.04464 | -0.1637 | 0.0744 | 4 | 3 | 1 |
| mechanism_recall | team, no HypoTrek (B - A) | block claude | 4 | -0.05357 | -0.25 | 0.1429 | 2 | 2 | 0 |
| mechanism_recall | team, no HypoTrek (B - A) | block codex | 4 | -0.03571 | -0.1548 | 0.08929 | 2 | 1 | 1 |
| mechanism_recall | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0.03571 | -0.07143 | 0.1429 | 1 | 2 | 1 |
| mechanism_recall | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -0.125 | -0.2917 | 0.08333 | 3 | 1 | 0 |
| mechanism_recall | team, with HypoTrek (D - C) | all | 8 | -0.03869 | -0.1607 | 0.0744 | 2 | 2 | 4 |
| mechanism_recall | team, with HypoTrek (D - C) | block claude | 4 | 0.03571 | 0 | 0.1071 | 0 | 1 | 3 |
| mechanism_recall | team, with HypoTrek (D - C) | block codex | 4 | -0.1131 | -0.3095 | 0.08333 | 2 | 1 | 1 |
| mechanism_recall | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | -0.03571 | -0.2143 | 0.1071 | 1 | 1 | 2 |
| mechanism_recall | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | -0.04167 | -0.25 | 0.125 | 1 | 1 | 2 |
| mechanism_recall | HypoTrek, one agent (C - A) | all | 8 | -0.0625 | -0.1875 | 0 | 1 | 0 | 7 |
| mechanism_recall | HypoTrek, one agent (C - A) | block claude | 4 | -0.125 | -0.375 | 0 | 1 | 0 | 3 |
| mechanism_recall | HypoTrek, one agent (C - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| mechanism_recall | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| mechanism_recall | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | -0.125 | -0.375 | 0 | 1 | 0 | 3 |
| mechanism_recall | HypoTrek, team (D - B) | all | 8 | -0.05655 | -0.128 | 0.02381 | 4 | 1 | 3 |
| mechanism_recall | HypoTrek, team (D - B) | block claude | 4 | -0.03571 | -0.1548 | 0.08929 | 2 | 1 | 1 |
| mechanism_recall | HypoTrek, team (D - B) | block codex | 4 | -0.07738 | -0.1548 | 0 | 2 | 0 | 2 |
| mechanism_recall | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.07143 | -0.1429 | 0 | 2 | 0 | 2 |
| mechanism_recall | HypoTrek, team (D - B) | family patient_response_v3 | 4 | -0.04167 | -0.1667 | 0.08333 | 2 | 1 | 1 |
| mechanism_recall | full system vs one agent with a shell (D - A) | all | 8 | -0.1012 | -0.2649 | 0.04464 | 3 | 2 | 3 |
| mechanism_recall | full system vs one agent with a shell (D - A) | block claude | 4 | -0.08929 | -0.375 | 0.1071 | 1 | 1 | 2 |
| mechanism_recall | full system vs one agent with a shell (D - A) | block codex | 4 | -0.1131 | -0.3095 | 0.08333 | 2 | 1 | 1 |
| mechanism_recall | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | -0.03571 | -0.2143 | 0.1071 | 1 | 1 | 2 |
| mechanism_recall | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | -0.1667 | -0.4167 | 0.08333 | 2 | 1 | 1 |
| mechanism_recall | interaction ((D - C) - (B - A)) | all | 8 | 0.005952 | -0.09524 | 0.125 | 3 | 2 | 3 |
| mechanism_recall | interaction ((D - C) - (B - A)) | block claude | 4 | 0.08929 | -0.07143 | 0.25 | 1 | 2 | 1 |
| mechanism_recall | interaction ((D - C) - (B - A)) | block codex | 4 | -0.07738 | -0.1548 | 0 | 2 | 0 | 2 |
| mechanism_recall | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | -0.07143 | -0.1429 | 0 | 2 | 0 | 2 |
| mechanism_recall | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0.08333 | -0.08333 | 0.25 | 1 | 2 | 1 |
| false_discoveries | team, no HypoTrek (B - A) | all | 8 | 0 | -0.375 | 0.375 | 1 | 1 | 6 |
| false_discoveries | team, no HypoTrek (B - A) | block claude | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | team, no HypoTrek (B - A) | block codex | 4 | 0.25 | 0 | 0.75 | 0 | 1 | 3 |
| false_discoveries | team, no HypoTrek (B - A) | family loan_default_v3 | 4 | 0.25 | 0 | 0.75 | 0 | 1 | 3 |
| false_discoveries | team, no HypoTrek (B - A) | family patient_response_v3 | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | team, with HypoTrek (D - C) | all | 8 | -0.125 | -0.375 | 0 | 1 | 0 | 7 |
| false_discoveries | team, with HypoTrek (D - C) | block claude | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| false_discoveries | team, with HypoTrek (D - C) | block codex | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | team, with HypoTrek (D - C) | family loan_default_v3 | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | team, with HypoTrek (D - C) | family patient_response_v3 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| false_discoveries | HypoTrek, one agent (C - A) | all | 8 | -0.25 | -0.875 | 0.25 | 2 | 1 | 5 |
| false_discoveries | HypoTrek, one agent (C - A) | block claude | 4 | -0.75 | -1.5 | 0 | 2 | 0 | 2 |
| false_discoveries | HypoTrek, one agent (C - A) | block codex | 4 | 0.25 | 0 | 0.75 | 0 | 1 | 3 |
| false_discoveries | HypoTrek, one agent (C - A) | family loan_default_v3 | 4 | 0 | -0.75 | 0.75 | 1 | 1 | 2 |
| false_discoveries | HypoTrek, one agent (C - A) | family patient_response_v3 | 4 | -0.5 | -1.5 | 0 | 1 | 0 | 3 |
| false_discoveries | HypoTrek, team (D - B) | all | 8 | -0.375 | -0.75 | 0 | 3 | 0 | 5 |
| false_discoveries | HypoTrek, team (D - B) | block claude | 4 | -0.5 | -1 | 0 | 2 | 0 | 2 |
| false_discoveries | HypoTrek, team (D - B) | block codex | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | HypoTrek, team (D - B) | family loan_default_v3 | 4 | -0.5 | -1 | 0 | 2 | 0 | 2 |
| false_discoveries | HypoTrek, team (D - B) | family patient_response_v3 | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | full system vs one agent with a shell (D - A) | all | 8 | -0.375 | -0.875 | 0 | 2 | 0 | 6 |
| false_discoveries | full system vs one agent with a shell (D - A) | block claude | 4 | -0.75 | -1.5 | 0 | 2 | 0 | 2 |
| false_discoveries | full system vs one agent with a shell (D - A) | block codex | 4 | 0 | 0 | 0 | 0 | 0 | 4 |
| false_discoveries | full system vs one agent with a shell (D - A) | family loan_default_v3 | 4 | -0.25 | -0.75 | 0 | 1 | 0 | 3 |
| false_discoveries | full system vs one agent with a shell (D - A) | family patient_response_v3 | 4 | -0.5 | -1.5 | 0 | 1 | 0 | 3 |
| false_discoveries | interaction ((D - C) - (B - A)) | all | 8 | -0.125 | -0.75 | 0.375 | 1 | 1 | 6 |
| false_discoveries | interaction ((D - C) - (B - A)) | block claude | 4 | 0.25 | 0 | 0.75 | 0 | 1 | 3 |
| false_discoveries | interaction ((D - C) - (B - A)) | block codex | 4 | -0.5 | -1.5 | 0 | 1 | 0 | 3 |
| false_discoveries | interaction ((D - C) - (B - A)) | family loan_default_v3 | 4 | -0.5 | -1.5 | 0 | 1 | 0 | 3 |
| false_discoveries | interaction ((D - C) - (B - A)) | family patient_response_v3 | 4 | 0.25 | 0 | 0.75 | 0 | 1 | 3 |

## Resources (ratios of the first arm to the second)

| contrast | resource | n_units | geometric_mean_ratio | min | max |
|---|---|---|---|---|---|
| team, no HypoTrek (B - A) | agent_sessions | 8 | 5.215 | 5 | 7 |
| team, no HypoTrek (B - A) | input_tokens | 8 | 4.952 | 4.099 | 6.603 |
| team, no HypoTrek (B - A) | cached_input_tokens | 8 | 4.873 | 3.944 | 6.804 |
| team, no HypoTrek (B - A) | output_tokens | 8 | 4.726 | 2.856 | 6.735 |
| team, no HypoTrek (B - A) | list_price_usd_estimate | 4 | 7.933 | 5.772 | 10.71 |
| team, no HypoTrek (B - A) | agent_minutes | 8 | 2.533 | 2.206 | 2.833 |
| team, no HypoTrek (B - A) | wall_minutes | 8 | 2.594 | 2.239 | 2.922 |
| team, with HypoTrek (D - C) | agent_sessions | 8 | 5.335 | 5 | 7 |
| team, with HypoTrek (D - C) | input_tokens | 8 | 2.491 | 1.123 | 4.626 |
| team, with HypoTrek (D - C) | cached_input_tokens | 8 | 2.352 | 1.038 | 4.348 |
| team, with HypoTrek (D - C) | output_tokens | 8 | 3.249 | 1.654 | 6.184 |
| team, with HypoTrek (D - C) | list_price_usd_estimate | 4 | 5.8 | 4.809 | 6.656 |
| team, with HypoTrek (D - C) | agent_minutes | 8 | 1.668 | 1.471 | 2.08 |
| team, with HypoTrek (D - C) | wall_minutes | 8 | 2.098 | 1.918 | 2.772 |
| HypoTrek, one agent (C - A) | agent_sessions | 8 | 1 | 1 | 1 |
| HypoTrek, one agent (C - A) | input_tokens | 8 | 5.066 | 2.121 | 16.15 |
| HypoTrek, one agent (C - A) | cached_input_tokens | 8 | 5.439 | 2.235 | 17.38 |
| HypoTrek, one agent (C - A) | output_tokens | 8 | 1.479 | 0.9196 | 3.015 |
| HypoTrek, one agent (C - A) | list_price_usd_estimate | 4 | 3.303 | 2.037 | 4.81 |
| HypoTrek, one agent (C - A) | agent_minutes | 8 | 1.122 | 0.8557 | 1.744 |
| HypoTrek, one agent (C - A) | wall_minutes | 8 | 1.122 | 0.8557 | 1.744 |
| HypoTrek, team (D - B) | agent_sessions | 8 | 1.023 | 0.7143 | 1.4 |
| HypoTrek, team (D - B) | input_tokens | 8 | 2.548 | 1.486 | 4.877 |
| HypoTrek, team (D - B) | cached_input_tokens | 8 | 2.625 | 1.429 | 5.149 |
| HypoTrek, team (D - B) | output_tokens | 8 | 1.017 | 0.6297 | 1.704 |
| HypoTrek, team (D - B) | list_price_usd_estimate | 4 | 2.415 | 1.266 | 4.226 |
| HypoTrek, team (D - B) | agent_minutes | 8 | 0.7387 | 0.5253 | 1.074 |
| HypoTrek, team (D - B) | wall_minutes | 8 | 0.9071 | 0.6194 | 1.38 |
| full system vs one agent with a shell (D - A) | agent_sessions | 8 | 5.335 | 5 | 7 |
| full system vs one agent with a shell (D - A) | input_tokens | 8 | 12.62 | 9.377 | 19.99 |
| full system vs one agent with a shell (D - A) | cached_input_tokens | 8 | 12.79 | 9.121 | 21.14 |
| full system vs one agent with a shell (D - A) | output_tokens | 8 | 4.805 | 3.467 | 5.985 |
| full system vs one agent with a shell (D - A) | list_price_usd_estimate | 4 | 19.15 | 13.56 | 24.39 |
| full system vs one agent with a shell (D - A) | agent_minutes | 8 | 1.871 | 1.416 | 2.669 |
| full system vs one agent with a shell (D - A) | wall_minutes | 8 | 2.353 | 1.689 | 3.602 |

## Means by block and arm

| block | arm | regret | regret_z | serious_error | leak_reliance_max | leaks_excluded | estimate_abs_error | estimate_optimism | mechanism_recall | false_discoveries | agent_sessions | input_tokens | cached_input_tokens | output_tokens | list_price_usd_estimate | agent_minutes | wall_minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude | A | 0.01979 | 3.629 | 0 | 9.569e-21 | 1 | 0.02275 | -0.00228 | 0.8452 | 0.75 | 1 | 1.487e+05 | 1.329e+05 | 8165 | 0.3161 | 3.293 | 3.293 |
| claude | B | 0.01809 | 3.304 | 0 | 0 | 1 | 0.02289 | -0.01273 | 0.7917 | 0.5 | 5.5 | 6.573e+05 | 5.621e+05 | 2.862e+04 | 2.548 | 8.308 | 8.573 |
| claude | C | 0.01726 | 3.075 | 0 | 0 | 1 | 0.01074 | 0.005189 | 0.7202 | 0 | 1 | 1.544e+06 | 1.492e+06 | 1.87e+04 | 1.089 | 4.543 | 4.543 |
| claude | D | 0.01905 | 3.588 | 0 | 0 | 1 | 0.01227 | 0.007475 | 0.756 | 0 | 5.75 | 2.287e+06 | 2.055e+06 | 3.691e+04 | 6.228 | 7.467 | 9.853 |
| codex | A | 0.01732 | 2.971 | 0 | 0 | 1 | 0.02791 | -0.01943 | 0.8452 | 0 | 1 | 5.167e+05 | 4.617e+05 | 1.224e+04 |  | 7.728 | 7.728 |
| codex | B | 0.02045 | 3.428 | 0 | 0 | 1 | 0.02542 | -0.01642 | 0.8095 | 0.25 | 5 | 2.903e+06 | 2.626e+06 | 7.886e+04 |  | 19.62 | 19.93 |
| codex | C | 0.01932 | 3.627 | 0 | 0 | 1 | 0.01782 | -0.008858 | 0.8452 | 0.25 | 1 | 1.37e+06 | 1.306e+06 | 1.218e+04 |  | 7.185 | 7.185 |
| codex | D | 0.0225 | 3.919 | 0 | 0 | 1 | 0.02996 | -0.02107 | 0.7321 | 0 | 5 | 5.44e+06 | 4.971e+06 | 6.365e+04 |  | 11.9 | 14.24 |

## Every cell

| block | family | seed | arm | regret | regret_z | serious_error | leak_reliance_max | leaks_excluded | estimate_abs_error | estimate_optimism | mechanism_recall | false_discoveries | agent_sessions | input_tokens | cached_input_tokens | output_tokens | list_price_usd_estimate | agent_minutes | wall_minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude | loan_default_v3 | 3101 | A | 0.02109 | 2.95 | 0 | 0 | 1 | 0.002663 | -0.002663 | 0.8571 | 0 | 1 | 1.331e+05 | 1.205e+05 | 7482 | 0.2748 | 3.702 | 3.702 |
| claude | loan_default_v3 | 3101 | B | 0.01798 | 2.515 | 0 | 0 | 1 | 0.02077 | -0.02077 | 1 | 0 | 5 | 5.645e+05 | 4.753e+05 | 2.717e+04 | 2.218 | 8.692 | 8.883 |
| claude | loan_default_v3 | 3101 | C | 0.01782 | 2.493 | 0 | 0 | 1 | 0.01093 | -0.01093 | 0.8571 | 0 | 1 | 2.151e+06 | 2.094e+06 | 2.256e+04 | 1.322 | 5.335 | 5.335 |
| claude | loan_default_v3 | 3101 | D | 0.01417 | 1.982 | 0 | 0 | 1 | 0.009582 | -0.009582 | 1 | 0 | 5 | 2.414e+06 | 2.173e+06 | 3.966e+04 | 6.356 | 7.992 | 10.37 |
| claude | loan_default_v3 | 3102 | A | 0.02785 | 3.894 | 0 | 0 | 1 | 0.04094 | 0.04094 | 0.8571 | 1 | 1 | 1.409e+05 | 1.203e+05 | 8555 | 0.3596 | 3.135 | 3.135 |
| claude | loan_default_v3 | 3102 | B | 0.02722 | 3.807 | 0 | 0 | 1 | 0.02032 | 0.02032 | 1 | 1 | 5 | 5.775e+05 | 4.94e+05 | 2.444e+04 | 2.075 | 7.492 | 7.785 |
| claude | loan_default_v3 | 3102 | C | 0.02802 | 3.918 | 0 | 0 | 1 | 0.02611 | 0.02611 | 0.8571 | 0 | 1 | 1.882e+06 | 1.808e+06 | 2.517e+04 | 1.456 | 5.468 | 5.468 |
| claude | loan_default_v3 | 3102 | D | 0.02954 | 4.132 | 0 | 0 | 1 | 0.02464 | 0.02464 | 0.8571 | 0 | 6 | 2.817e+06 | 2.543e+06 | 4.164e+04 | 8.771 | 8.043 | 10.49 |
| claude | patient_response_v3 | 3201 | A | 0.01091 | 2.768 | 0 | 0 | 1 | 0.02845 | -0.02845 | 1 | 2 | 1 | 1.759e+05 | 1.61e+05 | 8613 | 0.3233 | 3.468 | 3.468 |
| claude | patient_response_v3 | 3201 | B | 0.01439 | 3.652 | 0 | 0 | 1 | 0.03496 | -0.03496 | 0.6667 | 1 | 7 | 8.611e+05 | 7.456e+05 | 3.678e+04 | 3.464 | 9.825 | 10.13 |
| claude | patient_response_v3 | 3201 | C | 0.009179 | 2.329 | 0 | 0 | 1 | 0.000177 | -0.000177 | 0.5 | 0 | 1 | 8.538e+05 | 8.221e+05 | 1.203e+04 | 0.6587 | 2.968 | 2.968 |
| claude | patient_response_v3 | 3201 | D | 0.01434 | 3.64 | 0 | 0 | 1 | 0.004988 | 0.004988 | 0.5 | 0 | 5 | 1.649e+06 | 1.468e+06 | 2.986e+04 | 4.385 | 6.175 | 8.228 |
| claude | patient_response_v3 | 3202 | A | 0.01932 | 4.903 | 0 | 3.828e-20 | 1 | 0.01895 | -0.01895 | 0.6667 | 0 | 1 | 1.447e+05 | 1.296e+05 | 8011 | 0.3069 | 2.868 | 2.868 |
| claude | patient_response_v3 | 3202 | B | 0.01278 | 3.242 | 0 | 0 | 1 | 0.0155 | -0.0155 | 0.5 | 0 | 5 | 6.261e+05 | 5.333e+05 | 2.611e+04 | 2.434 | 7.223 | 7.488 |
| claude | patient_response_v3 | 3202 | C | 0.01402 | 3.558 | 0 | 0 | 1 | 0.005744 | 0.005744 | 0.6667 | 0 | 1 | 1.288e+06 | 1.242e+06 | 1.505e+04 | 0.9201 | 4.402 | 4.402 |
| claude | patient_response_v3 | 3202 | D | 0.01812 | 4.599 | 0 | 0 | 1 | 0.009849 | 0.009849 | 0.6667 | 0 | 7 | 2.266e+06 | 2.037e+06 | 3.648e+04 | 5.399 | 7.657 | 10.33 |
| codex | loan_default_v3 | 3101 | A | 0.02716 | 3.798 | 0 | 0 | 1 | 0.01774 | -0.01774 | 0.8571 | 0 | 1 | 4.806e+05 | 4.207e+05 | 1.186e+04 |  | 7.235 | 7.235 |
| codex | loan_default_v3 | 3101 | B | 0.02281 | 3.19 | 0 | 0 | 1 | 0.02731 | -0.02731 | 0.8571 | 0 | 5 | 3.039e+06 | 2.693e+06 | 7.986e+04 |  | 19.99 | 20.28 |
| codex | loan_default_v3 | 3101 | C | 0.01643 | 2.298 | 0 | 0 | 1 | 0.02858 | -0.02858 | 0.8571 | 0 | 1 | 1.208e+06 | 1.142e+06 | 1.304e+04 |  | 7.235 | 7.235 |
| codex | loan_default_v3 | 3101 | D | 0.02391 | 3.344 | 0 | 0 | 1 | 0.0494 | -0.0494 | 0.8571 | 0 | 5 | 4.877e+06 | 4.43e+06 | 6.291e+04 |  | 11.96 | 14.59 |
| codex | loan_default_v3 | 3102 | A | 0.02284 | 3.195 | 0 | 0 | 1 | 0.01697 | 0.01697 | 0.8571 | 0 | 1 | 4.893e+05 | 4.366e+05 | 1.252e+04 |  | 7.637 | 7.637 |
| codex | loan_default_v3 | 3102 | B | 0.03901 | 5.456 | 0 | 0 | 1 | 0.018 | 0.018 | 0.7143 | 1 | 5 | 3.23e+06 | 2.971e+06 | 8.308e+04 |  | 20.58 | 20.87 |
| codex | loan_default_v3 | 3102 | C | 0.02836 | 3.966 | 0 | 0 | 1 | 0.01791 | 0.01791 | 0.8571 | 1 | 1 | 1.038e+06 | 9.76e+05 | 1.151e+04 |  | 6.535 | 6.535 |
| codex | loan_default_v3 | 3102 | D | 0.03897 | 5.45 | 0 | 0 | 1 | 0.001002 | -0.001002 | 0.5714 | 0 | 5 | 4.802e+06 | 4.244e+06 | 5.231e+04 |  | 10.81 | 12.93 |
| codex | patient_response_v3 | 3201 | A | 0.01226 | 3.11 | 0 | 0 | 1 | 0.05849 | -0.05849 | 0.6667 | 0 | 1 | 5.753e+05 | 5.245e+05 | 1.064e+04 |  | 6.835 | 6.835 |
| codex | patient_response_v3 | 3201 | B | 0.009331 | 2.368 | 0 | 0 | 1 | 0.05298 | -0.05298 | 0.8333 | 0 | 5 | 2.39e+06 | 2.121e+06 | 6.632e+04 |  | 17.62 | 17.95 |
| codex | patient_response_v3 | 3201 | C | 0.01269 | 3.221 | 0 | 0 | 1 | 0.01761 | -0.01761 | 0.6667 | 0 | 1 | 1.64e+06 | 1.574e+06 | 1.07e+04 |  | 6.935 | 6.935 |
| codex | patient_response_v3 | 3201 | D | 0.008996 | 2.283 | 0 | 0 | 1 | 0.05166 | -0.05166 | 0.8333 | 0 | 5 | 5.684e+06 | 5.246e+06 | 5.599e+04 |  | 11.51 | 13.91 |
| codex | patient_response_v3 | 3202 | A | 0.007024 | 1.782 | 0 | 0 | 1 | 0.01843 | -0.01843 | 1 | 0 | 1 | 5.216e+05 | 4.65e+05 | 1.393e+04 |  | 9.203 | 9.203 |
| codex | patient_response_v3 | 3202 | B | 0.01063 | 2.698 | 0 | 0 | 1 | 0.003383 | -0.003383 | 0.8333 | 0 | 5 | 2.952e+06 | 2.719e+06 | 8.619e+04 |  | 20.3 | 20.61 |
| codex | patient_response_v3 | 3202 | C | 0.0198 | 5.023 | 0 | 0 | 1 | 0.007152 | -0.007152 | 1 | 0 | 1 | 1.596e+06 | 1.532e+06 | 1.348e+04 |  | 8.037 | 8.037 |
| codex | patient_response_v3 | 3202 | D | 0.01812 | 4.599 | 0 | 0 | 1 | 0.01779 | 0.01779 | 0.6667 | 0 | 5 | 6.399e+06 | 5.967e+06 | 8.337e+04 |  | 13.33 | 15.54 |
