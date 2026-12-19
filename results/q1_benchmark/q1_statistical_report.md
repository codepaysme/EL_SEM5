# Q1-Scale Empirical & Statistical Benchmark Report

- **Unseen Datasets:** 22
- **Random Seeds per Dataset:** 5 (`[42, 101, 202, 303, 404]`)
- **Total HPO Studies:** 660 (each 20 trials x 3-fold CV = 39,600 model fits)

## Early Search Trial 5 (Best-So-Far CV Macro-F1)
- **Friedman Test:** $\chi^2 = 16.2086$, $p = 6.2732e-03$ | **Nemenyi CD ($\alpha=0.05$):** `1.6075`

| Method | Mean Score across 22 Datasets | Average Rank (1 = Best) |
| --- | :---: | :---: |
| `metahpo_c_noprune` | 0.7578 | 2.591 |
| `metahpo_beta0` | 0.7564 | 2.795 |
| `nn_meta_warmstart` | 0.7370 | 3.455 |
| `metahpo_c_pruned` | 0.7474 | 3.705 |
| `random_search` | 0.7471 | 4.227 |
| `optuna_tpe` | 0.7471 | 4.227 |

### Pairwise Wilcoxon Signed-Rank Tests (`metahpo_c_pruned` vs Others)
| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metahpo_c_pruned vs random_search | 0.0003 | 12 | 0 | 10 | 113.0000 | 0.6789 | 0.5227 | False |
| metahpo_c_pruned vs optuna_tpe | 0.0003 | 12 | 0 | 10 | 113.0000 | 0.6789 | 0.5227 | False |
| metahpo_c_pruned vs nn_meta_warmstart | 0.0104 | 12 | 0 | 10 | 114.0000 | 0.7024 | -0.2500 | False |
| metahpo_c_pruned vs metahpo_beta0 | -0.0090 | 6 | 3 | 13 | 33.0000 | 0.0126 | -0.9091 | False |
| metahpo_c_pruned vs metahpo_c_noprune | -0.0104 | 5 | 4 | 13 | 27.0000 | 0.0108 | -1.1136 | False |

## Mid Search Trial 10 (Best-So-Far CV Macro-F1)
- **Friedman Test:** $\chi^2 = 18.1754$, $p = 2.7344e-03$ | **Nemenyi CD ($\alpha=0.05$):** `1.6075`

| Method | Mean Score across 22 Datasets | Average Rank (1 = Best) |
| --- | :---: | :---: |
| `metahpo_c_noprune` | 0.7635 | 2.545 |
| `metahpo_beta0` | 0.7636 | 2.705 |
| `nn_meta_warmstart` | 0.7574 | 3.455 |
| `random_search` | 0.7582 | 4.023 |
| `optuna_tpe` | 0.7582 | 4.023 |
| `metahpo_c_pruned` | 0.7563 | 4.250 |

### Pairwise Wilcoxon Signed-Rank Tests (`metahpo_c_pruned` vs Others)
| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metahpo_c_pruned vs random_search | -0.0019 | 7 | 1 | 14 | 83.0000 | 0.2586 | -0.2273 | False |
| metahpo_c_pruned vs optuna_tpe | -0.0019 | 7 | 1 | 14 | 83.0000 | 0.2586 | -0.2273 | False |
| metahpo_c_pruned vs nn_meta_warmstart | -0.0011 | 9 | 0 | 13 | 107.0000 | 0.5446 | -0.7955 | False |
| metahpo_c_pruned vs metahpo_beta0 | -0.0073 | 6 | 3 | 13 | 37.0000 | 0.0196 | -1.5455 | False |
| metahpo_c_pruned vs metahpo_c_noprune | -0.0072 | 5 | 4 | 13 | 32.0000 | 0.0198 | -1.7045 | False |

## Final Trial 20 (Best CV Macro-F1)
- **Friedman Test:** $\chi^2 = 29.6433$, $p = 1.7334e-05$ | **Nemenyi CD ($\alpha=0.05$):** `1.6075`

| Method | Mean Score across 22 Datasets | Average Rank (1 = Best) |
| --- | :---: | :---: |
| `optuna_tpe` | 0.7719 | 2.705 |
| `metahpo_beta0` | 0.7714 | 2.773 |
| `metahpo_c_noprune` | 0.7712 | 3.023 |
| `nn_meta_warmstart` | 0.7710 | 3.205 |
| `metahpo_c_pruned` | 0.7657 | 4.227 |
| `random_search` | 0.7656 | 5.068 |

### Pairwise Wilcoxon Signed-Rank Tests (`metahpo_c_pruned` vs Others)
| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metahpo_c_pruned vs random_search | 0.0001 | 13 | 1 | 8 | 99.0000 | 0.5663 | 0.8409 | False |
| metahpo_c_pruned vs optuna_tpe | -0.0062 | 6 | 1 | 15 | 65.0000 | 0.0792 | -1.5227 | False |
| metahpo_c_pruned vs nn_meta_warmstart | -0.0053 | 6 | 1 | 15 | 66.0000 | 0.0853 | -1.0227 | False |
| metahpo_c_pruned vs metahpo_beta0 | -0.0058 | 6 | 1 | 15 | 52.0000 | 0.0273 | -1.4545 | False |
| metahpo_c_pruned vs metahpo_c_noprune | -0.0055 | 4 | 4 | 14 | 43.0000 | 0.0642 | -1.2045 | False |

## Held-Out Test Macro-F1
- **Friedman Test:** $\chi^2 = 4.3522$, $p = 4.9989e-01$ | **Nemenyi CD ($\alpha=0.05$):** `1.6075`

| Method | Mean Score across 22 Datasets | Average Rank (1 = Best) |
| --- | :---: | :---: |
| `metahpo_c_noprune` | 0.7731 | 3.023 |
| `metahpo_beta0` | 0.7724 | 3.250 |
| `optuna_tpe` | 0.7771 | 3.364 |
| `metahpo_c_pruned` | 0.7673 | 3.591 |
| `nn_meta_warmstart` | 0.7702 | 3.727 |
| `random_search` | 0.7719 | 4.045 |

### Pairwise Wilcoxon Signed-Rank Tests (`metahpo_c_pruned` vs Others)
| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metahpo_c_pruned vs random_search | -0.0046 | 13 | 0 | 9 | 111.0000 | 0.6327 | 0.4545 | False |
| metahpo_c_pruned vs optuna_tpe | -0.0098 | 10 | 0 | 12 | 100.0000 | 0.4060 | -0.2273 | False |
| metahpo_c_pruned vs nn_meta_warmstart | -0.0029 | 12 | 0 | 10 | 120.0000 | 0.8486 | 0.1364 | False |
| metahpo_c_pruned vs metahpo_beta0 | -0.0051 | 9 | 1 | 12 | 95.0000 | 0.4761 | -0.3409 | False |
| metahpo_c_pruned vs metahpo_c_noprune | -0.0059 | 7 | 3 | 12 | 63.0000 | 0.1978 | -0.5682 | False |

## Cross-Model Generalization: HistGradientBoostingClassifier (10 Datasets x 5 Seeds)
### HistGBDT Trial 5 CV Macro-F1
- **Friedman Test:** $\chi^2 = 0.0000$, $p = 1.0000e+00$ | **Nemenyi CD ($\alpha=0.05$):** `1.0481`
  - `hgb_random_search`: Mean = 0.7361, Avg Rank = 2.000
  - `hgb_optuna_tpe`: Mean = 0.7361, Avg Rank = 2.000
  - `hgb_metahpo_c_pruned`: Mean = 0.7376, Avg Rank = 2.000

| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hgb_metahpo_c_pruned vs hgb_random_search | 0.0015 | 5 | 0 | 5 | 22.0000 | 0.6250 | 0.0000 | False |
| hgb_metahpo_c_pruned vs hgb_optuna_tpe | 0.0015 | 5 | 0 | 5 | 22.0000 | 0.6250 | 0.0000 | False |

### HistGBDT Held-Out Test Macro-F1
- **Friedman Test:** $\chi^2 = 0.8000$, $p = 6.7032e-01$ | **Nemenyi CD ($\alpha=0.05$):** `1.0481`
  - `hgb_optuna_tpe`: Mean = 0.7628, Avg Rank = 1.800
  - `hgb_metahpo_c_pruned`: Mean = 0.7563, Avg Rank = 2.000
  - `hgb_random_search`: Mean = 0.7582, Avg Rank = 2.200

| comparison | mean_diff | wins | ties | losses | wilcoxon_stat | p_value | rank_diff | exceeds_nemenyi_cd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hgb_metahpo_c_pruned vs hgb_random_search | -0.0019 | 5 | 0 | 5 | 25.0000 | 0.8457 | 0.2000 | False |
| hgb_metahpo_c_pruned vs hgb_optuna_tpe | -0.0065 | 5 | 0 | 5 | 23.0000 | 0.6953 | -0.2000 | False |
