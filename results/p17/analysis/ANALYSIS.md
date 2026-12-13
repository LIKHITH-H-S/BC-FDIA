# Step 10 — Analysis of the completed 312-configuration experiment

Source: `results/p17/matrix/runs/*.json` — 312 configurations, 1248 method runs, seeds [100, 101, 102], one shared held-out test set (`6858fe5811c68cef…`). 276 primary configurations and 36 attacker-majority configurations held separately.

- analysis only: no run file, model, definition or metric was modified or recomputed
- confusion matrices are never averaged; pooled counts are explicit sums
- the 36 attacker-majority configurations appear only under the stress heading
- no method is declared best outside what the computed numbers support

Primary test scope: **balanced** — balanced = 150 held-out original records + 150 derived attack records; accuracy is interpretable because the classes are balanced.

## Analysis A — Overall primary comparison

All 276 primary configurations, balanced scope.

| Method | Accuracy | Precision | Recall | F1 | F1 min | F1 median | F1 max |
|---|---|---|---|---|---|---|---|
| Centralized MLP | 0.7874 ± 0.0415 | 0.9323 ± 0.0352 | 0.6220 ± 0.0938 | **0.7406 ± 0.0752** | 0.4058 | 0.7725 | 0.8015 |
| Standard FedAvg | 0.7627 ± 0.0515 | 0.9492 ± 0.0742 | 0.5716 ± 0.1209 | **0.7003 ± 0.0845** | 0.5000 | 0.7310 | 0.8000 |
| FedAvg + Trust | 0.7725 ± 0.0395 | 0.9631 ± 0.0255 | 0.5694 ± 0.0936 | **0.7095 ± 0.0750** | 0.5000 | 0.7295 | 0.8000 |
| Full Proposed | 0.7895 ± 0.0276 | 0.9518 ± 0.0207 | 0.6114 ± 0.0667 | **0.7414 ± 0.0520** | 0.5000 | 0.7555 | 0.7985 |

### By seed (mean F1)

| Seed | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 100 | 92 | 0.7489 | 0.7089 | 0.7292 | 0.7681 |
| 101 | 92 | 0.7181 | 0.6837 | 0.6931 | 0.7223 |
| 102 | 92 | 0.7549 | 0.7082 | 0.7062 | 0.7340 |

### Pooled confusion counts (sums, not averages)

Micro metrics weight every test record equally; the macro means above weight every configuration equally. Both are reported; neither replaces the other.

| Method | TP | FP | FN | TN | micro-Acc | micro-Prec | micro-Rec | micro-F1 |
|---|---|---|---|---|---|---|---|---|
| Centralized MLP | 25750 | 1955 | 15650 | 39445 | 0.7874 | 0.9294 | 0.6220 | 0.7452 |
| Standard FedAvg | 23665 | 1913 | 17735 | 39487 | 0.7627 | 0.9252 | 0.5716 | 0.7066 |
| FedAvg + Trust | 23572 | 1009 | 17828 | 40391 | 0.7725 | 0.9590 | 0.5694 | 0.7145 |
| Full Proposed | 25311 | 1342 | 16089 | 40058 | 0.7895 | 0.9496 | 0.6114 | 0.7439 |

### Robustness across the other test scopes (mean F1)

| Scope | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|
| full | 0.7504 | 0.7038 | 0.7074 | 0.7407 |
| original | n/a | n/a | n/a | n/a |
| derived_attack | 0.7577 | 0.7108 | 0.7112 | 0.7458 |

`original` holds only the 150 held-out clean records, so it contains no positives: recall and F1 are undefined there and are reported as such rather than as zero.

## Analysis B — Pairwise method differences

Test: Wilcoxon signed-rank on paired differences (two-sided, zero_method='pratt').

Why paired: all four methods share one configuration: the same records, split, partition, attack realisation, attacker ids and held-out test set, verified by a common test-set digest, so only the aggregation rule differs.

Assumptions and limits:
- the signed-rank test assumes paired observations and a symmetric distribution of differences; it does not assume normality
- the 276 configurations are NOT independent: three differ only by seed, and all 312 share one 1,000-record dataset and one fixed 150-record test split, so p-values are optimistic and are reported beside a cell-level version with the seeds collapsed
- metrics are bounded in [0, 1] and can tie exactly; ties are counted and kept in the ranking rather than dropped
- a p-value speaks to consistency of sign, not to the size of the difference; the mean and median differences are the practical quantities

### proposed − fedavg (n = 276 configurations)

| Metric | Mean diff | Median diff | SD | Better % | Tied % | Worse % | Wilcoxon p | rank-biserial r | Cliff's δ |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | +0.0268 | +0.0067 | 0.0488 | 61.6 | 11.2 | 27.2 | 3.701e-16 | +0.619 | +0.344 |
| precision | +0.0027 | -0.0016 | 0.0719 | 37.3 | 7.2 | 55.4 | 1.031e-04 | -0.283 | -0.181 |
| recall | +0.0398 | +0.0067 | 0.1072 | 52.2 | 10.1 | 37.7 | 5.018e-07 | +0.395 | +0.145 |
| f1 | +0.0412 | +0.0076 | 0.0748 | 62.3 | 6.5 | 31.2 | 5.167e-14 | +0.552 | +0.312 |

### proposed − fedavg_trust (n = 276 configurations)

| Metric | Mean diff | Median diff | SD | Better % | Tied % | Worse % | Wilcoxon p | rank-biserial r | Cliff's δ |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | +0.0170 | +0.0033 | 0.0305 | 59.1 | 14.9 | 26.1 | 4.268e-15 | +0.615 | +0.330 |
| precision | -0.0112 | -0.0008 | 0.0209 | 26.4 | 13.8 | 59.8 | 1.021e-13 | -0.570 | -0.333 |
| recall | +0.0420 | +0.0067 | 0.0717 | 54.3 | 17.0 | 28.6 | 2.427e-13 | +0.609 | +0.257 |
| f1 | +0.0320 | +0.0051 | 0.0577 | 59.4 | 11.6 | 29.0 | 3.315e-14 | +0.583 | +0.304 |

### proposed − centralized (n = 276 configurations)

| Metric | Mean diff | Median diff | SD | Better % | Tied % | Worse % | Wilcoxon p | rank-biserial r | Cliff's δ |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | +0.0021 | -0.0067 | 0.0498 | 32.6 | 6.5 | 60.9 | 1.198e-02 | -0.158 | -0.283 |
| precision | +0.0196 | +0.0223 | 0.0400 | 69.2 | 1.8 | 29.0 | 2.643e-14 | +0.533 | +0.402 |
| recall | -0.0106 | -0.0267 | 0.1151 | 27.9 | 4.0 | 68.1 | 1.066e-05 | -0.297 | -0.402 |
| f1 | +0.0008 | -0.0118 | 0.0907 | 33.3 | 1.1 | 65.6 | 4.831e-04 | -0.241 | -0.322 |

### Cell level, three seeds collapsed to one mean (n = 92 units)

| Comparison | Metric | Mean diff | Median diff | Better % | Worse % | Wilcoxon p | Cliff's δ |
|---|---|---|---|---|---|---|---|
| proposed − fedavg | accuracy | +0.0268 | +0.0139 | 68.5 | 27.2 | 2.345e-08 | +0.413 |
| proposed − fedavg | precision | +0.0027 | -0.0030 | 39.1 | 59.8 | 1.024e-01 | -0.207 |
| proposed − fedavg | recall | +0.0398 | +0.0133 | 57.6 | 40.2 | 6.062e-04 | +0.174 |
| proposed − fedavg | f1 | +0.0412 | +0.0212 | 69.6 | 29.3 | 1.791e-07 | +0.402 |
| proposed − fedavg_trust | accuracy | +0.0170 | +0.0056 | 65.2 | 26.1 | 7.269e-08 | +0.391 |
| proposed − fedavg_trust | precision | -0.0112 | -0.0066 | 28.3 | 69.6 | 6.144e-08 | -0.413 |
| proposed − fedavg_trust | recall | +0.0420 | +0.0178 | 62.0 | 31.5 | 8.395e-07 | +0.304 |
| proposed − fedavg_trust | f1 | +0.0320 | +0.0114 | 67.4 | 32.6 | 2.691e-07 | +0.348 |
| proposed − centralized | accuracy | +0.0021 | -0.0067 | 43.5 | 56.5 | 6.195e-01 | -0.130 |
| proposed − centralized | precision | +0.0196 | +0.0194 | 75.0 | 25.0 | 8.969e-11 | +0.500 |
| proposed − centralized | recall | -0.0106 | -0.0222 | 32.6 | 67.4 | 7.170e-02 | -0.348 |
| proposed − centralized | f1 | +0.0008 | -0.0136 | 40.2 | 59.8 | 3.342e-01 | -0.196 |

## Analysis C — Scenario analysis

### By scenario (mean F1)

| Scenario | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| A_single | 24 | 0.7504 | 0.7345 | 0.7434 | 0.7426 |
| B_independent | 72 | 0.7051 | 0.6866 | 0.7089 | 0.7418 |
| C_coordinated | 18 | 0.7798 | 0.7448 | 0.7390 | 0.7356 |
| C_sub | 18 | 0.7820 | 0.7443 | 0.7350 | 0.7333 |
| D_on_off | 72 | 0.7134 | 0.6199 | 0.6386 | 0.7344 |
| E_stealthy | 72 | 0.7799 | 0.7608 | 0.7560 | 0.7513 |

### By scenario and attacker fraction (mean F1)

| Scenario @ fraction | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| B_independent@0.20 | 24 | 0.7349 | 0.7003 | 0.7169 | 0.7366 |
| B_independent@0.30 | 24 | 0.7041 | 0.6873 | 0.7123 | 0.7401 |
| B_independent@0.40 | 24 | 0.6764 | 0.6723 | 0.6976 | 0.7487 |
| D_on_off@0.20 | 24 | 0.7373 | 0.6787 | 0.6887 | 0.7375 |
| D_on_off@0.30 | 24 | 0.7050 | 0.6071 | 0.6335 | 0.7325 |
| D_on_off@0.40 | 24 | 0.6978 | 0.5738 | 0.5934 | 0.7331 |
| E_stealthy@0.20 | 24 | 0.7826 | 0.7596 | 0.7547 | 0.7467 |
| E_stealthy@0.30 | 24 | 0.7788 | 0.7598 | 0.7555 | 0.7534 |
| E_stealthy@0.40 | 24 | 0.7784 | 0.7630 | 0.7578 | 0.7539 |

### By attacker fraction, swept scenarios pooled (mean F1)

| Fraction | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 0.20 | 72 | 0.7516 | 0.7128 | 0.7201 | 0.7402 |
| 0.30 | 72 | 0.7293 | 0.6847 | 0.7004 | 0.7420 |
| 0.40 | 72 | 0.7176 | 0.6697 | 0.6829 | 0.7452 |

Pinned scenarios, where a fraction does not apply:
- `A_single`: attacker count pinned at 1 by the scenario definition
- `C_coordinated`: attacker count pinned at 4
- `C_sub`: attacker count pinned at 3

### By scenario (mean accuracy)

| Scenario | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| A_single | 24 | 0.7883 | 0.7628 | 0.7901 | 0.7900 |
| B_independent | 72 | 0.7662 | 0.7478 | 0.7717 | 0.7892 |
| C_coordinated | 18 | 0.8096 | 0.7919 | 0.7898 | 0.7876 |
| C_sub | 18 | 0.8117 | 0.7922 | 0.7872 | 0.7861 |
| D_on_off | 72 | 0.7745 | 0.7260 | 0.7351 | 0.7858 |
| E_stealthy | 72 | 0.8095 | 0.7996 | 0.7969 | 0.7946 |

### By scenario (mean precision)

| Scenario | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| A_single | 24 | 0.9102 | 0.8841 | 0.9528 | 0.9547 |
| B_independent | 72 | 0.9322 | 0.9370 | 0.9638 | 0.9472 |
| C_coordinated | 18 | 0.9250 | 0.9503 | 0.9618 | 0.9611 |
| C_sub | 18 | 0.9284 | 0.9553 | 0.9615 | 0.9611 |
| D_on_off | 72 | 0.9512 | 0.9884 | 0.9852 | 0.9554 |
| E_stealthy | 72 | 0.9236 | 0.9420 | 0.9445 | 0.9474 |

### By scenario (mean recall)

| Scenario | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| A_single | 24 | 0.6408 | 0.6558 | 0.6114 | 0.6097 |
| B_independent | 72 | 0.5752 | 0.5654 | 0.5667 | 0.6146 |
| C_coordinated | 18 | 0.6744 | 0.6185 | 0.6056 | 0.6015 |
| C_sub | 18 | 0.6759 | 0.6152 | 0.6000 | 0.5978 |
| D_on_off | 72 | 0.5826 | 0.4592 | 0.4790 | 0.6010 |
| E_stealthy | 72 | 0.6753 | 0.6396 | 0.6318 | 0.6249 |

## Analysis D — Client-count scaling

### Mean accuracy by client count

| K | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 10 | 72 | 0.7999 | 0.7788 | 0.7818 | 0.7964 |
| 15 | 72 | 0.7827 | 0.7670 | 0.7740 | 0.7943 |
| 20 | 72 | 0.7943 | 0.7444 | 0.7453 | 0.7632 |
| 5 | 60 | 0.7697 | 0.7603 | 0.7921 | 0.8068 |

### Mean precision by client count

| K | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 10 | 72 | 0.9379 | 0.9607 | 0.9621 | 0.9483 |
| 15 | 72 | 0.9331 | 0.9557 | 0.9608 | 0.9509 |
| 20 | 72 | 0.9349 | 0.9752 | 0.9774 | 0.9666 |
| 5 | 60 | 0.9214 | 0.8961 | 0.9499 | 0.9396 |

### Mean recall by client count

| K | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 10 | 72 | 0.6443 | 0.5847 | 0.5891 | 0.6279 |
| 15 | 72 | 0.6102 | 0.5656 | 0.5730 | 0.6212 |
| 20 | 72 | 0.6356 | 0.5049 | 0.5044 | 0.5477 |
| 5 | 60 | 0.5930 | 0.6432 | 0.6194 | 0.6562 |

### Mean f1 by client count

| K | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 10 | 72 | 0.7614 | 0.7210 | 0.7265 | 0.7545 |
| 15 | 72 | 0.7314 | 0.7026 | 0.7136 | 0.7509 |
| 20 | 72 | 0.7521 | 0.6553 | 0.6579 | 0.6931 |
| 5 | 60 | 0.7130 | 0.7265 | 0.7460 | 0.7725 |

K = 5 carries 60 rather than 72 primary configurations because `C_coordinated` and `C_sub` at K = 5 are attacker-majority and are held in the stress set.

## Analysis E — IID vs non-IID

### Mean accuracy by partition

| Partition | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| iid | 138 | 0.7908 | 0.7619 | 0.7705 | 0.7882 |
| non_iid | 138 | 0.7839 | 0.7635 | 0.7745 | 0.7907 |

### Mean precision by partition

| Partition | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| iid | 138 | 0.9345 | 0.9599 | 0.9648 | 0.9536 |
| non_iid | 138 | 0.9301 | 0.9384 | 0.9614 | 0.9501 |

### Mean recall by partition

| Partition | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| iid | 138 | 0.6273 | 0.5547 | 0.5644 | 0.6077 |
| non_iid | 138 | 0.6167 | 0.5885 | 0.5743 | 0.6150 |

### Mean f1 by partition

| Partition | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| iid | 138 | 0.7462 | 0.6924 | 0.7053 | 0.7381 |
| non_iid | 138 | 0.7351 | 0.7081 | 0.7137 | 0.7448 |

### Change from IID to non-IID

| Method | ΔF1 | ΔAccuracy | ΔPrecision | ΔRecall | Paired ΔF1 (mean) | Paired ΔF1 (median) | Degraded % of 138 pairs |
|---|---|---|---|---|---|---|---|
| Centralized MLP | -0.0111 | -0.0069 | -0.0044 | -0.0106 | -0.0111 | +0.0004 | 45.7 |
| Standard FedAvg | +0.0157 | +0.0016 | -0.0216 | +0.0338 | +0.0157 | +0.0096 | 37.0 |
| FedAvg + Trust | +0.0084 | +0.0039 | -0.0035 | +0.0100 | +0.0084 | +0.0017 | 44.2 |
| Full Proposed | +0.0067 | +0.0025 | -0.0034 | +0.0073 | +0.0067 | +0.0003 | 48.6 |

Pairs are the same (scenario, fraction, K, seed) run under both partitions.

## Analysis F — GNN client-level performance

These are client-level maliciousness metrics over client-rounds; they are never combined with the record-level fdia metrics and no other method produces them.

### Overall, primary configurations

| Metric | Mean ± sd | Min | Median | Max | n | Undefined |
|---|---|---|---|---|---|---|
| accuracy | 0.7802 ± 0.1077 | 0.4933 | 0.7942 | 1.0000 | 276 | 0 |
| precision | 0.6773 ± 0.2683 | 0.0000 | 0.7273 | 1.0000 | 262 | 14 |
| recall | 0.4797 ± 0.3445 | 0.0000 | 0.4925 | 1.0000 | 276 | 0 |
| f1 | 0.5100 ± 0.2843 | 0.0000 | 0.5827 | 1.0000 | 262 | 14 |

F1 read as 0 where the detector flagged nobody: **0.4841**. Silent-detector configurations: **14** (5.1%) — these have tp = fp = 0, so precision is 0/0.

### By scenario

| Scenario | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| A_single | 24 | 0.9366 | 0.7444 | 1.0000 | 0.8357 | 0.8357 | 0 |
| B_independent | 72 | 0.7953 | 0.7168 | 0.6177 | 0.6223 | 0.6223 | 0 |
| C_coordinated | 18 | 0.7406 | 0.4396 | 0.1056 | 0.1524 | 0.1185 | 4 |
| C_sub | 18 | 0.7975 | 0.3482 | 0.0988 | 0.1514 | 0.1177 | 4 |
| D_on_off | 72 | 0.7812 | 0.7579 | 0.5389 | 0.6017 | 0.6017 | 0 |
| E_stealthy | 72 | 0.7175 | 0.6420 | 0.2979 | 0.3208 | 0.2940 | 6 |

### By attacker fraction (swept scenarios)

| Fraction | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| 0.20 | 72 | 0.8209 | 0.6438 | 0.4865 | 0.4903 | 0.4699 | 3 |
| 0.30 | 72 | 0.7586 | 0.7283 | 0.4828 | 0.5349 | 0.5201 | 2 |
| 0.40 | 72 | 0.7144 | 0.7486 | 0.4852 | 0.5356 | 0.5281 | 1 |

### By client count

| K | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| 10 | 72 | 0.7905 | 0.6824 | 0.4728 | 0.5276 | 0.5276 | 0 |
| 15 | 72 | 0.7858 | 0.7171 | 0.3501 | 0.4277 | 0.3980 | 5 |
| 20 | 72 | 0.7954 | 0.7192 | 0.3216 | 0.4228 | 0.3700 | 9 |
| 5 | 60 | 0.7428 | 0.5827 | 0.8333 | 0.6721 | 0.6721 | 0 |

### By partition

| Partition | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| iid | 138 | 0.7850 | 0.7371 | 0.4856 | 0.5494 | 0.4977 | 13 |
| non_iid | 138 | 0.7754 | 0.6227 | 0.4738 | 0.4740 | 0.4705 | 1 |

### By attacker share

| Share | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| <=05% | 6 | 0.9814 | 0.7871 | 1.0000 | 0.8652 | 0.8652 | 0 |
| <=07% | 6 | 0.9826 | 0.8540 | 1.0000 | 0.9078 | 0.9078 | 0 |
| <=10% | 6 | 0.9633 | 0.7733 | 1.0000 | 0.8619 | 0.8619 | 0 |
| <=15% | 6 | 0.8472 | 0.3922 | 0.0111 | 0.0402 | 0.0201 | 3 |
| <=20% | 90 | 0.8174 | 0.6072 | 0.4575 | 0.4566 | 0.4261 | 6 |
| <=27% | 6 | 0.7356 | 0.5245 | 0.0222 | 0.0597 | 0.0398 | 2 |
| <=30% | 42 | 0.7746 | 0.6951 | 0.3798 | 0.4657 | 0.4547 | 1 |
| <=33% | 18 | 0.7527 | 0.7880 | 0.3437 | 0.4469 | 0.4221 | 1 |
| <=40% | 96 | 0.7148 | 0.7030 | 0.5302 | 0.5515 | 0.5458 | 1 |

### Degenerate stress analysis — the 36 attacker-majority configurations

| Set | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| overall | 36 | 0.5047 | 0.6682 | 0.3610 | 0.4257 | 0.3784 | 4 |

| Scenario | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| C_coordinated | 6 | 0.4244 | 0.7116 | 0.4778 | 0.5436 | 0.5436 | 0 |
| C_sub | 6 | 0.6400 | 0.6972 | 0.7204 | 0.6921 | 0.6921 | 0 |
| F_majority | 24 | 0.4909 | 0.6465 | 0.2420 | 0.3104 | 0.2587 | 4 |

| K | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| 10 | 6 | 0.5056 | 0.7932 | 0.1926 | 0.2437 | 0.2437 | 0 |
| 15 | 6 | 0.4070 | 0.4350 | 0.0327 | 0.0694 | 0.0579 | 1 |
| 20 | 6 | 0.4111 | 0.6042 | 0.0222 | 0.0821 | 0.0411 | 3 |
| 5 | 18 | 0.5681 | 0.7020 | 0.6395 | 0.6426 | 0.6426 | 0 |

Complete collapse (F1 = 0): **2 of 36** — `F_majority_f60_K15_iid_s100`, `F_majority_f60_K20_non_iid_s100`. Zero recall in 6.

Attacker share against client-level F1 across all 312 configurations: Spearman ρ = **-0.021**, p = 7.155e-01. F1 read as 0 where the detector flagged no client, so no configuration is dropped from the association. A monotone association across configurations; the attacker share is a design dimension of the matrix, not a randomised treatment, and correlation here is not a causal claim.

## Analysis G — Trust and aggregation behaviour

Source: the stored Proposed client_rounds: 30 rounds x K clients per configuration.

S_k = t_k (1 - p_k) and alpha_k = s_k / sum_j s_j hold exactly in every stored client-round; the correlations below describe how the recorded quantities move together within a round and are not causal claims -- the relationship between s and alpha is the normalisation itself, an identity, not an empirical finding.

### Primary configurations

Client-rounds: 76860 honest, 29340 attacker.

| Quantity | Honest mean ± sd | Attacker mean ± sd | Difference | Cohen's d | Mann–Whitney p |
|---|---|---|---|---|---|
| `T` | 0.09183 ± 0.00851 | 0.07909 ± 0.02518 | +0.01274 | +0.844 | 0.00e+00 |
| `p_malicious` | 0.35127 ± 0.14048 | 0.56958 ± 0.28411 | -0.21831 | -1.141 | 0.00e+00 |
| `S_k` | 0.05993 ± 0.01550 | 0.03878 ± 0.02679 | +0.02115 | +1.097 | 0.00e+00 |
| `alpha_k` | 0.08761 ± 0.06221 | 0.05269 ± 0.04548 | +0.03492 | +0.601 | 0.00e+00 |

| Within-round correlation | Mean | sd | Min | Max | Rounds |
|---|---|---|---|---|---|
| T_vs_S | +0.7932 | 0.1989 | -0.9147 | +1.0000 | 8280 |
| P_vs_S | -0.9391 | 0.0951 | -1.0000 | +0.7363 | 8280 |
| S_vs_alpha | +1.0000 | 0.0000 | +1.0000 | +1.0000 | 8280 |

Client-rounds receiving zero aggregation weight: attacker 2116 (7.212%), honest 0 (0.000%).

Threshold-free separation of P(malicious): ROC AUC = **0.7286** (chance 0.5, p = 0.00e+00).

### Degenerate stress analysis

Client-rounds: 4140 honest, 6660 attacker.

| Quantity | Honest mean ± sd | Attacker mean ± sd | Difference | Cohen's d | Mann–Whitney p |
|---|---|---|---|---|---|
| `T` | 0.09230 ± 0.00842 | 0.08968 ± 0.00681 | +0.00262 | +0.351 | 8.08e-56 |
| `p_malicious` | 0.40960 ± 0.18584 | 0.45371 ± 0.18893 | -0.04411 | -0.235 | 7.81e-41 |
| `S_k` | 0.05495 ± 0.01937 | 0.04936 ± 0.01842 | +0.00559 | +0.297 | 6.27e-50 |
| `alpha_k` | 0.10291 ± 0.09584 | 0.09819 ± 0.07595 | +0.00471 | +0.056 | 8.52e-01 |

| Within-round correlation | Mean | sd | Min | Max | Rounds |
|---|---|---|---|---|---|
| T_vs_S | +0.6489 | 0.3952 | -0.9537 | +0.9994 | 1080 |
| P_vs_S | -0.9230 | 0.1502 | -0.9999 | +0.9523 | 1080 |
| S_vs_alpha | +1.0000 | 0.0000 | +1.0000 | +1.0000 | 1080 |

Client-rounds receiving zero aggregation weight: attacker 0 (0.000%), honest 0 (0.000%).

Threshold-free separation of P(malicious): ROC AUC = **0.5765** (chance 0.5, p = 3.90e-41).

## Analysis H — Dynamic graph behaviour

Source: the stored Proposed graph_rounds: 30 rounds per configuration.

What is stored: each round stores the SELECTED undirected edges with their cosine weights, the per-client degree, top_k and min_similarity. The set of pairs that were eligible but not selected is not stored, so the count of eligible edges and the full similarity distribution cannot be recovered from these artifacts and are not reported.

Threshold: every stored edge weight is >= 0.30 by construction; the threshold's visible effect is the clients left at degree zero, reported under `isolation`.

Top-K: top_k bounds how many neighbours a client may SELECT; degree can exceed it because the adjacency is the union of the selections and their transposes.

### Primary configurations

| Quantity | Mean ± sd | Min | Max |
|---|---|---|---|
| Mean degree | 2.052 ± 0.849 | 0.507 | 3.747 |
| Selected edges per round | 15.306 ± 10.700 | 1.267 | 37.467 |
| Edge density of all K(K−1)/2 pairs | 0.182 ± 0.036 | 0.126 | 0.286 |
| Highest degree observed | 19 | | |

Selected-edge cosine over 126733 edges: mean 0.5082, p05 0.3117, p25 0.3638, median 0.4600, p75 0.6379, p95 0.8150, max 0.9947; **0** below 0.30.

Degree-zero client-rounds: attacker 8025/29340 (27.35%), honest 25463/76860 (33.13%).

Edge composition: honest–honest 77484, honest–attacker 33214, attacker–attacker 16035, total 126733.

Mean degree: honest 2.095, attacker 1.790.

| K | top-K | Mean degree | Selected edges | Density |
|---|---|---|---|---|
| 5 | 4 | 0.791 | 1.98 | 0.1978 |
| 10 | 4 | 1.856 | 9.28 | 0.2062 |
| 15 | 4 | 2.310 | 17.33 | 0.1650 |
| 20 | 4 | 3.042 | 30.42 | 0.1601 |

| Scenario | Mean degree | Mean attacker degree |
|---|---|---|
| A_single | 1.865 | 0.126 |
| B_independent | 1.943 | 1.557 |
| C_coordinated | 2.624 | 3.110 |
| C_sub | 2.520 | 2.798 |
| D_on_off | 2.003 | 1.999 |
| E_stealthy | 2.014 | 1.785 |

| Partition | Mean degree | Selected edges |
|---|---|---|
| iid | 1.991 | 14.67 |
| non_iid | 2.113 | 15.95 |

### Degenerate stress analysis

| Quantity | Mean ± sd | Min | Max |
|---|---|---|---|
| Mean degree | 2.165 ± 1.098 | 0.800 | 3.997 |
| Selected edges per round | 13.769 ± 13.161 | 2.000 | 39.967 |
| Edge density of all K(K−1)/2 pairs | 0.265 ± 0.076 | 0.180 | 0.470 |
| Highest degree observed | 16 | | |

Selected-edge cosine over 14871 edges: mean 0.5120, p05 0.3161, p25 0.3814, median 0.4774, p75 0.6262, p95 0.8004, max 0.9305; **0** below 0.30.

Degree-zero client-rounds: attacker 1496/6660 (22.46%), honest 1113/4140 (26.88%).

Edge composition: honest–honest 3009, honest–attacker 2638, attacker–attacker 9224, total 14871.

Mean degree: honest 1.603, attacker 2.521.

| K | top-K | Mean degree | Selected edges | Density |
|---|---|---|---|---|
| 5 | 4 | 1.180 | 2.95 | 0.2950 |
| 10 | 4 | 2.560 | 12.80 | 0.2844 |
| 15 | 4 | 3.184 | 23.88 | 0.2274 |
| 20 | 4 | 3.709 | 37.09 | 0.1952 |

| Scenario | Mean degree | Mean attacker degree |
|---|---|---|
| C_coordinated | 0.882 | 0.953 |
| C_sub | 1.329 | 1.544 |
| F_majority | 2.695 | 3.157 |

| Partition | Mean degree | Selected edges |
|---|---|---|
| iid | 2.179 | 13.67 |
| non_iid | 2.151 | 13.86 |

## Analysis I — 30-round convergence behaviour

| Method | Unit | Steps | Initial | Final | Best | Step of best | Final − initial | Ended above start % | Best was last step % | Spearman ρ of the mean curve |
|---|---|---|---|---|---|---|---|---|---|---|
| Centralized MLP | epoch | 60 | 0.6491 | 0.7686 | 0.7992 | 27.6 | +0.1195 | 98.2 | 0.0 | +0.805 |
| Standard FedAvg | federated round | 30 | 0.6668 | 0.7567 | 0.7777 | 24.2 | +0.0899 | 92.0 | 12.7 | +0.993 |
| FedAvg + Trust | federated round | 30 | 0.6668 | 0.7658 | 0.7797 | 25.5 | +0.0990 | 96.0 | 11.2 | +0.993 |
| Full Proposed | federated round | 30 | 0.6669 | 0.7818 | 0.7889 | 25.1 | +0.1150 | 97.1 | 10.5 | +0.998 |

Validation accuracy is measured on the 150-record validation split, never on the test split.

### Mean validation accuracy curve

| Round | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|
| 1 | 0.6668 | 0.6668 | 0.6669 |
| 2 | 0.6667 | 0.6667 | 0.6667 |
| 3 | 0.6681 | 0.6667 | 0.6667 |
| 4 | 0.6707 | 0.6679 | 0.6680 |
| 5 | 0.6766 | 0.6719 | 0.6732 |
| 6 | 0.6818 | 0.6765 | 0.6795 |
| 7 | 0.6860 | 0.6815 | 0.6840 |
| 8 | 0.6908 | 0.6859 | 0.6896 |
| 9 | 0.6944 | 0.6913 | 0.6946 |
| 10 | 0.6985 | 0.6968 | 0.7024 |
| 11 | 0.7025 | 0.6994 | 0.7038 |
| 12 | 0.7095 | 0.7071 | 0.7153 |
| 13 | 0.7146 | 0.7121 | 0.7202 |
| 14 | 0.7145 | 0.7137 | 0.7254 |
| 15 | 0.7252 | 0.7240 | 0.7353 |
| 16 | 0.7269 | 0.7256 | 0.7393 |
| 17 | 0.7346 | 0.7340 | 0.7458 |
| 18 | 0.7309 | 0.7341 | 0.7487 |
| 19 | 0.7425 | 0.7425 | 0.7542 |
| 20 | 0.7387 | 0.7422 | 0.7569 |
| 21 | 0.7488 | 0.7524 | 0.7656 |
| 22 | 0.7459 | 0.7513 | 0.7677 |
| 23 | 0.7531 | 0.7611 | 0.7722 |
| 24 | 0.7500 | 0.7565 | 0.7731 |
| 25 | 0.7564 | 0.7650 | 0.7776 |
| 26 | 0.7543 | 0.7620 | 0.7788 |
| 27 | 0.7607 | 0.7700 | 0.7814 |
| 28 | 0.7560 | 0.7643 | 0.7809 |
| 29 | 0.7623 | 0.7709 | 0.7816 |
| 30 | 0.7567 | 0.7658 | 0.7818 |

The Centralized MLP is trained for 60 epochs rather than 30 federated rounds, so its curve is not on the same axis and is reported separately.

| Epoch | Centralized MLP |
|---|---|
| 1 | 0.6491 |
| 2 | 0.6674 |
| 3 | 0.7074 |
| 5 | 0.7445 |
| 10 | 0.7556 |
| 20 | 0.7690 |
| 30 | 0.7686 |
| 40 | 0.7683 |
| 50 | 0.7706 |
| 60 | 0.7686 |

### Proposed internals by round — descriptive only: these are the recorded internals beside the validation curve, not an explanation of it

| Round | Mean T | Mean P | Attacker mean P | Attacker mean α | Honest mean α |
|---|---|---|---|---|---|
| 1 | 0.08804 | 0.5002 | 0.5945 | 0.07689 | 0.10787 |
| 2 | 0.08761 | 0.4734 | 0.5956 | 0.07085 | 0.11106 |
| 3 | 0.08804 | 0.4640 | 0.5724 | 0.07273 | 0.10989 |
| 4 | 0.08763 | 0.5039 | 0.6311 | 0.06694 | 0.11330 |
| 5 | 0.08807 | 0.4810 | 0.5950 | 0.06902 | 0.11168 |
| 6 | 0.08766 | 0.4910 | 0.6499 | 0.05706 | 0.11814 |
| 7 | 0.08806 | 0.4592 | 0.6136 | 0.05918 | 0.11653 |
| 8 | 0.08763 | 0.4633 | 0.6553 | 0.05340 | 0.12012 |
| 9 | 0.08806 | 0.4384 | 0.6068 | 0.05811 | 0.11692 |
| 10 | 0.08762 | 0.4516 | 0.6562 | 0.04960 | 0.12197 |
| 11 | 0.08803 | 0.4361 | 0.6174 | 0.05417 | 0.11848 |
| 12 | 0.08759 | 0.4487 | 0.6602 | 0.04688 | 0.12298 |
| 13 | 0.08805 | 0.4204 | 0.6064 | 0.05374 | 0.11914 |
| 14 | 0.08761 | 0.4457 | 0.6640 | 0.04816 | 0.12208 |
| 15 | 0.08802 | 0.4285 | 0.6196 | 0.05291 | 0.11937 |
| 16 | 0.08757 | 0.4444 | 0.6623 | 0.04733 | 0.12285 |
| 17 | 0.08805 | 0.4190 | 0.6130 | 0.05480 | 0.11842 |
| 18 | 0.08761 | 0.4395 | 0.6590 | 0.04952 | 0.12176 |
| 19 | 0.08806 | 0.4259 | 0.6186 | 0.05439 | 0.11829 |
| 20 | 0.08758 | 0.4457 | 0.6589 | 0.05049 | 0.12124 |
| 21 | 0.08802 | 0.4200 | 0.6073 | 0.05598 | 0.11776 |
| 22 | 0.08762 | 0.4471 | 0.6716 | 0.04809 | 0.12236 |
| 23 | 0.08805 | 0.4250 | 0.6160 | 0.05551 | 0.11798 |
| 24 | 0.08760 | 0.4337 | 0.6597 | 0.04689 | 0.12295 |
| 25 | 0.08804 | 0.4215 | 0.6134 | 0.05406 | 0.11876 |
| 26 | 0.08760 | 0.4413 | 0.6666 | 0.04621 | 0.12340 |
| 27 | 0.08804 | 0.4206 | 0.6090 | 0.05447 | 0.11867 |
| 28 | 0.08763 | 0.4443 | 0.6589 | 0.05047 | 0.12120 |
| 29 | 0.08806 | 0.4202 | 0.6137 | 0.05422 | 0.11858 |
| 30 | 0.08757 | 0.4456 | 0.6638 | 0.04888 | 0.12172 |

## Analysis J — Degenerate stress analysis

**degenerate stress analysis.** Definition: attacker_count > client_count / 2 (degenerate_reason = 'attacker_majority'). Excluded from every primary headline figure.

36 configurations. Composition: `C_coordinated_K5` = 4/5, `C_sub_K5` = 3/5, `F_majority_K5` = 3/5, `F_majority_K10` = 6/10, `F_majority_K15` = 9/15, `F_majority_K20` = 12/20.

### Record-level, all four methods

| Method | accuracy mean ± sd | precision mean ± sd | recall mean ± sd | f1 mean ± sd |
|---|---|---|---|---|
| Centralized MLP | 0.8060 ± 0.0074 | 0.9081 ± 0.0268 | 0.6822 ± 0.0201 | 0.7785 ± 0.0085 |
| Standard FedAvg | 0.7833 ± 0.0177 | 0.8563 ± 0.0517 | 0.6874 ± 0.0451 | 0.7600 ± 0.0191 |
| FedAvg + Trust | 0.7873 ± 0.0157 | 0.8754 ± 0.0423 | 0.6737 ± 0.0415 | 0.7596 ± 0.0209 |
| Full Proposed | 0.7845 ± 0.0200 | 0.8774 ± 0.0615 | 0.6696 ± 0.0493 | 0.7562 ± 0.0212 |

| Method | F1 min | F1 median | F1 max |
|---|---|---|---|
| Centralized MLP | 0.7589 | 0.7810 | 0.7923 |
| Standard FedAvg | 0.7082 | 0.7668 | 0.7845 |
| FedAvg + Trust | 0.6964 | 0.7631 | 0.7855 |
| Full Proposed | 0.7036 | 0.7599 | 0.7895 |

### Record-level F1 by attacker share

| Attackers / K | n | Centralized MLP | Standard FedAvg | FedAvg + Trust | Full Proposed |
|---|---|---|---|---|---|
| 12/20 | 6 | 0.7776 | 0.7434 | 0.7370 | 0.7449 |
| 3/5 | 12 | 0.7806 | 0.7678 | 0.7727 | 0.7649 |
| 4/5 | 6 | 0.7812 | 0.7593 | 0.7633 | 0.7484 |
| 6/10 | 6 | 0.7712 | 0.7671 | 0.7614 | 0.7634 |
| 9/15 | 6 | 0.7801 | 0.7549 | 0.7505 | 0.7509 |

### GNN client-level by attacker share

| Attackers / K | n | Accuracy | Precision | Recall | F1 (defined) | F1 (0 if silent) | Silent |
|---|---|---|---|---|---|---|---|
| 12/20 | 6 | 0.4111 | 0.6042 | 0.0222 | 0.0821 | 0.0411 | 3 |
| 3/5 | 12 | 0.6400 | 0.6972 | 0.7204 | 0.6921 | 0.6921 | 0 |
| 4/5 | 6 | 0.4244 | 0.7116 | 0.4778 | 0.5436 | 0.5436 | 0 |
| 6/10 | 6 | 0.5056 | 0.7932 | 0.1926 | 0.2437 | 0.2437 | 0 |
| 9/15 | 6 | 0.4070 | 0.4350 | 0.0327 | 0.0694 | 0.0579 | 1 |

### Pooled confusion counts in the stress set (sums, not averages)

| Method | TP | FP | FN | TN | micro-F1 |
|---|---|---|---|---|---|
| Centralized MLP | 3684 | 379 | 1716 | 5021 | 0.7786 |
| Standard FedAvg | 3712 | 652 | 1688 | 4748 | 0.7603 |
| FedAvg + Trust | 3638 | 535 | 1762 | 4865 | 0.7601 |
| Full Proposed | 3616 | 543 | 1784 | 4857 | 0.7566 |

## Analysis K — Research conclusion

Basis: 276 primary configurations, balanced test scope, stored artifacts only. Verdict rule: yes requires a positive mean difference, a positive median difference and more wins than losses; otherwise mixed, or no when all three point the other way.

| Question | Verdict | Mean ΔF1 | Median ΔF1 | Better % | Worse % | Wilcoxon p | Cell-level p |
|---|---|---|---|---|---|---|---|
| 1. Proposed vs Standard FedAvg | **yes** | +0.0412 | +0.0076 | 62.3 | 31.2 | 5.167e-14 | 0.000 |
| 2. Proposed vs FedAvg + Trust | **yes** | +0.0320 | +0.0051 | 59.4 | 29.0 | 3.315e-14 | 0.000 |
| — Proposed vs Centralized MLP | **mixed** | +0.0008 | -0.0118 | 33.3 | 65.6 | 4.831e-04 | 0.334 |

### 3. By attack scenario

| Scenario | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized | Beats both federated baselines |
|---|---|---|---|---|---|
| A_single | 0.7426 | +0.0081 | -0.0008 | -0.0078 | no |
| B_independent | 0.7418 | +0.0552 | +0.0329 | +0.0366 | yes |
| C_coordinated | 0.7356 | -0.0091 | -0.0034 | -0.0442 | no |
| C_sub | 0.7333 | -0.0110 | -0.0017 | -0.0488 | no |
| D_on_off | 0.7344 | +0.1145 | +0.0958 | +0.0210 | yes |
| E_stealthy | 0.7513 | -0.0095 | -0.0047 | -0.0286 | no |

### 3b. Attacker fraction trend (mean F1)

| Method | 20% | 30% | 40% | 40% − 20% |
|---|---|---|---|---|
| Centralized MLP | 0.7516 | 0.7293 | 0.7176 | -0.0340 |
| Standard FedAvg | 0.7128 | 0.6847 | 0.6697 | -0.0431 |
| FedAvg + Trust | 0.7201 | 0.7004 | 0.6829 | -0.0372 |
| Full Proposed | 0.7402 | 0.7420 | 0.7452 | +0.0050 |

### 4. Across client counts

Advantage over both federated baselines at every K: **True**.

| K | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized |
|---|---|---|---|---|
| 10 | 0.7545 | +0.0335 | +0.0280 | -0.0069 |
| 15 | 0.7509 | +0.0483 | +0.0373 | +0.0195 |
| 20 | 0.6931 | +0.0378 | +0.0351 | -0.0591 |
| 5 | 0.7725 | +0.0460 | +0.0265 | +0.0595 |

### 5. Under non-IID partitioning

Advantage over both federated baselines in both partitions: **True**.

| Partition | Proposed F1 | vs FedAvg | vs FedAvg + Trust | vs Centralized |
|---|---|---|---|---|
| iid | 0.7381 | +0.0457 | +0.0328 | -0.0081 |
| non_iid | 0.7448 | +0.0367 | +0.0311 | +0.0097 |

### 6. GNN client-level maliciousness discrimination

- ROC AUC of P(malicious), attacker vs honest client-rounds: **0.7286** (chance 0.5, p = 0.00e+00, 29340 attacker and 76860 honest client-rounds)
- P(malicious): honest 0.3513 vs attacker 0.5696, Cohen's d = -1.141
- Operating-point client-level F1: 0.5100 (0.4841 with 0 for silent detectors)
- Mean client-level accuracy 0.7802 against a flag-nobody baseline of 0.7145; above it in 74.3% of configurations
- Silent in 14 primary configurations

