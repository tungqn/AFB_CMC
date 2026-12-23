## table3_eyetracking
Source: data/cilia_windows_v2.pkl, data/cilia_quality.csv

| Group | Children | Boys | Age (years) | Experiments per child | 60 Hz children | Tracking loss | Analysed duration (min) |
|---|---|---|---|---|---|---|---|
| ASD | 27 | 23 (85%) | 7.6 ± 2.7 (2.7–12.3) | 5.3 ± 2.1 | 5 | 9.3% ± 7.0% | 3.9 ± 2.7 |
| TD | 30 | 13 (43%) | 8.0 ± 2.9 (3.7–12.9) | 7.7 ± 3.4 | 8 | 2.8% ± 2.4% | 8.1 ± 4.4 |

## table4_asdfeat_flow
Source: results/additional/asdfeat_flow.csv

| task | step | recordings | child_visits | child_visits_pos | children | children_pos | frac | missing_mean |
|---|---|---|---|---|---|---|---|---|
| A | all sessions at task ages | 916 | 336 | 45.0 | 134.0 | 23.0 | nan | nan |
| A | with clinical label | 823 | 301 | 45.0 | 120.0 | 23.0 | nan | nan |
| A | + readable, >=10 valid windows | 820 | 300 | 45.0 | 120.0 | 23.0 | nan | nan |
| A | + expert codes (G) available = analysed | 820 | 300 | 45.0 | 120.0 | 23.0 | nan | nan |
| A | excluded for tracking/windows, y_visit=0 | 2 | 702 | nan | nan | nan | 0.0028490028490028 | 0.1152209719514528 |
| A | excluded for tracking/windows, y_visit=1 | 1 | 121 | nan | nan | nan | 0.0082644628099173 | 0.1265818350500219 |
| B | all sessions at task ages | 470 | 252 | 34.0 | 252.0 | 34.0 | nan | nan |
| B | with clinical label | 428 | 230 | 34.0 | 230.0 | 34.0 | nan | nan |
| B | + readable, >=10 valid windows | 425 | 227 | 33.0 | 227.0 | 33.0 | nan | nan |
| B | + expert codes (G) available = analysed | 425 | 227 | 33.0 | 227.0 | 33.0 | nan | nan |
| B | excluded for tracking/windows, y_36=0 | 2 | 361 | nan | nan | nan | 0.0055401662049861 | 0.1272447515787505 |
| B | excluded for tracking/windows, y_36=1 | 1 | 67 | nan | nan | nan | 0.0149253731343283 | 0.1216254222211811 |

## table5_eyetracking
Source: results/cilia/summary.csv, results/additional/cilia_summary.csv, results/cilia_refs/summary.csv, results/deep/summary.csv

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (events) | 0.881 ± 0.088 | 0.779 ± 0.098 | 0.748 ± 0.172 | 0.810 ± 0.126 | 0.573 ± 0.195 | 0.895 [0.817, 0.963] |
| AFB (gaze) | 0.755 ± 0.150 | 0.676 ± 0.130 | 0.585 ± 0.205 | 0.767 ± 0.196 | 0.378 ± 0.267 | 0.748 [0.614, 0.870] |
| Ablation: Raw + Delta | 0.874 ± 0.083 | 0.765 ± 0.092 | 0.687 ± 0.170 | 0.843 ± 0.132 | 0.554 ± 0.180 | 0.886 [0.798, 0.959] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.887 ± 0.081 | 0.772 ± 0.109 | 0.711 ± 0.181 | 0.833 ± 0.130 | 0.562 ± 0.218 | 0.894 [0.808, 0.963] |
| Ablation: deviation scores only | 0.739 ± 0.105 | 0.674 ± 0.107 | 0.621 ± 0.163 | 0.727 ± 0.161 | 0.361 ± 0.222 | 0.747 [0.603, 0.872] |
| Ablation: without cross-fitting | 0.875 ± 0.075 | 0.759 ± 0.095 | 0.688 ± 0.175 | 0.830 ± 0.114 | 0.535 ± 0.187 | 0.888 [0.798, 0.957] |
| Random forest | 0.875 ± 0.086 | 0.738 ± 0.091 | 0.579 ± 0.164 | 0.897 ± 0.106 | 0.515 ± 0.180 | 0.865 [0.768, 0.951] |
| SVM-RBF | 0.873 ± 0.085 | 0.730 ± 0.108 | 0.567 ± 0.214 | 0.893 ± 0.110 | 0.503 ± 0.210 | 0.868 [0.771, 0.954] |
| AFB (fusion) | 0.878 ± 0.073 | 0.775 ± 0.108 | 0.714 ± 0.189 | 0.837 ± 0.124 | 0.568 ± 0.215 | 0.886 [0.799, 0.961] |
| Ablation: Raw | 0.913 ± 0.059 | 0.807 ± 0.094 | 0.753 ± 0.145 | 0.860 ± 0.123 | 0.629 ± 0.185 | 0.915 [0.835, 0.976] |
| Reference: sex only | 0.713 ± 0.132 | 0.710 ± 0.134 | 0.854 ± 0.136 | 0.567 ± 0.221 | 0.439 ± 0.271 | 0.558 [0.398, 0.723] |
| Reference: age only | 0.493 ± 0.186 | 0.505 ± 0.136 | 0.507 ± 0.243 | 0.503 ± 0.177 | 0.004 ± 0.288 | 0.463 [0.318, 0.623] |
| Reference: data quality only | 0.769 ± 0.133 | 0.724 ± 0.115 | 0.602 ± 0.209 | 0.847 ± 0.142 | 0.483 ± 0.230 | 0.758 [0.619, 0.888] |
| AFB (fusion) + sex | 0.921 ± 0.079 | 0.834 ± 0.100 | 0.814 ± 0.180 | 0.853 ± 0.124 | 0.684 ± 0.195 | 0.921 [0.846, 0.981] |
| AFB (fusion) + data quality | 0.886 ± 0.076 | 0.760 ± 0.109 | 0.697 ± 0.196 | 0.823 ± 0.128 | 0.538 ± 0.216 | 0.900 [0.821, 0.964] |
| AFB (fusion) without the tracking-lost channel | 0.882 ± 0.081 | 0.765 ± 0.104 | 0.690 ± 0.181 | 0.840 ± 0.147 | 0.554 ± 0.210 | 0.898 [0.816, 0.967] |
| AFB (events) w/o lost channel | 0.906 ± 0.075 | 0.804 ± 0.103 | 0.758 ± 0.157 | 0.850 ± 0.127 | 0.622 ± 0.204 | 0.904 [0.815, 0.973] |
| MLP (balanced) | 0.851 ± 0.115 | 0.758 ± 0.104 | 0.663 ± 0.199 | 0.853 ± 0.137 | 0.545 ± 0.204 | 0.870 [0.774, 0.951] |
| Reference: age + sex | 0.667 ± 0.148 | 0.704 ± 0.131 | 0.842 ± 0.149 | 0.567 ± 0.221 | 0.428 ± 0.266 | 0.636 [0.487, 0.792] |
| Reference: experiment identity | 0.633 ± 0.168 | 0.571 ± 0.128 | 0.671 ± 0.189 | 0.470 ± 0.153 | 0.148 ± 0.268 | 0.636 [0.481, 0.781] |
| 1D-CNN | 0.775 ± 0.137 | 0.700 ± 0.115 | 0.613 ± 0.207 | 0.787 ± 0.162 | 0.426 ± 0.234 | 0.772 [0.638, 0.892] |
| GRU | 0.829 ± 0.099 | 0.721 ± 0.122 | 0.653 ± 0.190 | 0.790 ± 0.168 | 0.462 ± 0.247 | 0.835 [0.722, 0.933] |

## table6_leakage
Source: results/leakage/leakage_table.csv

| Scored unit | Folds split by | Classifier | AUC [95% CI] | Accuracy | Permuted labels: AUC, mean [2.5th, 97.5th percentile] |
|---|---|---|---|---|---|
| Recording | child | Logistic regression | 0.782 [0.701, 0.856] | 0.712 | 0.499 [0.372, 0.627] |
| Recording | recording | Logistic regression | 0.886 [0.837, 0.925] | 0.800 | 0.677 [0.602, 0.759] |
| 4-s window | child | Logistic regression | 0.605 [0.534, 0.679] | 0.612 | 0.503 [0.402, 0.594] |
| 4-s window | window | Logistic regression | 0.720 [0.656, 0.778] | 0.682 | 0.629 [0.577, 0.687] |
| Recording | child | Random forest | 0.776 [0.684, 0.857] | 0.728 | 0.490 [0.367, 0.616] |
| Recording | recording | Random forest | 0.886 [0.834, 0.928] | 0.819 | 0.758 [0.696, 0.811] |
| 4-s window | child | Random forest | 0.608 [0.533, 0.684] | 0.691 | 0.507 [0.418, 0.598] |
| 4-s window | window | Random forest | 0.878 [0.831, 0.915] | 0.826 | 0.837 [0.822, 0.853] |

## table7_taskA
Source: results/asdfeat_taskA/summary.csv, results/additional/asdfeat_taskA_summary.csv, results/additional/asdfeat_taskA_cluster_ci.csv

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (fusion) | 0.620 ± 0.081 | 0.558 ± 0.073 | 0.310 ± 0.165 | 0.806 ± 0.051 | 0.097 ± 0.122 | 0.617 [0.521, 0.705] |
| AFB (face) | 0.549 ± 0.086 | 0.508 ± 0.080 | 0.217 ± 0.199 | 0.800 ± 0.070 | 0.003 ± 0.140 | 0.545 [0.425, 0.653] |
| AFB (gaze) | 0.672 ± 0.068 | 0.612 ± 0.082 | 0.538 ± 0.174 | 0.687 ± 0.085 | 0.171 ± 0.123 | 0.677 [0.587, 0.758] |
| AFB (head) | 0.580 ± 0.094 | 0.543 ± 0.084 | 0.316 ± 0.163 | 0.770 ± 0.067 | 0.073 ± 0.151 | 0.595 [0.485, 0.689] |
| Ablation: Raw | 0.584 ± 0.100 | 0.542 ± 0.088 | 0.337 ± 0.188 | 0.747 ± 0.072 | 0.066 ± 0.139 | 0.585 [0.469, 0.688] |
| Ablation: Raw + Delta | 0.590 ± 0.098 | 0.546 ± 0.072 | 0.315 ± 0.171 | 0.776 ± 0.055 | 0.072 ± 0.118 | 0.590 [0.482, 0.688] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.619 ± 0.079 | 0.560 ± 0.066 | 0.310 ± 0.152 | 0.810 ± 0.044 | 0.102 ± 0.111 | 0.622 [0.526, 0.709] |
| Ablation: deviation scores only | 0.559 ± 0.105 | 0.560 ± 0.085 | 0.439 ± 0.184 | 0.681 ± 0.071 | 0.090 ± 0.128 | 0.550 [0.465, 0.636] |
| Ablation: without cross-fitting | 0.614 ± 0.079 | 0.557 ± 0.071 | 0.310 ± 0.165 | 0.804 ± 0.050 | 0.094 ± 0.119 | 0.614 [0.521, 0.702] |
| Ablation: one normative model for all ages | 0.622 ± 0.081 | 0.560 ± 0.077 | 0.310 ± 0.171 | 0.810 ± 0.050 | 0.101 ± 0.130 | 0.621 [0.524, 0.708] |
| Random forest | 0.563 ± 0.082 | 0.500 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.567 [0.460, 0.663] |
| SVM-RBF | 0.589 ± 0.096 | 0.495 ± 0.008 | 0.000 ± 0.000 | 0.991 ± 0.016 | −0.021 ± 0.032 | 0.589 [0.480, 0.685] |
| Reference: age + sex | 0.594 ± 0.094 | 0.555 ± 0.089 | 0.566 ± 0.193 | 0.544 ± 0.111 | 0.079 ± 0.129 | 0.551 [0.427, 0.678] |
| Reference: expert-coded behaviours | 0.769 ± 0.051 | 0.675 ± 0.078 | 0.649 ± 0.171 | 0.702 ± 0.072 | 0.265 ± 0.116 | 0.764 [0.675, 0.835] |
| Reference: tracking quality | 0.483 ± 0.090 | 0.473 ± 0.074 | 0.411 ± 0.181 | 0.536 ± 0.122 | −0.039 ± 0.111 | 0.444 [0.356, 0.533] |
| MLP (balanced) | 0.605 ± 0.107 | 0.511 ± 0.040 | 0.102 ± 0.083 | 0.921 ± 0.036 | 0.032 ± 0.119 | 0.610 [0.522, 0.698] |

## table8_taskB
Source: results/asdfeat_taskB/summary.csv, results/additional/asdfeat_taskB_summary.csv

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (fusion) | 0.425 ± 0.099 | 0.463 ± 0.067 | 0.115 ± 0.120 | 0.811 ± 0.086 | −0.065 ± 0.117 | 0.443 [0.331, 0.557] |
| AFB (face) | 0.445 ± 0.099 | 0.464 ± 0.078 | 0.121 ± 0.141 | 0.807 ± 0.081 | −0.066 ± 0.143 | 0.443 [0.340, 0.549] |
| AFB (gaze) | 0.382 ± 0.085 | 0.417 ± 0.090 | 0.213 ± 0.162 | 0.622 ± 0.084 | −0.120 ± 0.132 | 0.369 [0.265, 0.482] |
| AFB (head) | 0.492 ± 0.090 | 0.503 ± 0.068 | 0.307 ± 0.138 | 0.699 ± 0.094 | 0.005 ± 0.106 | 0.484 [0.372, 0.602] |
| Ablation: Raw | 0.431 ± 0.112 | 0.447 ± 0.097 | 0.169 ± 0.163 | 0.725 ± 0.099 | −0.083 ± 0.158 | 0.442 [0.342, 0.557] |
| Ablation: Raw + Delta | 0.454 ± 0.119 | 0.450 ± 0.092 | 0.138 ± 0.135 | 0.762 ± 0.102 | −0.076 ± 0.156 | 0.452 [0.342, 0.569] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.429 ± 0.102 | 0.472 ± 0.069 | 0.121 ± 0.125 | 0.823 ± 0.082 | −0.051 ± 0.125 | 0.437 [0.327, 0.552] |
| Ablation: deviation scores only | 0.510 ± 0.107 | 0.530 ± 0.111 | 0.544 ± 0.215 | 0.517 ± 0.100 | 0.045 ± 0.161 | 0.486 [0.380, 0.592] |
| Ablation: without cross-fitting | 0.429 ± 0.089 | 0.467 ± 0.061 | 0.115 ± 0.120 | 0.820 ± 0.071 | −0.060 ± 0.113 | 0.441 [0.328, 0.556] |
| Random forest | 0.384 ± 0.092 | 0.500 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.359 [0.257, 0.479] |
| SVM-RBF | 0.415 ± 0.092 | 0.499 ± 0.003 | 0.000 ± 0.000 | 0.999 ± 0.005 | −0.003 ± 0.013 | 0.393 [0.292, 0.499] |
| Reference: age + sex | 0.550 ± 0.122 | 0.547 ± 0.122 | 0.630 ± 0.219 | 0.464 ± 0.079 | 0.069 ± 0.175 | 0.431 [0.331, 0.541] |
| Reference: expert-coded behaviours | 0.571 ± 0.104 | 0.556 ± 0.085 | 0.541 ± 0.194 | 0.571 ± 0.082 | 0.079 ± 0.121 | 0.559 [0.453, 0.665] |
| Reference: tracking quality | 0.604 ± 0.090 | 0.571 ± 0.095 | 0.554 ± 0.180 | 0.589 ± 0.066 | 0.100 ± 0.133 | 0.590 [0.487, 0.695] |
| MLP (balanced) | 0.430 ± 0.093 | 0.464 ± 0.048 | 0.050 ± 0.080 | 0.878 ± 0.046 | −0.076 ± 0.103 | 0.410 [0.316, 0.507] |

## table9_primary
Source: results/additional/primary_comparisons.csv

| Dataset | Comparison | Fold-averaged AUC | ΔAUC [95% CI] | P | Holm P |
|---|---|---|---|---|---|
| Eye-tracking | AFB vs age + sex | 0.878 vs 0.667 | +0.211 [0.067, 0.350] | 0.005 | 0.041 |
| Eye-tracking | AFB vs descriptor branch | 0.878 vs 0.887 | −0.010 [−0.035, 0.015] | 0.435 | 1.000 |
| Eye-tracking | AFB vs sex rule | 0.878 vs 0.710 | +0.167 [0.037, 0.292] | 0.012 | 0.082 |
| Eye-tracking | AFB vs data quality | 0.878 vs 0.769 | +0.109 [0.029, 0.194] | 0.006 | 0.0498 |
| Task A | AFB vs age + sex | 0.620 vs 0.594 | +0.026 [−0.152, 0.141] | 0.945 | 1.000 |
| Task A | AFB vs descriptor branch | 0.620 vs 0.619 | +0.000 [−0.008, 0.016] | 0.809 | 1.000 |
| Task A | AFB vs expert codes | 0.620 vs 0.769 | −0.150 [−0.229, −0.051] | 0.003 | 0.031 |
| Task B | AFB vs age + sex | 0.425 vs 0.548 | −0.123 [−0.242, −0.004] | 0.043 | 0.215 |
| Task B | AFB vs descriptor branch | 0.425 vs 0.429 | −0.004 [−0.015, 0.007] | 0.482 | 1.000 |
| Task B | AFB vs expert codes | 0.425 vs 0.571 | −0.146 [−0.275, −0.017] | 0.028 | 0.168 |

## tracked_only
Source: results/additional/primary_fold_auc.csv

| Model | Children | Fold-averaged AUC [95% CI] | Pooled AUC |
|---|---|---|---|
| AFB (fusion) | 57 | 0.878 [0.794, 0.945] | 0.886 |
| AFB (fusion), tracked samples only | 57 | 0.892 [0.816, 0.954] | 0.886 |
| AFB (events), tracked samples only | 57 | 0.901 [0.826, 0.961] | 0.905 |
| AFB (gaze), tracked samples only | 57 | 0.731 [0.612, 0.841] | 0.738 |
| Raw statistics, tracked samples only | 57 | 0.923 [0.854, 0.976] | 0.917 |
| Descriptor branch, tracked samples only | 57 | 0.900 [0.824, 0.960] | 0.901 |
| Data quality only | 57 | 0.769 [0.653, 0.876] | 0.758 |
| Sex rule (boys scored 1) | 57 | 0.710 [0.612, 0.806] | 0.709 |
| AFB (fusion), boys | 36 | 0.852 [0.731, 0.953] | 0.866 |
| AFB (fusion), boys, tracked samples only | 36 | 0.844 [0.721, 0.956] | 0.849 |
| Raw statistics, boys, tracked samples only | 36 | 0.912 [0.807, 1.000] | 0.900 |
| Data quality only, boys | 36 | 0.693 [0.523, 0.850] | 0.689 |

## table10_protocol
Source: results/additional/asdfeat_protocol_reproduction.csv

| Step | AUC (mean ± SD over repeats) | Units | ASD units |
|---|---|---|---|
| P0 ours: visits 18-36 with usable video, child-visit unit, 5-fold grouped, class weights, G only | 0.761 ± 0.006 | 300 | 45 |
| P1 + age and sex covariates | 0.811 ± 0.009 | 300 | 45 |
| P2 + session (recording) as unit | 0.773 ± 0.008 | 820 | 120 |
| P3 + SMOTE-Tomek instead of class weights | 0.772 ± 0.009 | 820 | 120 |
| P4 + 10-fold | 0.774 ± 0.007 | 820 | 120 |
| P5 + all sessions at 18-36 mo (no video-quality filter) | 0.780 ± 0.003 | 823 | 121 |
| P6 + all visits 6-36 mo | 0.852 ± 0.004 | 1675 | 125 |
| P7 same as P6 but folds NOT grouped by child (leaky) | 0.864 ± 0.002 | 1675 | 125 |

## tableS2_coefficients
Source: results/additional/explain_cilia.csv

| Feature | Mean coefficient | Top-10 share | Sign consistency |
|---|---|---|---|
| gy.sampen_s1 (window SD) | 0.482 ± 0.451 | 0.84 | 1.00 |
| blink.absdiff_q90 (window SD) | 0.429 ± 0.426 | 0.64 | 1.00 |
| fix.std (window SD) | −0.407 ± 0.440 | 0.44 | 1.00 |
| blink.mean (window SD) | 0.356 ± 0.261 | 0.88 | 1.00 |
| anomaly[gaze].T2_exceed | 0.335 ± 0.342 | 0.48 | 1.00 |
| fix.mean (window SD) | 0.318 ± 0.388 | 0.24 | 1.00 |
| gy.absdiff_mean (window mean) | 0.309 ± 0.336 | 0.32 | 1.00 |
| sac.mean (window SD) | −0.306 ± 0.356 | 0.36 | 1.00 |
| fix.sampen_s3 (window mean) | −0.305 ± 0.376 | 0.24 | 1.00 |
| sac.q75 (window mean) | −0.299 ± 0.308 | 0.28 | 1.00 |

## fixed_specificity
Source: results/additional/fixed_spec80.csv

| dataset | Model | Sens | Sens_sd | Spec | Spec_sd | BalAcc |
|---|---|---|---|---|---|---|
| cilia | AFB (fusion) | 0.76 | 0.211 | 0.8 | 0.144 | 0.78 |
| cilia | Abl: Raw | 0.856 | 0.13 | 0.813 | 0.121 | 0.835 |
| cilia | Ref: sex only | 0.823 | 0.223 | 0.587 | 0.205 | 0.705 |
| cilia | Ref: data quality only | 0.655 | 0.214 | 0.813 | 0.147 | 0.734 |
| asdfeat_taskA | AFB (fusion) | 0.345 | 0.169 | 0.772 | 0.088 | 0.558 |
| asdfeat_taskA | Abl: Raw+Delta+MSE | 0.349 | 0.169 | 0.781 | 0.083 | 0.565 |
| asdfeat_taskA | Ref: expert-coded behaviours (G) | 0.556 | 0.149 | 0.8 | 0.064 | 0.678 |

## calibration
Source: results/additional/calibration.csv

| dataset | Model | PR_AUC | prevalence | Brier | cal_intercept | cal_slope |
|---|---|---|---|---|---|---|
| cilia | AFB (fusion) | 0.894 | 0.474 | 0.153 | 0.203 | 2.277 |
| cilia | AFB (events) | 0.896 | 0.474 | 0.151 | 0.123 | 2.447 |
| cilia | AFB (gaze) | 0.779 | 0.474 | 0.217 | 0.081 | 3.27 |
| cilia | Abl: Raw | 0.908 | 0.474 | 0.18 | 0.201 | 5.623 |
| cilia | Abl: Raw+Delta | 0.886 | 0.474 | 0.171 | 0.281 | 3.458 |
| cilia | Abl: Raw+Delta+MSE | 0.888 | 0.474 | 0.157 | 0.3 | 2.929 |
| cilia | Abl: Anomaly only | 0.791 | 0.474 | 0.214 | 0.018 | 2.579 |
| cilia | Abl: Full w/o cross-fitting | 0.891 | 0.474 | 0.159 | 0.224 | 2.616 |
| cilia | Baseline: Random Forest | 0.86 | 0.474 | 0.173 | 0.874 | 2.231 |
| cilia | Baseline: SVM-RBF | 0.878 | 0.474 | 0.165 | 0.853 | 1.831 |
| cilia | Baseline: MLP | 0.852 | 0.474 | 0.174 | 0.795 | 1.787 |
| asdfeat_taskA | AFB (fusion) | 0.195 | 0.15 | 0.183 | -1.468 | 0.51 |
| asdfeat_taskA | AFB (face) | 0.176 | 0.15 | 0.187 | -1.632 | 0.171 |
| asdfeat_taskA | AFB (gaze) | 0.233 | 0.15 | 0.212 | -1.592 | 1.002 |
| asdfeat_taskA | AFB (head) | 0.197 | 0.15 | 0.197 | -1.592 | 0.347 |
| asdfeat_taskA | Abl: Raw | 0.192 | 0.15 | 0.198 | -1.585 | 0.367 |
| asdfeat_taskA | Abl: Raw+Delta | 0.188 | 0.15 | 0.196 | -1.57 | 0.389 |
| asdfeat_taskA | Abl: Raw+Delta+MSE | 0.198 | 0.15 | 0.18 | -1.45 | 0.508 |
| asdfeat_taskA | Abl: Anomaly only | 0.172 | 0.15 | 0.244 | -1.716 | 0.537 |
| asdfeat_taskA | Abl: Full w/o cross-fitting | 0.194 | 0.15 | 0.181 | -1.468 | 0.472 |
| asdfeat_taskA | Abl: Full w/o age-normed reference | 0.196 | 0.15 | 0.182 | -1.464 | 0.511 |
| asdfeat_taskA | Baseline: Random Forest | 0.175 | 0.15 | 0.128 | -0.652 | 0.643 |
| asdfeat_taskA | Baseline: SVM-RBF | 0.184 | 0.15 | 0.131 | -1.031 | 0.37 |
| asdfeat_taskA | Baseline: MLP | 0.17 | 0.15 | 0.14 | -1.413 | 0.17 |
| asdfeat_taskA | Ref: age + sex only | 0.18 | 0.15 | 0.247 | -1.711 | 3.941 |
| asdfeat_taskA | Ref: expert-coded behaviours (G) | 0.4 | 0.15 | 0.194 | -1.66 | 1.428 |
| asdfeat_taskB | AFB (fusion) | 0.133 | 0.145 | 0.183 | -2.155 | -0.252 |
| asdfeat_taskB | AFB (face) | 0.129 | 0.145 | 0.194 | -1.978 | -0.146 |
| asdfeat_taskB | AFB (gaze) | 0.117 | 0.145 | 0.241 | -2.08 | -1.013 |
| asdfeat_taskB | AFB (head) | 0.165 | 0.145 | 0.214 | -1.773 | -0.004 |
| asdfeat_taskB | Abl: Raw | 0.134 | 0.145 | 0.206 | -1.999 | -0.304 |
| asdfeat_taskB | Abl: Raw+Delta | 0.144 | 0.145 | 0.192 | -1.898 | -0.093 |
| asdfeat_taskB | Abl: Raw+Delta+MSE | 0.131 | 0.145 | 0.182 | -2.17 | -0.247 |
| asdfeat_taskB | Abl: Anomaly only | 0.152 | 0.145 | 0.245 | -1.745 | 1.033 |
| asdfeat_taskB | Abl: Full w/o cross-fitting | 0.132 | 0.145 | 0.183 | -2.111 | -0.19 |
| asdfeat_taskB | Baseline: Random Forest | 0.116 | 0.145 | 0.131 | -4.67 | -1.721 |
| asdfeat_taskB | Baseline: SVM-RBF | 0.126 | 0.145 | 0.131 | -3.701 | -1.078 |
| asdfeat_taskB | Baseline: MLP | 0.131 | 0.145 | 0.148 | -1.782 | -0.006 |
| asdfeat_taskB | Ref: age + sex only | 0.126 | 0.145 | 0.25 | -1.771 | 0.001 |
| asdfeat_taskB | Ref: expert-coded behaviours (G) | 0.19 | 0.145 | 0.238 | -1.733 | 0.58 |

## permutation
Source: results/additional/permutation.csv

| dataset | observed_AUC_1rep | n_perm | null_mean | null_q95 | null_max | p_perm |
|---|---|---|---|---|---|---|
| cilia | 0.9037 | 200 | 0.5056 | 0.6786 | 0.7877 | 0.005 |
| asdfeat_taskA | 0.6021 | 200 | 0.504 | 0.6107 | 0.6816 | 0.0846 |
