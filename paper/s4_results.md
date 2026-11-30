## 4 Results

On the eye-tracking data AFB separates ASD from TD children well (pooled AUC 0.886), and it adds clearly to what sex and recording quality alone predict, but it is no better than its own descriptor branch. On ASD-FEAT, video-derived behaviour carries only a weak signal about the diagnosis at 18 to 36 months (0.617), not significantly above age and sex, and none at 12 months for the 36-month outcome; human-coded behaviour remains clearly better. Figure 2 summarises the pooled AUCs and Tables 5 to 7 give all metrics.

FIGURE2_HERE

### 4.1 Eye-Tracking Dataset (57 Children)

**Table 5:** Child-level results on the eye-tracking dataset: mean ± SD over 50 test folds (5 folds × 10 repeats) at the 0.5 threshold, and pooled out-of-fold AUC with 95% CI from a bootstrap over children. Precision is omitted because it depends on prevalence.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (fusion) | 0.878 ± 0.073 | 0.775 ± 0.108 | 0.714 | 0.837 | 0.568 | 0.886 [0.799, 0.961] |
| AFB (events) | 0.881 ± 0.088 | 0.779 ± 0.098 | 0.748 | 0.810 | 0.573 | 0.895 [0.817, 0.963] |
| AFB (gaze) | 0.755 ± 0.150 | 0.676 ± 0.130 | 0.585 | 0.767 | 0.378 | 0.748 [0.614, 0.870] |
| AFB (fusion) without the tracking-lost channel | 0.882 ± 0.081 | 0.765 ± 0.104 | 0.690 | 0.840 | 0.554 | 0.898 [0.816, 0.967] |
| Ablation: Raw | 0.913 ± 0.059 | 0.807 ± 0.094 | 0.753 | 0.860 | 0.629 | 0.915 [0.835, 0.976] |
| Ablation: Raw + Delta | 0.874 ± 0.083 | 0.765 ± 0.092 | 0.687 | 0.843 | 0.554 | 0.886 [0.798, 0.959] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.887 ± 0.081 | 0.772 ± 0.109 | 0.711 | 0.833 | 0.562 | 0.894 [0.808, 0.963] |
| Ablation: deviation scores only | 0.739 ± 0.105 | 0.674 ± 0.107 | 0.621 | 0.727 | 0.361 | 0.747 [0.603, 0.872] |
| Ablation: without cross-fitting | 0.875 ± 0.075 | 0.759 ± 0.095 | 0.688 | 0.830 | 0.535 | 0.888 [0.798, 0.957] |
| Random forest | 0.875 ± 0.086 | 0.738 ± 0.091 | 0.579 | 0.897 | 0.515 | 0.865 [0.768, 0.951] |
| SVM-RBF | 0.873 ± 0.085 | 0.730 ± 0.108 | 0.567 | 0.893 | 0.503 | 0.868 [0.771, 0.954] |
| MLP (balanced) | 0.851 ± 0.115 | 0.758 ± 0.104 | 0.663 | 0.853 | 0.545 | 0.870 [0.774, 0.951] |
| Reference: sex only | 0.713 ± 0.132 | 0.710 ± 0.134 | 0.854 | 0.567 | 0.439 | 0.709 [0.596, 0.820]ᵃ |
| Reference: age only | 0.493 ± 0.186 | 0.505 ± 0.136 | 0.507 | 0.503 | 0.004 | 0.463 [0.318, 0.623] |
| Reference: age + sex | 0.667 ± 0.148 | 0.704 ± 0.131 | 0.842 | 0.567 | 0.428 | 0.636 [0.487, 0.792] |
| Reference: data quality only | 0.769 ± 0.133 | 0.724 ± 0.115 | 0.602 | 0.847 | 0.483 | 0.758 [0.619, 0.888] |
| Reference: experiment identity | 0.633 ± 0.168 | 0.571 ± 0.128 | 0.671 | 0.470 | 0.148 | 0.636 [0.481, 0.781] |
| AFB (fusion) + sex | 0.921 ± 0.079 | 0.834 ± 0.100 | 0.814 | 0.853 | 0.684 | 0.921 [0.846, 0.981] |
| AFB (fusion) + data quality | 0.886 ± 0.076 | 0.760 ± 0.109 | 0.697 | 0.823 | 0.538 | 0.900 [0.821, 0.964] |

ᵃ Sex is binary, so the logistic model only reproduces the rule "boy = ASD", whose AUC is (sensitivity + specificity)/2 = (23/27 + 17/30)/2 = 0.709; we report the AUC of that rule, because pooling a two-valued score across folds with different intercepts gives a misleading 0.558.

AFB reaches a pooled AUC of 0.886 (95% CI 0.799 to 0.961), a balanced accuracy of 0.775 and an MCC of 0.568. The eye-movement event channels carry most of the signal (0.895 alone), while gaze position alone reaches 0.748.

**Sex.** Sex alone separates the groups with a balanced accuracy of 0.710, the same as age and sex together, because 23 of 27 analysed ASD children are boys against 13 of 30 TD children. AFB is above the sex rule (ΔAUC = 0.177, 95% CI 0.036 to 0.323, P = 0.012, just above the corrected level of 0.01), and adding the behavioural descriptors to sex raises the pooled AUC from 0.709 to 0.921 (ΔAUC = 0.212, 0.120 to 0.305, P < 0.001). Among boys only (23 ASD, 13 TD), where sex cannot contribute, AFB reaches 0.866 (0.692 to 0.983) and the Raw descriptors 0.886 (0.713 to 1.000). Age alone carries no signal (0.463). The behavioural signal is therefore not only a sex effect, although with 13 TD boys the boys-only estimate is imprecise.

**Recording quality.** ASD children lost tracking on 9.3% of samples against 2.8% for TD children, and they contributed less usable data (3.9 against 8.1 min after quality control; Table 3). A reference model built only from recording-quality measures reaches a pooled AUC of 0.758 (0.619 to 0.888); among boys, 0.689. AFB is significantly above it (ΔAUC = 0.128, 0.035 to 0.232, P = 0.006; among boys 0.177, P = 0.016), and adding the quality measures to AFB does not change it (0.900). Removing the tracking-lost channel leaves AFB unchanged (0.898; ΔAUC = −0.011, P = 0.49), but because the fixation, saccade and blink indicators sum to one minus the lost indicator, this does not remove tracking loss from the inputs. Part of the eye-tracking result is therefore shared with tracking quality, which in this paradigm is itself partly behavioural: a child who looks away from the screen loses tracking.

### 4.2 ASD-FEAT Task A: Diagnosis at 18, 24 and 36 Months (300 Child-Visits of 120 Children)

**Table 6:** Child-visit-level results for Task A (820 sessions; 45 ASD child-visits from 23 children), mean ± SD over 25 test folds (5 × 5), and pooled out-of-fold AUC with 95% CI from a bootstrap over children.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (fusion) | 0.620 ± 0.081 | 0.558 ± 0.073 | 0.310 | 0.806 | 0.097 | 0.617 [0.521, 0.705] |
| AFB (face) | 0.549 ± 0.086 | 0.508 ± 0.080 | 0.217 | 0.800 | 0.003 | 0.545 [0.425, 0.653] |
| AFB (gaze) | 0.672 ± 0.068 | 0.612 ± 0.082 | 0.538 | 0.687 | 0.171 | 0.677 [0.587, 0.758] |
| AFB (head) | 0.580 ± 0.094 | 0.543 ± 0.084 | 0.316 | 0.770 | 0.073 | 0.595 [0.485, 0.689] |
| Ablation: Raw | 0.584 ± 0.100 | 0.542 ± 0.088 | 0.337 | 0.747 | 0.066 | 0.585 [0.469, 0.688] |
| Ablation: Raw + Delta | 0.590 ± 0.098 | 0.546 ± 0.072 | 0.315 | 0.776 | 0.072 | 0.590 [0.482, 0.688] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.619 ± 0.079 | 0.560 ± 0.066 | 0.310 | 0.810 | 0.102 | 0.622 [0.526, 0.709] |
| Ablation: deviation scores only | 0.559 ± 0.105 | 0.560 ± 0.085 | 0.439 | 0.681 | 0.090 | 0.550 [0.465, 0.636] |
| Ablation: without cross-fitting | 0.614 ± 0.079 | 0.557 ± 0.071 | 0.310 | 0.804 | 0.094 | 0.614 [0.521, 0.702] |
| Ablation: one normative model for all ages | 0.622 ± 0.081 | 0.560 ± 0.077 | 0.310 | 0.810 | 0.101 | 0.621 [0.524, 0.708] |
| Random forest | 0.563 ± 0.082 | 0.500 ± 0.000 | 0.000 | 1.000 | 0.000 | 0.567 [0.460, 0.663] |
| SVM-RBF | 0.589 ± 0.096 | 0.495 ± 0.008 | 0.000 | 0.991 | −0.021 | 0.589 [0.480, 0.685] |
| MLP (balanced) | 0.605 ± 0.107 | 0.511 ± 0.040 | 0.102 | 0.921 | 0.032 | 0.610 [0.497, 0.713] |
| Reference: age + sex | 0.594 ± 0.094 | 0.555 ± 0.089 | 0.566 | 0.544 | 0.079 | 0.551 [0.427, 0.678] |
| Reference: tracking quality | 0.483 ± 0.090 | 0.473 ± 0.074 | 0.411 | 0.536 | −0.039 | 0.444 [0.356, 0.533] |
| Reference: expert-coded behaviours | 0.769 ± 0.051 | 0.675 ± 0.078 | 0.649 | 0.702 | 0.265 | 0.764 [0.675, 0.835] |

Automated video features give a weak signal: AFB reaches a pooled AUC of 0.617 (0.521 to 0.705), and gaze is the most informative modality (0.677). With children rather than child-visits as the resampling unit, the intervals widen, and AFB is not significantly better than age and sex (ΔAUC = 0.066, −0.114 to 0.229, P = 0.49) or than face alone (P = 0.063). Tracking quality carries no signal (0.444). The expert-coded behaviour summaries reach 0.764 (0.675 to 0.835), significantly above AFB (ΔAUC = −0.147, −0.242 to −0.045, P = 0.004). Evaluating only each child's latest analysed visit, so that every child counts once, gives 0.604 for AFB and 0.710 for the expert codes. At the 0.5 threshold, the tree and kernel baselines predict non-ASD for almost every child-visit, so their balanced accuracy is 0.50 although their AUC is 0.56 to 0.59.

### 4.3 ASD-FEAT Task B: 36-Month Outcome from 12-Month Sessions (227 Children)

**Table 7:** Child-level results for Task B (425 sessions; 33 children with ASD at 36 months), mean ± SD over 25 test folds, and pooled out-of-fold AUC with bootstrap 95% CI.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
|---|---|---|---|---|---|---|
| AFB (fusion) | 0.425 ± 0.099 | 0.463 ± 0.067 | 0.115 | 0.811 | −0.065 | 0.443 [0.331, 0.557] |
| AFB (face) | 0.445 ± 0.099 | 0.464 ± 0.078 | 0.121 | 0.807 | −0.066 | 0.443 [0.340, 0.549] |
| AFB (gaze) | 0.382 ± 0.085 | 0.417 ± 0.090 | 0.213 | 0.622 | −0.120 | 0.369 [0.265, 0.482] |
| AFB (head) | 0.492 ± 0.090 | 0.503 ± 0.068 | 0.307 | 0.699 | 0.005 | 0.484 [0.372, 0.602] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.429 ± 0.102 | 0.472 ± 0.069 | 0.121 | 0.823 | −0.051 | 0.437 [0.327, 0.552] |
| Ablation: deviation scores only | 0.510 ± 0.107 | 0.530 ± 0.111 | 0.544 | 0.517 | 0.045 | 0.486 [0.380, 0.592] |
| Random forest | 0.384 ± 0.092 | 0.500 ± 0.000 | 0.000 | 1.000 | 0.000 | 0.359 [0.257, 0.479] |
| MLP (balanced) | 0.430 ± 0.093 | 0.464 ± 0.048 | 0.050 | 0.878 | −0.076 | 0.410 [0.316, 0.507] |
| Reference: age + sex | 0.550 ± 0.122 | 0.547 ± 0.122 | 0.630 | 0.464 | 0.069 | 0.431 [0.331, 0.541] |
| Reference: tracking quality | 0.604 ± 0.090 | 0.571 ± 0.095 | 0.554 | 0.589 | 0.100 | 0.590 [0.487, 0.695] |
| Reference: expert-coded behaviours | 0.571 ± 0.104 | 0.556 ± 0.085 | 0.541 | 0.571 | 0.079 | 0.559 [0.453, 0.665] |

No model predicts the 36-month outcome from 12-month behaviour: every pooled AUC has a 95% CI that includes 0.5. Several automated models fall below 0.5, the expected pattern when there is no signal and cross-validation is run on small, imbalanced samples. Tracking quality (0.590) and expert codes (0.559) are also not significant.

### 4.4 Ablation

- **Temporal and entropy descriptors.** On the eye-tracking data, raw window statistics alone match the full model (0.915 vs 0.886; ΔAUC = −0.028, −0.091 to 0.024, P = 0.32). On Task A, Delta and MSE raise the pooled AUC from 0.585 to 0.622, a gain that is not significant (full model vs Raw, P = 0.44).
- **Normative deviation scores.** Deviation scores alone are weaker than the full model on both datasets (eye-tracking 0.747 vs 0.886, P = 0.002; Task A 0.550 vs 0.617, P = 0.23), and adding them to the descriptors changes nothing (eye-tracking ΔAUC = −0.007, P = 0.70; Task A −0.005, P = 0.71).
- **Cross-fitting and age norming.** Their effect on discrimination is negligible (Task A without cross-fitting ΔAUC = 0.002, P = 0.90; one reference for all ages −0.004, P = 0.49), because the logistic regression can down-weight a mis-calibrated score.

### 4.5 Primary Comparisons, Operating Point, Calibration and Permutation Tests

Table 8 collects the pre-specified comparisons (paired bootstrap over children; corrected significance level 0.01).

**Table 8:** Pre-specified primary comparisons of AFB (fusion) in pooled AUC.

| Dataset | Comparison | ΔAUC [95% CI] | P |
|---|---|---|---|
| Eye-tracking | AFB vs age + sex | +0.251 [0.054, 0.427] | 0.010 |
| Eye-tracking | AFB vs descriptor branch | −0.007 [−0.044, 0.022] | 0.67 |
| Eye-tracking | AFB vs sex rule | +0.177 [0.036, 0.323] | 0.012 |
| Eye-tracking | AFB vs data quality | +0.128 [0.035, 0.232] | 0.006 |
| Task A | AFB vs age + sex | +0.066 [−0.114, 0.229] | 0.49 |
| Task A | AFB vs descriptor branch | −0.005 [−0.029, 0.021] | 0.71 |
| Task A | AFB vs expert codes | −0.147 [−0.242, −0.045] | 0.004 |
| Task B | AFB vs age + sex | +0.012 [−0.143, 0.168] | 0.89 |
| Task B | AFB vs descriptor branch | +0.006 [−0.014, 0.028] | 0.56 |
| Task B | AFB vs expert codes | −0.116 [−0.283, 0.043] | 0.15 |

FIXEDSPEC_HERE

PERM_HERE

### 4.6 Comparison with the ASD-FEAT Paper's Protocol

The ASD-FEAT paper reports an AUC of 0.88 for human-coded features and 0.82 for its automated pipeline [@asdfeat], against 0.764 for the expert codes under our protocol. To locate the gap we moved the expert-code model one step at a time from our protocol to the one described in that paper (Table 9).

**Table 9:** Expert-coded behaviour model (logistic regression) under protocol variants; AUC mean ± SD over 5 repeats of the cross-validation, pooled per repeat.

| Step | Change | Units (ASD) | AUC |
|---|---|---|---|
| P0 | Our protocol: visits 18–36 months with usable video, child-visit unit, 5-fold grouped CV, class weights, expert codes only | 300 (45) | 0.761 ± 0.006 |
| P1 | + age and sex as inputs | 300 (45) | 0.811 ± 0.009 |
| P2 | + session instead of child-visit as unit | 820 (120) | 0.773 ± 0.008 |
| P3 | + SMOTE-Tomek resampling (synthetic minority oversampling, then Tomek-link cleaning) instead of class weights | 820 (120) | 0.772 ± 0.009 |
| P4 | + 10 folds instead of 5 | 820 (120) | 0.774 ± 0.007 |
| P5 | + sessions without usable video | 823 (121) | 0.780 ± 0.003 |
| P6 | + visits at 6 to 12 months | 1,675 (125) | 0.852 ± 0.004 |
| P7 | P6 with folds not grouped by child | 1,675 (125) | 0.864 ± 0.002 |

Two steps account for most of the difference. Adding age and sex raises the AUC by 0.05, and adding the 6- to 12-month visits raises it by a further 0.07, because almost no infant has an ASD diagnosis at those visits (4 of 852 sessions), so the model can separate them by age alone. Ungrouped folds add 0.01. Resampling and the number of folds matter little. Our tasks keep the age range narrow and leave age out of the behavioural models, so their AUCs measure behaviour rather than visit age.

### 4.7 What Drives the Predictions

EXPLAIN_HERE

### 4.8 Exploratory Extension: Social-Gaze Geometry

After the pre-specified analysis we added one exploratory channel to test whether gaze directed at the interacting adult, which drives the expert look-face code, could close the gap to the expert-coded model. The channel is the cosine between the child's image-plane gaze direction and the direction from the child's face to the adult's head box. Its sign convention was fixed by agreement with the frame-level look-face code on the first 60 sessions in file order (frame-level AUC 0.70); these sessions were not excluded from evaluation, so this choice used a small amount of label-related information, and the code itself was never a model input. It did not help: on Task A the social-gaze channel alone reached a pooled AUC of 0.591 (0.505 to 0.673) and fusion with it 0.616 (0.533 to 0.693); on Task B, 0.463 and 0.433.
