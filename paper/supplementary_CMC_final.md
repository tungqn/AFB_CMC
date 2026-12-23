Evaluating Temporal Facial, Head-Movement and Gaze Behaviour Descriptors for Autism Screening in Children: A Reproducible Benchmark on Two Public Datasets

Nguyen Trong Tung, Do Nang Toan and Dang Vinh

# S1 Full Results on the Eye-Tracking Dataset

**Table S1:** Full version of Table 5, with every model evaluated on the eye-tracking dataset; metrics are computed as in Table 5. ᵃ See the note under Table 5.

| **Model**                                       | **AUC**       | **Bal. acc.** | **Sens.** | **Spec.** | **MCC** | **Pooled AUC \[95% CI\]** |
|-------------------------------------------------|---------------|---------------|-----------|-----------|---------|---------------------------|
| AFB (fusion)                                    | 0.878 ± 0.073 | 0.775 ± 0.108 | 0.714     | 0.837     | 0.568   | 0.886 \[0.799, 0.961\]    |
| AFB (events)                                    | 0.881 ± 0.088 | 0.779 ± 0.098 | 0.748     | 0.810     | 0.573   | 0.895 \[0.817, 0.963\]    |
| AFB (gaze)                                      | 0.755 ± 0.150 | 0.676 ± 0.130 | 0.585     | 0.767     | 0.378   | 0.748 \[0.614, 0.870\]    |
| AFB (fusion) without the tracking-lost channel  | 0.882 ± 0.081 | 0.765 ± 0.104 | 0.690     | 0.840     | 0.554   | 0.898 \[0.816, 0.967\]    |
| Ablation: Raw                                   | 0.913 ± 0.059 | 0.807 ± 0.094 | 0.753     | 0.860     | 0.629   | 0.915 \[0.835, 0.976\]    |
| Ablation: Raw + Delta                           | 0.874 ± 0.083 | 0.765 ± 0.092 | 0.687     | 0.843     | 0.554   | 0.886 \[0.798, 0.959\]    |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.887 ± 0.081 | 0.772 ± 0.109 | 0.711     | 0.833     | 0.562   | 0.894 \[0.808, 0.963\]    |
| Ablation: deviation scores only                 | 0.739 ± 0.105 | 0.674 ± 0.107 | 0.621     | 0.727     | 0.361   | 0.747 \[0.603, 0.872\]    |
| Ablation: without cross-fitting                 | 0.875 ± 0.075 | 0.759 ± 0.095 | 0.688     | 0.830     | 0.535   | 0.888 \[0.798, 0.957\]    |
| Random forest                                   | 0.875 ± 0.086 | 0.738 ± 0.091 | 0.579     | 0.897     | 0.515   | 0.865 \[0.768, 0.951\]    |
| SVM-RBF                                         | 0.873 ± 0.085 | 0.730 ± 0.108 | 0.567     | 0.893     | 0.503   | 0.868 \[0.771, 0.954\]    |
| MLP (balanced)                                  | 0.851 ± 0.115 | 0.758 ± 0.104 | 0.663     | 0.853     | 0.545   | 0.870 \[0.774, 0.951\]    |
| 1D-CNN (exploratory)                            | 0.775 ± 0.137 | 0.700 ± 0.115 | 0.613     | 0.787     | 0.426   | 0.772 \[0.638, 0.892\]    |
| GRU (exploratory)                               | 0.829 ± 0.099 | 0.721 ± 0.122 | 0.653     | 0.790     | 0.462   | 0.835 \[0.722, 0.933\]    |
| Reference: sex only                             | 0.713 ± 0.132 | 0.710 ± 0.134 | 0.854     | 0.567     | 0.439   | 0.558 \[0.398, 0.723\]ᵃ   |
| Reference: age only                             | 0.493 ± 0.186 | 0.505 ± 0.136 | 0.507     | 0.503     | 0.004   | 0.463 \[0.318, 0.623\]    |
| Reference: age + sex                            | 0.667 ± 0.148 | 0.704 ± 0.131 | 0.842     | 0.567     | 0.428   | 0.636 \[0.487, 0.792\]ᵃ   |
| Reference: data quality only                    | 0.769 ± 0.133 | 0.724 ± 0.115 | 0.602     | 0.847     | 0.483   | 0.758 \[0.619, 0.888\]    |
| Reference: experiment identity                  | 0.633 ± 0.168 | 0.571 ± 0.128 | 0.671     | 0.470     | 0.148   | 0.636 \[0.481, 0.781\]    |
| AFB (fusion) + sex                              | 0.921 ± 0.079 | 0.834 ± 0.100 | 0.814     | 0.853     | 0.684   | 0.921 \[0.846, 0.981\]    |
| AFB (fusion) + data quality                     | 0.886 ± 0.076 | 0.760 ± 0.109 | 0.697     | 0.823     | 0.538   | 0.900 \[0.821, 0.964\]    |

# S2 What Drives the Predictions

Because AFB is linear, its predictions can be read at two levels. At the feature level, we refitted the fusion model in every training fold (5 folds × 5 repeats) and averaged the standardised coefficients (Table S2). On the eye-tracking data, no single channel dominates: blink indicators carry 20% of the total absolute coefficient weight, vertical gaze position 19%, fixation 17%, saccade 13%, horizontal gaze 12%, deviation scores 11% and the tracking-lost indicator 8%. The largest coefficients describe how variable a child’s behaviour is from window to window (the across-window SD of vertical-gaze sample entropy and of blink rate), and every top coefficient keeps the same sign in all 25 refits. Because C is tuned anew in each refit, the SD of a coefficient mostly reflects differences in C; sign consistency is therefore the more useful stability measure. Because neighbouring features (for example fixation mean and SD) are strongly correlated, single coefficients should be read as describing a channel rather than one statistic.

**Table S2:** Largest standardised coefficients of the fusion model on the eye-tracking data, mean ± SD over 25 training-fold refits. Positive values point towards ASD. “Window SD” is the standard deviation over a recording’s windows; “top-10 share” is the share of refits in which the feature is among the ten largest.

| **Descriptor**                                                            | **Coefficient** | **Top-10 share** |
|---------------------------------------------------------------------------|-----------------|------------------|
| Vertical gaze, sample entropy at scale 1 (window SD)                      | +0.48 ± 0.45    | 0.84             |
| Blink indicator, 90th percentile of absolute change (window SD)           | +0.43 ± 0.43    | 0.64             |
| Fixation indicator, SD (window SD)                                        | −0.41 ± 0.44    | 0.44             |
| Blink indicator, mean (window SD)                                         | +0.36 ± 0.26    | 0.88             |
| Gaze modality, share of windows with T² above the non-ASD 95th percentile | +0.33 ± 0.34    | 0.48             |
| Fixation indicator, mean (window SD)                                      | +0.32 ± 0.39    | 0.24             |
| Vertical gaze, mean absolute change (window mean)                         | +0.31 ± 0.34    | 0.32             |
| Saccade indicator, mean (window SD)                                       | −0.31 ± 0.36    | 0.36             |

At the child level, the normative branch gives a direct reading: the share of a child’s windows outside the 95th percentile of non-ASD training windows. Computed out of fold, TD children have 6.3% of event windows outside that range, close to the 5% expected by construction, whereas ASD children have 13.7% (median 4.1% vs 8.5%). This share alone separates the groups with an AUC of 0.65 (SPE) to 0.72 (T²). Such a statement (“this child’s eye-movement events lie outside the typical range in 14% of 4-s windows”) is easy to communicate, but it discriminates less well than the descriptors themselves. We therefore offer it as a description of a child’s behaviour, not as the basis for classification.

On ASD-FEAT Task A, the coefficients tell a different story. The tuned regularisation is strong, the coefficients are small (largest \|β\| = 0.12, against 0.48 on the eye-tracking data), and their SD over the 25 refits exceeds their mean, so no single feature is stable. Only three features are among the ten largest in at least 88% of refits, all describing vertical gaze: the across-window SD of the within-window SD of vertical gaze (β = −0.12), the mean sample entropy of vertical gaze at scale 1 (β = +0.11) and the across-window SD of its lower quartile (β = −0.10). Face channels hold 66% of the absolute weight, head 19%, gaze 13% and deviation scores 3%. This is close to the number of channels per modality (20, 6 and 3 of 29), so per channel gaze carries about 1.3 times its share. Multiscale entropy features carry 36% of the weight and first-difference features 27%. Because Task A does not beat the permutation null, we do not read these coefficients as behavioural markers. They only show that the weak signal lies mainly in vertical gaze, consistent with gaze being the strongest single modality (0.677).

# S3 Exploratory Extension: Social-Gaze Geometry

After the main analysis, we added one exploratory channel to test whether gaze directed at the interacting adult, which drives the expert look-face code, could close the gap to the expert-coded model. The channel is the cosine between the child’s image-plane gaze direction and the direction from the child’s face to the adult’s head box. Its sign convention was fixed by agreement with the frame-level look-face code on the first 60 sessions in file order (frame-level AUC 0.70). These sessions were not excluded from evaluation, so this choice used a small amount of label-related information; the code itself was never a model input. The channel did not help: on Task A, the social-gaze channel alone reached a pooled AUC of 0.591 (0.505 to 0.673) and fusion with it 0.616 (0.533 to 0.693); on Task B, 0.463 and 0.433.
