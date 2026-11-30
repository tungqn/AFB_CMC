AFB is linear, so its predictions can be read at two levels. At the level of features, we refitted the fusion model in every training fold (5 folds × 5 repeats) and averaged the standardised coefficients (Table 10). On the eye-tracking data, no single channel dominates: blink indicators carry 20% of the total absolute coefficient weight, vertical gaze position 19%, fixation 17%, saccade 13%, horizontal gaze 12%, deviation scores 11% and the tracking-lost indicator 8%. The largest coefficients describe how variable a child's behaviour is from window to window (the across-window SD of vertical-gaze sample entropy and of blink rate), and every top coefficient keeps the same sign in all 25 refits.

**Table 10:** Largest standardised coefficients of the fusion model on the eye-tracking data, mean ± SD over 25 training-fold refits. Positive values point towards ASD. "Window SD" is the standard deviation over a recording's windows; "top-10 share" is the share of refits in which the feature is among the ten largest.

| Descriptor | Coefficient | Top-10 share |
|---|---|---|
| Vertical gaze, sample entropy at scale 1 (window SD) | +0.48 ± 0.45 | 0.84 |
| Blink indicator, 90th percentile of absolute change (window SD) | +0.43 ± 0.43 | 0.64 |
| Fixation indicator, SD (window SD) | −0.41 ± 0.44 | 0.44 |
| Blink indicator, mean (window SD) | +0.36 ± 0.26 | 0.88 |
| Gaze modality, share of windows with T² above the non-ASD 95th percentile | +0.33 ± 0.34 | 0.48 |
| Fixation indicator, mean (window SD) | +0.32 ± 0.39 | 0.24 |
| Vertical gaze, mean absolute change (window mean) | +0.31 ± 0.34 | 0.32 |
| Saccade indicator, mean (window SD) | −0.31 ± 0.36 | 0.36 |

At the level of the child, the normative branch gives a direct reading: the share of a child's windows that fall outside the 95th percentile of non-ASD training windows. Computed out of fold, TD children have 6.3% of event windows outside that range, close to the 5% expected by construction, while ASD children have 13.7% (median 4.1% vs 8.5%); this share alone separates the groups with an AUC of 0.65 (SPE) to 0.72 (T²). Such a statement ("this child's eye-movement events lie outside the typical range in 14% of 4-s windows") is easy to communicate, but it discriminates less well than the descriptors themselves, so we offer it as a description of a child's behaviour, not as the basis for classification.
