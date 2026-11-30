## 3 Materials and Methods

### 3.1 Datasets

Both datasets are public and were downloaded without registration; neither is redistributed with our code. Table 2 summarises them, Table 3 describes the analysed participants and Table 4 traces ASD-FEAT from the full release to the analysed samples.

**Table 2:** Public datasets used in this study. ADOS, Autism Diagnostic Observation Schedule; DSM-5, Diagnostic and Statistical Manual of Mental Disorders, 5th edition; CARS, Childhood Autism Rating Scale; AU, action unit.

| | ASD-FEAT [@asdfeat] | Eye-tracking dataset [@cilia] |
|---|---|---|
| Access | Zenodo, doi:10.5281/zenodo.22261227 (version used: the release of 2026, files verified by SHA-256) | Figshare, doi:10.6084/m9.figshare.20113592 |
| Licence or terms | Research use only: cite the dataset, no re-identification, no commercial diagnostic use; OpenFace 2.0 and Gaze360 non-commercial terms apply | CC BY 4.0 |
| Participants | 318 infants (high- and low-familial-likelihood siblings), 1,846 sessions | 59 children aged 2.7–12.9 years: 29 ASD, 30 TD |
| Setting | 3-min play with an examiner or a parent, fixed camera, visits at 6, 9, 12, 18, 24 and 36 months | SMI RED eye tracker while watching 25 image and video stimuli |
| Released signals | Per-frame 68 facial and 56 eye landmarks, 35 AU channels, Gaze360 gaze, adult-head and toy boxes (30 Hz); expert codes of looking, smiling and vocalising | Raw gaze samples, event class, point of regard, pupil size (some files) |
| Labels | Best-estimate clinical diagnosis per visit (ADOS and DSM-5) and at 36 months | Clinical diagnosis; CARS score for ASD |
| Used here | Task A: 18-, 24- and 36-month sessions; Task B: 12-month sessions | 375 child-by-experiment recordings of 57 children |

**ASD-FEAT.** The data come from a longitudinal infant-sibling study run under institutional review board approval, with written informed consent from a parent or guardian; the de-identified feature release was itself approved by the originating institute's review board [@asdfeat]. Only derived features are released. The cohort is enriched for ASD because it oversamples younger siblings of autistic children, so prevalence-dependent quantities such as precision do not transfer to population screening. Children whose 36-month outcome is not ASD are called non-ASD here rather than TD, because the cohort includes high-likelihood siblings with other developmental concerns.

**Eye-tracking dataset.** Cilia et al. recorded children in France watching static images and short videos designed to elicit social attention [@cilia]. The release gives one file per experiment, each including only the children who took part in it, so children contribute different numbers of experiments. We treat each child-by-experiment pair as one recording and evaluate at the child level. Two ASD children listed in the metadata (IDs 12 and 16) do not appear in any recording file, leaving 57. The groups differ in sex ratio, in recording quality and in how much usable data each child contributes (Table 3); Section 4.1 tests how far these differences alone predict the diagnosis.

**Table 3:** Analysed participants. Age in years (eye-tracking) or months (ASD-FEAT); mean ± SD and range. Tracking loss is the share of raw samples that the eye tracker marks as lost; analysed duration counts the windows kept after quality control.

| | Eye-tracking ASD | Eye-tracking TD | ASD-FEAT A, ASD at any visit | ASD-FEAT A, never ASD | ASD-FEAT B, ASD at 36 months | ASD-FEAT B, non-ASD |
|---|---|---|---|---|---|---|
| Children | 27 | 30 | 23 | 97 | 33 | 194 |
| Boys | 23 (85%) | 13 (43%) | 15 (65%) | 43 (44%) | 21 (64%) | 104 (54%) |
| Age | 7.6 ± 2.7 (2.7–12.3) | 8.0 ± 2.9 (3.7–12.9) | 18, 24, 36 | 18, 24, 36 | 12 | 12 |
| Evaluation units | 27 children | 30 children | 45 ASD child-visits | 255 non-ASD child-visits | 33 children | 194 children |
| Recordings per unit | 5.3 ± 2.2 experiments | 7.7 ± 3.4 experiments | 2.7 sessions | 2.8 sessions | 2.0 sessions | 1.9 sessions |
| Native sampling rate (children) | 60 Hz: 5; about 50 Hz: 22 | 60 Hz: 8; about 50 Hz: 22 | 30 Hz video | 30 Hz video | 30 Hz video | 30 Hz video |
| Tracking loss | 9.3% ± 7.0% | 2.8% ± 2.4% | | | | |
| Analysed duration | 3.9 ± 2.7 min | 8.1 ± 4.4 min | | | | |

In Task A, 9 of the 120 children change diagnosis between visits; each child-visit keeps its own visit-level label, and all visits of a child are always in the same cross-validation fold.

**Table 4:** Participant flow for ASD-FEAT (318 infants, 1,846 sessions in the release). Counts are sessions / child-visits / children, with ASD units in brackets.

| Step | Task A (18, 24, 36 months) | Task B (12 months) |
|---|---|---|
| Sessions at the task ages | 916 / 336 / 134 | 470 / 252 / 252 |
| With a clinical label for the target | 823 / 301 (45) / 120 (23) | 428 / 230 (34) / 230 (34) |
| Readable, at least ten valid 6-s windows | 820 / 300 (45) / 120 (23) | 425 / 227 (33) / 227 (33) |
| With expert codes available (analysed) | 820 / 300 (45) / 120 (23) | 425 / 227 (33) / 227 (33) |
| Sessions excluded for tracking, non-ASD vs ASD | 2 of 702 vs 1 of 121 | 2 of 361 vs 1 of 67 |

Tracking-based exclusion is rare and similar across groups (Table 4), so it is unlikely to bias ASD-FEAT results; the share of untracked frames is nevertheless tested as a reference model in Section 4.2.

### 3.2 Behavioural Channels

A recording i is a multichannel time series X_i ∈ ℝ^{T_i × C}, with channels grouped into modalities: head, gaze and face for ASD-FEAT, and gaze and events for the eye-tracking data. In ASD-FEAT, frames where the face tracker fails (OpenFace success = 0 or confidence < 0.5) are set to missing.

For ASD-FEAT we derive 29 channels at 15 Hz from the released 30 Hz features:

- Head (6): roll from the outer eye corners; a yaw proxy, the horizontal offset of the nose tip between the jaw ends normalised by face width; a pitch proxy, the vertical position of the nose tip between the eye line and the chin; log inter-ocular distance (distance to camera); and the face-centre coordinates.
- Gaze (3): the Gaze360 3-D gaze direction [@gaze360].
- Face (20): eye aspect ratio, mouth aspect ratio, a facial-asymmetry index (mean distance between each left landmark and the mirror image of its right partner, divided by inter-ocular distance) and the 17 OpenFace AU intensities [@openface].

The expert behaviour codes released with ASD-FEAT are never model inputs; they serve only as a reference model. For the eye-tracking data we use six channels on a common 30 Hz grid (the raw data mix 50 Hz and 60 Hz sessions): the binocular point of regard (x, y) and four 0/1 indicators of the event class reported by the tracker (fixation, saccade, blink, tracking lost). Pupil diameter is excluded because it is missing in 8 of the 25 experiment files, which would make its availability a proxy for the experiment.

### 3.3 Window Descriptors

Missing samples are linearly interpolated over gaps of up to 0.5 s in ASD-FEAT (8 frames at 15 Hz) and up to 0.2 s in the eye-tracking data (6 samples at 30 Hz); longer gaps stay missing. Each recording is then cut into windows of length L with stride s (ASD-FEAT: L = 6 s, s = 3 s; eye-tracking: L = 4 s, s = 2 s), and windows with more than 50% missing samples in any channel are discarded. ASD-FEAT sessions need at least ten valid windows and eye-tracking recordings at least three. For window w and channel c we compute ten descriptors in three families:

- Raw (4): mean, standard deviation, 25th and 75th percentiles.
- Delta (3): with Δx_t = x_t − x_{t−1}, the mean and 90th percentile of |Δx| and the standard deviation of Δx.
- MSE (3): sample entropy SampEn(m = 2, r = 0.2·SD of the window) of the coarse-grained series at scales τ = 1, 2, 3 [@costa; @richman].

The coarse-grained series at scale τ and the sample entropy are

```latex
y_j^{(\tau)} = \frac{1}{\tau}\sum_{t=(j-1)\tau+1}^{j\tau} x_t, \qquad \mathrm{SampEn}(m,r) = -\ln\frac{A}{B}
```

where B and A count pairs of templates of length m and m + 1 within Chebyshev distance r. When A or B is zero, SampEn is undefined and we substitute its upper bound ln[(N − m)(N − m − 1)/2]; this happened for 0.007% of entropy values in the eye-tracking data and 1.8% in ASD-FEAT. For the 0/1 event channels, SampEn measures how irregularly the tracker switches between event classes. Stacking the families over all channels gives a descriptor vector z_{i,w} ∈ ℝ^{10C} per window.

### 3.4 Normative Deviation Branch

For each modality we fit a normative model on the windows of non-ASD training recordings only: z is standardised and PCA keeps the k components that explain 90% of the variance. For a window with standardised descriptor z̃ and PCA loading matrix P, the squared prediction error and Hotelling's statistic are [@jackson]

```latex
\mathrm{SPE} = \lVert \tilde{z} - P P^{\top}\tilde{z} \rVert^2, \qquad T^2 = \sum_{k=1}^{K} \frac{p_k^2}{\lambda_k}, \quad p = P^{\top}\tilde{z}
```

where λ_k is the variance of component k. The deviation profile of a recording has six entries per modality: the mean and 90th percentile of ln(1 + SPE) and of ln(1 + T²) over its windows, and the share of windows whose SPE and T² exceed the 95th percentile of the reference windows. These scores say how far a child's behaviour lies from the non-ASD range, which is the explanation the normative branch is meant to provide [@marquand].

Two safeguards keep the scores honest. Cross-fitting: training recordings are scored by normative models fitted on three of four subject-disjoint inner folds, as in double machine learning [@chernozhukov], because a model scores its own training windows too well. Age norming: in Task A a separate normative model is fitted for each visit age, and each recording is scored against the model for its own age.

### 3.5 Classifier

The recording-level feature vector concatenates the mean and standard deviation over windows of every descriptor and the deviation profiles of all modalities. A class-balanced L2-regularised logistic regression is trained on it, with the regularisation strength C ∈ {10⁻³, …, 1} chosen by subject-grouped inner cross-validation. Recording probabilities are averaged over the recordings of an evaluation unit (a child, or a child at one visit). Figure 1 shows the pipeline; Algorithm 1 gives one outer split.

**Algorithm 1:** AFB for one outer cross-validation split

1. Compute window descriptors z_{i,w} for every training and test recording.
2. Split the training children into four inner folds. For each inner fold, fit a normative PCA per modality (and per age) on the non-ASD windows of the other three folds and compute deviation profiles for the held-out fold.
3. Fit the normative PCA on all non-ASD training windows and compute deviation profiles for the test recordings.
4. Standardise recording features with training statistics and fit the logistic regression, with C chosen by inner grouped cross-validation.
5. Predict test-recording probabilities and average them per evaluation unit.
FIGURE1_HERE

### 3.6 Evaluation Protocol

All results come from repeated, stratified, subject-grouped 5-fold cross-validation: every recording of a child is in the same fold, so no child is ever in both training and test data. We use 10 repeats for the eye-tracking data and 5 repeats for each ASD-FEAT task. Everything that depends on data (normative PCA, standardisation, C, decision thresholds) is fitted inside the training part of each outer split. Window lengths, scales, the 90% PCA variance and the 0.5 default threshold were fixed before the experiments.

**Tasks.** ASD-FEAT Task A predicts the best-estimate clinical diagnosis at the visit from sessions at 18, 24 and 36 months; the unit is the child-visit, averaging the sessions with different partners. Task B predicts the diagnosis at 36 months from 12-month sessions; the unit is the child. In the eye-tracking data the unit is the child, averaging one recording per experiment.

**Primary estimate and metrics.** The primary estimate is the pooled out-of-fold AUC: each unit's probability is averaged over repeats and a single AUC is computed. Its 95% confidence interval (CI) comes from 2,000 bootstrap resamples of children, so that child-visits of the same child in Task A are resampled together. We also give mean ± SD over folds of AUC, balanced accuracy, sensitivity, specificity and the Matthews correlation coefficient (MCC). Because the default threshold of 0.5 is not a clinical operating point, we also report sensitivity at a target specificity of 0.80, with the threshold chosen in each outer training set from inner cross-validated predictions and then applied unchanged to the test fold. Precision-recall AUC (PR-AUC), the Brier score and calibration slope describe the probabilities [@saito].

**Statistical tests.** Differences in pooled AUC are tested with a paired bootstrap over children. We pre-specify three primary comparisons per dataset: the full model against the age-and-sex reference, against its own descriptor branch without deviation scores, and, for ASD-FEAT, against the expert-code reference; we add the comparison against sex alone and against data quality alone for the eye-tracking data. These are judged at a Bonferroni-corrected level of 0.05/5 = 0.01. All other comparisons are exploratory and reported with uncorrected P values. A label-permutation test [@ojala] reruns the whole pipeline after permuting diagnoses between children.

**Compared models.**

- AFB with all modalities (fusion) and with each modality alone.
- Ablations: Raw only; Raw + Delta; Raw + Delta + MSE without deviation scores (the descriptor branch); deviation scores only; the full model without cross-fitting; and, for Task A, one normative model for all ages.
- Baselines on the descriptor-branch features: random forest (500 trees), RBF-kernel support vector machine (SVM) and a one-hidden-layer multilayer perceptron (MLP, 64 units). All use equal class weighting; the MLP, which has no class-weight option, is trained on a randomly oversampled, balanced training set.
- Reference models (logistic regression): sex only; age only; age and sex; data quality only (eye-tracking: tracking-loss share, loss episodes per minute, native sampling rate, recorded duration and number of trials; ASD-FEAT: share of untracked frames and number of valid windows); experiment identity (eye-tracking); and the expert-coded behaviour summaries released with ASD-FEAT (frequency, duration, rate and proportion of looking at the face, looking at the object, smiling, vocalising, social smiling and social vocalising) [@asdfeat].

**Implementation.** Python 3.13, scikit-learn 1.9.1 [@sklearn], imbalanced-learn 0.14.2, NumPy, pandas and Numba.
