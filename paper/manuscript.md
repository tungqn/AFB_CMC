# placeholder


## 1 Introduction

Early identification of autism spectrum disorder (ASD) enables earlier intervention, yet standardised diagnostic assessment is time-consuming and depends on specialists. Video of a child's face during ordinary interaction is cheap to collect and carries behavioural markers that clinicians already attend to: where the child looks, how the head moves, and how facial expressions unfold over time. Children with ASD differ from typically developing (TD) peers in gaze allocation to faces [1,2], in head-movement dynamics [3,4], and in the complexity of facial dynamics [5].

Three obstacles limit the use of these signals. First, labelled ASD video is scarce and rarely shareable, so many published models are trained and tested on small private collections that cannot be inspected or replicated. Second, small samples make it easy to over-fit: when recordings of the same child appear in both training and test folds, or when evaluation choices are tuned on the test data, reported accuracies can far exceed what a model achieves on new children [6,7]. Third, a screening aid has to be explainable to clinicians, and a good score is only trustworthy if it is not driven by group differences in sex, age or data quality that the model can exploit.

This paper addresses all three with an open, explainable baseline pipeline, AFB (Atypical Facial Behaviour). AFB describes facial, head and gaze time series with sliding-window statistics, first-difference dynamics and multiscale entropy (MSE), and adds a normative branch that measures how far each window lies from the range of non-ASD children with principal component analysis (PCA). It is a feature-and-linear-model pipeline, not a neural network, and it is trained and evaluated only on public datasets that any reader can download. Every result comes from subject-disjoint repeated cross-validation with confidence intervals, and every model is set against simple reference models built from sex, age, data quality and expert behaviour codes. The aim is not a stronger classifier, but an honest measure, on open data, of how much temporal facial, head and gaze descriptors contribute to ASD screening, what drives their predictions, and where they fall short of expert behavioural coding. Because the pipeline is linear and its normative branch states how far a child's behaviour lies from the non-ASD range, it also lets us test a common premise of explainable AI in healthcare: that the most readable representation of a prediction is also the most informative one.

The contributions are:

1. **A reproducible benchmark on public data.** We evaluate on ASD-FEAT [8], a 2026 release of per-frame facial landmark, action-unit (AU) and gaze features from 1,846 play sessions of 318 infants, and on an openly licensed eye-tracking dataset of 59 children [9]. Both use subject-disjoint repeated cross-validation, child-level confidence intervals and label-permutation tests, and all code is released so that every number can be reproduced.
2. **Confound and data-quality analysis as part of the benchmark.** For every task we report reference models built from sex, age, recording quality and, for ASD-FEAT, expert-coded behaviour, and we test whether the behavioural descriptors add information beyond them. On the eye-tracking data, tracking quality alone reaches an area under the receiver operating characteristic curve (AUC) of 0.758 and sex alone separates the groups with a balanced accuracy of 0.71, so these checks change how the headline result must be read.
3. **Evidence on what drives the predictions.** Ablations, coefficient analysis and a reproduction of the original ASD-FEAT evaluation protocol show that simple window statistics match the full pipeline, that normative deviation scores add no discriminative information, that automated video features remain well below expert coding of social behaviour, and that 12-month behaviour does not predict the 36-month diagnosis.

Section 2 reviews related work, Section 3 describes the data, the pipeline and the evaluation protocol, Section 4 reports the results, Section 5 discusses them and Section 6 concludes.


## 2 Related Work

### 2.1 Facial Behaviour and Its Dynamics

Children with ASD show atypical facial expressiveness and reduced attention to faces compared with TD children [1,2]. Computer-vision studies have quantified these differences from video: Hashemi et al. measured head turns, gaze and affect during structured tasks [10], and Campbell et al. found atypical attention to social stimuli in toddlers from tablet-camera video [11]. Krishnappa Babu et al. applied multiscale entropy to landmark trajectories of the eyebrow and mouth regions and reported more complex, less predictable facial dynamics in autistic children [5]. Multiscale entropy [12], built on sample entropy [13], summarises the irregularity of a signal at several time scales with few parameters. Face-based attention recognition [14] and the wider literature on face-based ASD detection [15] mostly classify single images, which ignores these dynamics.

### 2.2 Gaze and Head Movement

Reduced looking at the eyes and face and shorter, more scattered fixations are among the most replicated findings in ASD [1,16,17]. Eye-tracking classifiers have used fixation and saccade statistics with ensembles [18,19] and scanpath images with convolutional networks [20]. Martin et al. found that children with ASD move the head faster and over a wider range when viewing social stimuli [3], Zhao et al. reported less stable head movement during face-to-face conversation [4], and Su et al. jointly modelled head and eye behaviour in a social-interaction paradigm [21].

### 2.3 Normative Modelling and Evaluation Under Small Samples

Normative models describe the typical range of a measure in a reference population and score individuals by their deviation from it, which suits heterogeneous conditions such as ASD and gives each prediction a direct reading as a distance from the typical range [22]. PCA residual (squared prediction error, SPE) and Hotelling T² statistics are the classical way to do this for multivariate data [23]. With small clinical samples, cross-validation estimates have wide error bars [6], and leakage between training and test data, for example recordings of one child in both, is a common cause of inflated results in machine-learning-based science [7]. Label-permutation tests [24] and precision-recall analysis under class imbalance [25] are standard safeguards.

### 2.4 Public ASD Behaviour Datasets and Published Results

Most video-based ASD studies use private data. Public resources include the eye-tracking recordings of 59 children released by Cilia et al. [9], the MMASD therapy-session dataset, which has no comparison group [26], and, since 2026, ASD-FEAT, which releases per-frame OpenFace [27] and Gaze360 [28] features with clinical outcomes for an infant-sibling cohort [8].

Several studies report results on the Cilia et al. data (Table 1). Near-perfect accuracies come from protocols that split individual gaze samples rather than children into training and test sets, so the same child's samples appear on both sides; such numbers measure recognition of individuals rather than of diagnosis. The one study we found with participant-level validation pooled these data with a second dataset and reports AUCs of 0.81 to 0.86, close to our estimates.

**Table 1:** Published results on the Cilia et al. eye-tracking dataset. Splitting unit as described in each paper; "sample-level" means that rows of gaze data were split without grouping by child.

| Study | Input and model | Validation and splitting unit | Reported result |
|---|---|---|---|
| Cilia et al. 2022 [9] | Dataset release | No classification reported | — |
| Ahmed et al. 2023 [29] | 16 selected gaze features per sample; LSTM, CNN-LSTM, GRU, BiLSTM | Train/test split of about 1.17 million samples; no grouping by child described | Accuracy 96.4–98.3% |
| Al-Adhaileh et al. 2025 [30] | Gaze features per sample; LSTM, CNN-LSTM | Stratified 5-fold CV over about 1.05 million samples; fold sizes indicate sample-level splits | Accuracy 99.7–99.8% |
| El Ayat et al. 2026 [31] | 128 window features; GNN, BiLSTM, MLP; Cilia data pooled with Saliency4ASD (84 children) | Leave-one-subject-out (participant level) | AUC 0.81–0.86 |
| This work | Window descriptors (+ normative deviation); logistic regression | Repeated 5-fold CV grouped by child | Pooled AUC 0.886 (0.799–0.961) |


## 3 Materials and Methods

### 3.1 Datasets

Both datasets are public and were downloaded without registration; neither is redistributed with our code. Table 2 summarises them, Table 3 describes the analysed participants and Table 4 traces ASD-FEAT from the full release to the analysed samples.

**Table 2:** Public datasets used in this study. ADOS, Autism Diagnostic Observation Schedule; DSM-5, Diagnostic and Statistical Manual of Mental Disorders, 5th edition; CARS, Childhood Autism Rating Scale; AU, action unit.

| | ASD-FEAT [8] | Eye-tracking dataset [9] |
|---|---|---|
| Access | Zenodo, doi:10.5281/zenodo.22261227 (version used: the release of 2026, files verified by SHA-256) | Figshare, doi:10.6084/m9.figshare.20113592 |
| Licence or terms | Research use only: cite the dataset, no re-identification, no commercial diagnostic use; OpenFace 2.0 and Gaze360 non-commercial terms apply | CC BY 4.0 |
| Participants | 318 infants (high- and low-familial-likelihood siblings), 1,846 sessions | 59 children aged 2.7–12.9 years: 29 ASD, 30 TD |
| Setting | 3-min play with an examiner or a parent, fixed camera, visits at 6, 9, 12, 18, 24 and 36 months | SMI RED eye tracker while watching 25 image and video stimuli |
| Released signals | Per-frame 68 facial and 56 eye landmarks, 35 AU channels, Gaze360 gaze, adult-head and toy boxes (30 Hz); expert codes of looking, smiling and vocalising | Raw gaze samples, event class, point of regard, pupil size (some files) |
| Labels | Best-estimate clinical diagnosis per visit (ADOS and DSM-5) and at 36 months | Clinical diagnosis; CARS score for ASD |
| Used here | Task A: 18-, 24- and 36-month sessions; Task B: 12-month sessions | 375 child-by-experiment recordings of 57 children |

**ASD-FEAT.** The data come from a longitudinal infant-sibling study run under institutional review board approval, with written informed consent from a parent or guardian; the de-identified feature release was itself approved by the originating institute's review board [8]. Only derived features are released. The cohort is enriched for ASD because it oversamples younger siblings of autistic children, so prevalence-dependent quantities such as precision do not transfer to population screening. Children whose 36-month outcome is not ASD are called non-ASD here rather than TD, because the cohort includes high-likelihood siblings with other developmental concerns.

**Eye-tracking dataset.** Cilia et al. recorded children in France watching static images and short videos designed to elicit social attention [9]. The release gives one file per experiment, each including only the children who took part in it, so children contribute different numbers of experiments. We treat each child-by-experiment pair as one recording and evaluate at the child level. Two ASD children listed in the metadata (IDs 12 and 16) do not appear in any recording file, leaving 57. The groups differ in sex ratio, in recording quality and in how much usable data each child contributes (Table 3); Section 4.1 tests how far these differences alone predict the diagnosis.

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
- Gaze (3): the Gaze360 3-D gaze direction [28].
- Face (20): eye aspect ratio, mouth aspect ratio, a facial-asymmetry index (mean distance between each left landmark and the mirror image of its right partner, divided by inter-ocular distance) and the 17 OpenFace AU intensities [27].

The expert behaviour codes released with ASD-FEAT are never model inputs; they serve only as a reference model. For the eye-tracking data we use six channels on a common 30 Hz grid (the raw data mix 50 Hz and 60 Hz sessions): the binocular point of regard (x, y) and four 0/1 indicators of the event class reported by the tracker (fixation, saccade, blink, tracking lost). Pupil diameter is excluded because it is missing in 8 of the 25 experiment files, which would make its availability a proxy for the experiment.

### 3.3 Window Descriptors

Missing samples are linearly interpolated over gaps of up to 0.5 s in ASD-FEAT (8 frames at 15 Hz) and up to 0.2 s in the eye-tracking data (6 samples at 30 Hz); longer gaps stay missing. Each recording is then cut into windows of length L with stride s (ASD-FEAT: L = 6 s, s = 3 s; eye-tracking: L = 4 s, s = 2 s), and windows with more than 50% missing samples in any channel are discarded. ASD-FEAT sessions need at least ten valid windows and eye-tracking recordings at least three. For window w and channel c we compute ten descriptors in three families:

- Raw (4): mean, standard deviation, 25th and 75th percentiles.
- Delta (3): with Δx_t = x_t − x_{t−1}, the mean and 90th percentile of |Δx| and the standard deviation of Δx.
- MSE (3): sample entropy SampEn(m = 2, r = 0.2·SD of the window) of the coarse-grained series at scales τ = 1, 2, 3 [12,13].

The coarse-grained series at scale τ and the sample entropy are

```latex
y_j^{(\tau)} = \frac{1}{\tau}\sum_{t=(j-1)\tau+1}^{j\tau} x_t, \qquad \mathrm{SampEn}(m,r) = -\ln\frac{A}{B}
```

where B and A count pairs of templates of length m and m + 1 within Chebyshev distance r. When A or B is zero, SampEn is undefined and we substitute its upper bound ln[(N − m)(N − m − 1)/2]; this happened for 0.007% of entropy values in the eye-tracking data and 1.8% in ASD-FEAT. For the 0/1 event channels, SampEn measures how irregularly the tracker switches between event classes. Stacking the families over all channels gives a descriptor vector z_{i,w} ∈ ℝ^{10C} per window.

### 3.4 Normative Deviation Branch

For each modality we fit a normative model on the windows of non-ASD training recordings only: z is standardised and PCA keeps the k components that explain 90% of the variance. For a window with standardised descriptor z̃ and PCA loading matrix P, the squared prediction error and Hotelling's statistic are [23]

```latex
\mathrm{SPE} = \lVert \tilde{z} - P P^{\top}\tilde{z} \rVert^2, \qquad T^2 = \sum_{k=1}^{K} \frac{p_k^2}{\lambda_k}, \quad p = P^{\top}\tilde{z}
```

where λ_k is the variance of component k. The deviation profile of a recording has six entries per modality: the mean and 90th percentile of ln(1 + SPE) and of ln(1 + T²) over its windows, and the share of windows whose SPE and T² exceed the 95th percentile of the reference windows. These scores say how far a child's behaviour lies from the non-ASD range, which is the explanation the normative branch is meant to provide [22].

Two safeguards keep the scores honest. Cross-fitting: training recordings are scored by normative models fitted on three of four subject-disjoint inner folds, as in double machine learning [32], because a model scores its own training windows too well. Age norming: in Task A a separate normative model is fitted for each visit age, and each recording is scored against the model for its own age.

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

**Primary estimate and metrics.** The primary estimate is the pooled out-of-fold AUC: each unit's probability is averaged over repeats and a single AUC is computed. Its 95% confidence interval (CI) comes from 2,000 bootstrap resamples of children, so that child-visits of the same child in Task A are resampled together. We also give mean ± SD over folds of AUC, balanced accuracy, sensitivity, specificity and the Matthews correlation coefficient (MCC). Because the default threshold of 0.5 is not a clinical operating point, we also report sensitivity at a target specificity of 0.80, with the threshold chosen in each outer training set from inner cross-validated predictions and then applied unchanged to the test fold. Precision-recall AUC (PR-AUC), the Brier score and calibration slope describe the probabilities [25].

**Statistical tests.** Differences in pooled AUC are tested with a paired bootstrap over children. We pre-specify three primary comparisons per dataset: the full model against the age-and-sex reference, against its own descriptor branch without deviation scores, and, for ASD-FEAT, against the expert-code reference; we add the comparison against sex alone and against data quality alone for the eye-tracking data. These are judged at a Bonferroni-corrected level of 0.05/5 = 0.01. All other comparisons are exploratory and reported with uncorrected P values. A label-permutation test [24] reruns the whole pipeline after permuting diagnoses between children.

**Compared models.**

- AFB with all modalities (fusion) and with each modality alone.
- Ablations: Raw only; Raw + Delta; Raw + Delta + MSE without deviation scores (the descriptor branch); deviation scores only; the full model without cross-fitting; and, for Task A, one normative model for all ages.
- Baselines on the descriptor-branch features: random forest (500 trees), RBF-kernel support vector machine (SVM) and a one-hidden-layer multilayer perceptron (MLP, 64 units). All use equal class weighting; the MLP, which has no class-weight option, is trained on a randomly oversampled, balanced training set.
- Reference models (logistic regression): sex only; age only; age and sex; data quality only (eye-tracking: tracking-loss share, loss episodes per minute, native sampling rate, recorded duration and number of trials; ASD-FEAT: share of untracked frames and number of valid windows); experiment identity (eye-tracking); and the expert-coded behaviour summaries released with ASD-FEAT (frequency, duration, rate and proportion of looking at the face, looking at the object, smiling, vocalising, social smiling and social vocalising) [8].

**Implementation.** Python 3.13, scikit-learn 1.9.1 [33], imbalanced-learn 0.14.2, NumPy, pandas and Numba.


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

The ASD-FEAT paper reports an AUC of 0.88 for human-coded features and 0.82 for its automated pipeline [8], against 0.764 for the expert codes under our protocol. To locate the gap we moved the expert-code model one step at a time from our protocol to the one described in that paper (Table 9).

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


## 5 Discussion

On public data, temporal facial, head and gaze descriptors detect ASD reliably only when behaviour is measured under controlled conditions. With a screen-based eye tracker and fixed stimuli, a linear model on window statistics reaches a pooled AUC near 0.89 for children aged 3 to 13 years. From ordinary video of infants playing with an adult, the same pipeline reaches 0.62 at 18 to 36 months, not clearly above age and sex, and nothing at 12 months.

**What the eye-tracking result means.** The result survives the checks a screening model should pass: it holds among boys only, the descriptors add substantially to sex (0.709 to 0.921), it is above age, experiment identity and recording quality, and permuting diagnoses removes it (Section 4.5). But it is not independent of data quality. ASD children lost tracking about three times as often and contributed half as much usable data, quality measures alone reach an AUC of 0.758, and the event indicators that carry most of AFB's weight encode tracking loss implicitly. In a screen-based paradigm looking away is itself a behaviour, so this is not purely an artefact, but it means that a part of the reported accuracy would not transfer to a setting with different equipment, calibration or instructions. Published accuracies near 99% on the same data [29,30] come from splitting gaze samples rather than children and should not be compared with child-level estimates; the participant-level study we found reports AUCs of 0.81 to 0.86 [31], in line with ours.

**Why automated video falls short of expert codes on ASD-FEAT.** The expert codes measure social behaviour directly: whether the child looks at the adult's face, smiles at the adult or vocalises. Our channels describe the child's face and head in isolation, from one fixed camera, with gaze estimated by a model that is least reliable under the non-frontal poses typical of infants. Gaze is the most informative of our modalities, in line with the expert codes being dominated by looking behaviour, but a simple geometric estimate of gaze towards the adult did not close the gap. Better social-gaze estimation, not more temporal statistics, is the likely path to improvement. The higher AUCs in the ASD-FEAT paper are largely explained by including age and very early visits, where diagnosis is almost absent (Table 9).

**What the ablation says about normative modelling.** Deviation from a normative model of non-ASD behaviour is an appealing basis for explainable screening, because it states how unusual a child's behaviour is. On the eye-tracking data and in Task A, however, deviation scores alone are weaker than the descriptors they are computed from, and they add nothing when combined with them; cross-fitting and age norming, which make the scores statistically sound, do not change discrimination. We therefore present the normative branch as a way to describe a child's behaviour in clinically readable terms (Section 4.7), not as a source of accuracy. For explainable AI in healthcare this is a useful negative result: the most readable representation was not the most predictive one, and claims that it is should be tested with the same ablation.

**Operating point and calibration.** With a fixed 0.5 threshold the logistic models favour specificity on ASD-FEAT, and the tree and kernel baselines collapse to predicting non-ASD. Thresholds chosen in the training data for a target specificity, as in Section 4.5, are the appropriate way to report a screening operating point; any deployed screener would need its threshold set on independent data from the target population.

**Early prediction.** The absence of any signal at 12 months, even for the expert codes, agrees with prospective infant-sibling studies in which group differences in social behaviour emerge mainly in the second year [34]. Claims of video-based ASD prediction before 12 months should be treated with caution unless validated on independent cohorts.

**Limitations.**

- Small samples: 57 children in the eye-tracking data and 23 children with ASD in Task A; confidence intervals are wide, and the boys-only analysis rests on 13 TD boys.
- The eye-tracking groups differ in sex ratio, recording quality, amount of data and the set of experiments each child completed. Our reference models and boys-only analysis reduce but cannot remove these concerns.
- ASD-FEAT is an enriched infant-sibling cohort; precision and negative predictive value do not transfer to population screening.
- Head pose is approximated from 2-D landmarks because the release contains no 3-D pose; Gaze360 and OpenFace are less reliable for infants and non-frontal faces.
- No external validation: each dataset is evaluated by cross-validation within itself, because the two datasets do not share signals.
- The social-gaze sign convention used label-related information from 60 sessions that were not excluded from evaluation; the extension is exploratory.


## 6 Conclusion

We built AFB as an open, explainable baseline pipeline and evaluated it only on public data with subject-disjoint repeated cross-validation, child-level confidence intervals, permutation tests and reference models for sex, age, data quality and expert coding. Temporal descriptors of eye-tracking behaviour separate autistic from typically developing children with a pooled AUC of 0.886 (95% CI 0.799 to 0.961), above sex or recording quality alone, but partly shared with tracking quality. Descriptors of face, head and gaze from infant play video carry a weak signal at 18 to 36 months (0.617) and none at 12 months, and remain below human-coded social behaviour (0.764). Normative deviation scores give a readable description of how atypical a child's behaviour is, but they did not improve discrimination, and simple window statistics were as good as the full model. Future work should focus on better estimates of social gaze from video, on reporting data-quality references alongside every screening result, and on external validation across cohorts.


**Acknowledgement:** We thank the creators of the ASD-FEAT and eye-tracking datasets for making their data public. During the preparation of this manuscript, the authors used Claude (Anthropic), an AI assistant, to help write analysis code, run the experiments and draft and edit the text. The authors reviewed and edited all output, checked every reported number against the code outputs, and take full responsibility for the content of the publication.

**Funding Statement:** The authors received no specific funding for this study.

**Author Contributions:** The authors confirm contribution to the paper as follows: study conception and design: [to be completed by the authors]; data collection: not applicable (public data); analysis and interpretation of results: [to be completed]; draft manuscript preparation: [to be completed]. All authors reviewed the results and approved the final version of the manuscript.

**Availability of Data and Materials:** The data that support the findings of this study are openly available. ASD-FEAT is available from Zenodo at https://doi.org/10.5281/zenodo.22261227 under its research-use terms, and the eye-tracking dataset is available from Figshare at https://doi.org/10.6084/m9.figshare.20113592 under CC BY 4.0. All code to reproduce the features, experiments, tables and figures, with pinned package versions, is available at [repository link and Zenodo DOI to be added on acceptance].

**Ethics Approval:** This study is a secondary analysis of de-identified, publicly released data and involved no new data collection. The original studies obtained ethical approval and informed consent from parents or guardians [8,9]. We made no attempt to re-identify participants and complied with each dataset's terms of use.

**Conflicts of Interest:** The authors declare no conflicts of interest to report regarding the present study.


## References

1. Falck-Ytter T. Gaze performance during face-to-face communication: a live eye tracking study of typical children and children with autism. Res Autism Spectr Disord. 2015;17:78–85. doi:10.1016/j.rasd.2015.06.007.
2. Liu W, Li M, Yi L. Identifying children with autism spectrum disorder based on their face processing abnormality: a machine learning framework. Autism Res. 2016;9(8):888–98. doi:10.1002/aur.1615.
3. Martin KB, Hammal Z, Ren G, Cohn JF, Cassell J, Ogihara M, et al. Objective measurement of head movement differences in children with and without autism spectrum disorder. Mol Autism. 2018;9:14. doi:10.1186/s13229-018-0198-4.
4. Zhao Z, et al. Atypical head movement during face-to-face interaction in children with autism spectrum disorder. Autism Res. 2021;14(6):1197–208. doi:10.1002/aur.2478.
5. Krishnappa Babu PR, et al. Exploring complexity of facial dynamics in autism spectrum disorder. IEEE Trans Affect Comput. 2023;14(2):919–30. doi:10.1109/TAFFC.2021.3113876.
6. Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. NeuroImage. 2018;180:68–77. doi:10.1016/j.neuroimage.2017.06.061.
7. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804.
8. Liaqat S, Helvaci H, Cheung SC, Wu C, Chen D, Chuah CN, et al. ASD-FEAT: a multi-modal infant video-derived dataset for early ASD risk prediction [preprint]. arXiv:2610.04051. 2026. Dataset: Zenodo. doi:10.5281/zenodo.22261227.
9. Cilia F, Carette R, Elbattah M, Guérin JL, Dequen G. Eye-tracking dataset to support the research on autism spectrum disorder. In: Proceedings of the 1st Workshop on Scarce Data in Artificial Intelligence for Healthcare (SDAIH 2022). Setúbal: SCITEPRESS; 2022. p. 59–64. doi:10.5220/0011540900003523. Dataset: Figshare. doi:10.6084/m9.figshare.20113592.
10. Hashemi J, et al. Computer vision analysis for quantification of autism risk behaviors. IEEE Trans Affect Comput. 2021;12(1):215–26. doi:10.1109/TAFFC.2018.2868196.
11. Campbell K, et al. Computer vision analysis captures atypical attention in toddlers with autism. Autism. 2019;23(3):619–28. doi:10.1177/1362361318766247.
12. Costa M, Goldberger AL, Peng CK. Multiscale entropy analysis of complex physiologic time series. Phys Rev Lett. 2002;89(6):068102. doi:10.1103/PhysRevLett.89.068102.
13. Richman JS, Moorman JR. Physiological time-series analysis using approximate entropy and sample entropy. Am J Physiol Heart Circ Physiol. 2000;278(6):H2039–49. doi:10.1152/ajpheart.2000.278.6.H2039.
14. Banire B, Al Thani D, Qaraqe M, Mansoor B. Face-based attention recognition model for children with autism spectrum disorder. J Healthc Inform Res. 2021;5(4):420–45. doi:10.1007/s41666-021-00101-y.
15. Rezaee K, Attar H, Khosravi M. A review of machine learning-based methods for automatically detecting autism spectrum disorder in children's faces. In: 2023 International Conference on Emerging Trends in Computing and Engineering Applications in Artificial Intelligence (EICEEAI). IEEE; 2023. doi:10.1109/EICEEAI60672.2023.10590257.
16. Zhao Z, Xing J, Zhang X, Qu X, Hu X, Lu J. Random and short-term excessive eye movement in children with autism during face-to-face conversation. J Autism Dev Disord. 2022;52(8):3699–710. doi:10.1007/s10803-021-05255-7.
17. Noris B, Nadel J, Barker M, Hadjikhani N, Billard A. Investigating gaze of children with ASD in naturalistic settings. PLoS One. 2012;7(9):e44144. doi:10.1371/journal.pone.0044144.
18. da S. Sá RO, et al. Enhancing ensemble classifiers utilizing gaze tracking data for autism spectrum disorder diagnosis. Comput Biol Med. 2024;182:109184. doi:10.1016/j.compbiomed.2024.109184.
19. Fakhar U, Elkarami B, Alkhateeb A. Machine learning model to predict autism spectrum disorder using eye gaze tracking. In: 2023 IEEE International Conference on Bioinformatics and Biomedicine (BIBM). Istanbul, Türkiye: IEEE; 2023. p. 4002–6. doi:10.1109/BIBM58861.2023.10386016.
20. Carette R, Elbattah M, Cilia F, Dequen G, Guérin JL, Bosche J. Learning to predict autism spectrum disorder based on the visual patterns of eye-tracking scanpaths. In: Proceedings of the 12th International Joint Conference on Biomedical Engineering Systems and Technologies (BIOSTEC 2019), Volume 5: HEALTHINF. Prague, Czech Republic: SCITEPRESS; 2019. p. 103–12.
21. Su T, et al. Joint probabilistic modeling analysis of head and eye behaviors in autism spectrum disorder children based on a social interaction paradigm. Biomed Signal Process Control. 2025;106:107669. doi:10.1016/j.bspc.2025.107669.
22. Marquand AF, Rezek I, Buitelaar J, Beckmann CF. Understanding heterogeneity in clinical cohorts using normative models: beyond case-control studies. Biol Psychiatry. 2016;80(7):552–61. doi:10.1016/j.biopsych.2015.12.023.
23. Jackson JE, Mudholkar GS. Control procedures for residuals associated with principal component analysis. Technometrics. 1979;21(3):341–9. doi:10.1080/00401706.1979.10489779.
24. Ojala M, Garriga GC. Permutation tests for studying classifier performance. J Mach Learn Res. 2010;11:1833–63.
25. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS One. 2015;10(3):e0118432. doi:10.1371/journal.pone.0118432.
26. Li J, Chheang V, Kullu P, Brignac E, Guo Z, Barner KE, et al. MMASD: a multimodal dataset for autism intervention analysis [preprint]. arXiv:2306.08243. 2023.
27. Baltrušaitis T, Zadeh A, Lim YC, Morency LP. OpenFace 2.0: facial behavior analysis toolkit. In: 2018 13th IEEE International Conference on Automatic Face & Gesture Recognition (FG 2018). Xi'an, China: IEEE; 2018. p. 59–66. doi:10.1109/FG.2018.00019.
28. Kellnhofer P, Recasens A, Stent S, Matusik W, Torralba A. Gaze360: physically unconstrained gaze estimation in the wild. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). Seoul, Korea: IEEE; 2019. p. 6912–21.
29. Ahmed ZAT, Albalawi E, Aldhyani THH, Jadhav ME, Janrao P, Obeidat MRM. Applying eye tracking with deep learning techniques for early-stage detection of autism spectrum disorders. Data. 2023;8(11):168. doi:10.3390/data8110168.
30. Al-Adhaileh MH, Alsubari SNM, Al-Nefaie AH, Ahmad S, Alhamadi AA. Diagnosing autism spectrum disorder based on eye tracking technology using deep learning models. Front Med (Lausanne). 2025;12:1690177. doi:10.3389/fmed.2025.1690177.
31. El Ayat N, Boutalline M, Tannouche A. Graph neural networks and sequential architectures for autism detection from eye-tracking biomarkers: a multi-site study. BMC Psychiatry. 2026;26:621. doi:10.1186/s12888-026-08256-x.
32. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W, et al. Double/debiased machine learning for treatment and structural parameters. Econom J. 2018;21(1):C1–68. doi:10.1111/ectj.12097.
33. Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. Scikit-learn: machine learning in Python. J Mach Learn Res. 2011;12:2825–30.
34. Ozonoff S, Iosif AM, Baguio F, Cook IC, Hill MM, Hutman T, et al. A prospective study of the emergence of early behavioral signs of autism. J Am Acad Child Adolesc Psychiatry. 2010;49(3):256–66. doi:10.1016/j.jaac.2009.11.009.
