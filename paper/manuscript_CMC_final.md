Evaluating Temporal Facial, Head-Movement and Gaze Behaviour Descriptors for Autism Screening in Children: A Reproducible Benchmark on Two Public Datasets

Nguyen Trong Tung^1^, Do Nang Toan^2,\*^ and Dang Vinh^3^

^1^Ho Chi Minh City Open University, Ho Chi Minh City, 700000, Vietnam

^2^Institute of Information Technology, Vietnam Academy of Science and Technology, Hanoi, 10072, Vietnam

^3^Vietnam - Korea University of Information and Communication Technology, The University of Danang, 550000, Viet Nam

\*Corresponding Author: Do Nang Toan. Email: dntoan@ioit.ac.vn

**Abstract:** We evaluate how well facial behaviour, head movement and gaze distinguish autism spectrum disorder (ASD) on two public datasets. The AFB (Atypical Facial Behaviour) pipeline describes these signals over time and classifies them with logistic regression. In every cross-validation split, all recordings of a child are kept in the same fold, so that no child appears in both training and test data. On eye-tracking data from 57 children aged 2.7 to 12.9 years, AFB reaches a pooled area under the receiver operating characteristic curve (AUC) of 0.886 (95% confidence interval 0.799 to 0.961). It discriminates better than a model of age and sex and better than a model of recording quality alone. Against sex alone, the difference does not reach the corrected significance level (P = 0.011). On ASD-FEAT, a public release of facial and gaze features from infant play sessions, AFB discriminates only weakly at the 18- to 36-month visits (AUC 0.617, 95% confidence interval 0.521 to 0.705), below a model of expert-coded social behaviour (AUC 0.764). In separate label-permutation tests, P is 0.005 on the eye-tracking data and 0.085 on ASD-FEAT. Data from 12-month sessions give no evidence that AFB can predict the diagnosis at 36 months. The value of automated descriptors therefore depends on the dataset and the task. Adding scores of deviation from a non-autistic reference group did not clearly improve discrimination. The results need confirmation in independent cohorts. The code and result files are released so that every table in the paper can be regenerated.

**Keywords:** Autism spectrum disorder; benchmark; facial behaviour analysis; eye tracking; normative modelling; multiscale entropy; reproducibility

# Introduction

Early identification of autism spectrum disorder (ASD) enables earlier intervention, but standardised diagnostic assessment is time-consuming and depends on specialists. Video of a child's face during ordinary interaction is cheap to collect. It carries behavioural markers that clinicians already attend to: where the child looks, how the head moves, and how facial expressions unfold over time. Children with ASD differ from typically developing (TD) peers in gaze allocation to faces [1,2], head-movement dynamics [3,4] and the complexity of facial dynamics [5].

Three obstacles limit the use of these signals. First, labelled ASD video is scarce and rarely shareable, so many published models are trained and tested on small private collections that cannot be inspected or replicated. Second, small samples make over-fitting easy: when recordings of one child appear in both training and test folds, or when evaluation choices are tuned on the test data, reported accuracies can far exceed what a model achieves on new children [6,7]. Third, a screening aid must be explainable to clinicians, and a good score is trustworthy only if it is not driven by group differences in sex, age or data quality that the model can exploit.

This paper addresses all three obstacles with an open, linear baseline pipeline, AFB (Atypical Facial Behaviour). AFB describes facial, head and gaze time series with sliding-window statistics, first-difference dynamics and multiscale entropy (MSE). A normative branch uses principal component analysis (PCA) to measure how far each window lies from the range of non-ASD children. The aim is not a stronger classifier but an honest measure, on open data, of how much temporal facial, head and gaze descriptors contribute to ASD screening, what drives their predictions, and where they fall short of expert behavioural coding. Because the pipeline is linear and its normative branch states how far a child's behaviour lies from the non-ASD range, it also tests a common premise of explainable AI in healthcare: that the most readable representation of a prediction is also the most informative.

The contributions are:

1. **A reproducible evaluation on two public datasets.** ASD-FEAT [8] provides per-frame facial and gaze features from 1,846 play sessions of 318 infants. The eye-tracking dataset [9] contains 59 children, 57 of whom are included in the analysis. We use repeated child-grouped cross-validation, child-level confidence intervals and label-permutation tests for the main analyses. The code and results are released so that the tables can be reproduced.
2. **An assessment of the influence of age, sex and recording quality.** We compare AFB with models built from these factors and, on ASD-FEAT, with a model built from expert-coded behaviour. On the eye-tracking data, recording quality alone reaches a pooled AUC of 0.758, and sex alone reaches a balanced accuracy of 0.71.
3. **Identification of the components that drive the results.** On the eye-tracking data, simple window statistics reach an AUC of 0.915, against 0.886 for the full AFB. Adding scores of deviation from the reference group shows no clear benefit. On ASD-FEAT, expert behaviour codes distinguish ASD better than automated video features at the 18- to 36-month visits (AUC 0.764 vs 0.617). With 12-month data, AFB shows no ability to predict the diagnosis at 36 months.

Section 2 reviews related work, Section 3 describes the data, pipeline and evaluation protocol, Section 4 reports the results, Section 5 discusses them, and Section 6 concludes.

# Related Work

## Facial Behaviour and Its Dynamics

Children with ASD show atypical face processing and reduced attention to faces compared with TD children [1,2]. Computer-vision studies have quantified such differences from video. Hashemi et al. measured head turns, gaze and affect during structured tasks [10], and Campbell et al. found atypical attention to social stimuli in toddlers from tablet-camera video [11]. Krishnappa Babu et al. applied multiscale entropy to landmark trajectories of the eyebrow and mouth regions and reported more complex, less predictable facial dynamics in autistic children [5]. Multiscale entropy [12], built on sample entropy [13], summarises signal irregularity at several time scales with few parameters. Face-based attention recognition [14] and the wider literature on face-based ASD detection [15] mostly classify single images, ignoring these dynamics.

## Gaze and Head Movement

Reduced looking at the eyes and face, and shorter, more scattered fixations, are among the most replicated findings in ASD [1,16,17]. Eye-tracking classifiers have used fixation and saccade statistics with ensembles [18,19] and scanpath images with convolutional networks [20]. Martin et al. found that children with ASD move the head faster and over a wider range when viewing social stimuli [3]. Su et al. jointly modelled head and eye behaviour in a social-interaction paradigm [21].

## Normative Modelling and Evaluation Under Small Samples

Normative models describe the typical range of a measure in a reference population and score individuals by their deviation from it. This suits heterogeneous conditions such as ASD and gives each prediction a direct reading as a distance from the typical range [22]. PCA residual (squared prediction error, SPE) and Hotelling T² statistics are the classical way to do this for multivariate data [23]. With small clinical samples, cross-validation estimates have wide error bars [6], and leakage between training and test data, for example recordings of one child on both sides, is a common cause of inflated results in machine-learning-based science [7]. Label-permutation tests [24] and precision-recall analysis under class imbalance [25] are standard safeguards.

## Public ASD Behaviour Datasets and Published Results

Most video-based ASD studies use private data. Public resources include the eye-tracking recordings of 59 children released by Cilia et al. [9], the MMASD therapy-session dataset, which has no comparison group [26], and, since 2026, ASD-FEAT, which releases per-frame OpenFace [27] and Gaze360 [28] features with clinical outcomes for an infant-sibling cohort [8].

Several studies report results on the Cilia et al. data (Table 1). Near-perfect accuracies come from protocols that split individual gaze samples, rather than children, into training and test sets, so samples of the same child appear on both sides. Such numbers measure recognition of individuals rather than of diagnosis. The one study we found with participant-level validation pooled these data with a second dataset and reported AUCs of 0.81 to 0.86, close to our estimates.

**Table 1:** Published results on the Cilia et al. eye-tracking dataset, with the validation unit as described in each paper. LSTM, long short-term memory; CNN, convolutional neural network; GRU, gated recurrent unit; BiLSTM, bidirectional LSTM; GNN, graph neural network; MLP, multilayer perceptron; CV, cross-validation.

| Study | Input and model | Validation and splitting unit | Reported result |
| --- | --- | --- | --- |
| Cilia et al. 2022 [9] | Dataset release | No classification reported | — |
| Ahmed et al. 2023 [29] | 16 selected gaze features per sample; LSTM, CNN-LSTM, GRU, BiLSTM | Train/test split of about 1.17 million samples; no grouping by child described | Accuracy 96.4–98.3% |
| El Ayat et al. 2026 [30] | 128-dimensional feature vector; GNN, BiLSTM, MLP; Cilia data (57 children) pooled with Saliency4ASD (27 children), 84 in total | Leave-one-subject-out (participant level) | AUC 0.81–0.86 |
| This work | Window descriptors (+ normative deviation); logistic regression | Repeated 5-fold CV grouped by child | Pooled AUC 0.886 (0.799–0.961) |


# Materials and Methods

## Datasets

Both datasets are public and were downloaded without registration. Neither is redistributed with our code. Table 2 summarises the datasets, Table 3 describes the analysed participants, and Table 4 traces ASD-FEAT from the full release to the analysed samples.

**Table 2:** Public datasets used in this study. ADOS, Autism Diagnostic Observation Schedule; DSM-5, Diagnostic and Statistical Manual of Mental Disorders, 5th edition; CARS, Childhood Autism Rating Scale; AU, action unit.

|  | ASD-FEAT [8] | Eye-tracking dataset [9] |
| --- | --- | --- |
| Access | Zenodo, doi:10.5281/zenodo.22261227 (version used: the release of 2026, files verified by SHA-256) | Figshare, doi:10.6084/m9.figshare.20113592 |
| Licence or terms | Research use only: cite the dataset, no re-identification, no commercial diagnostic use; OpenFace 2.0 and Gaze360 non-commercial terms apply | CC BY 4.0 |
| Participants | 318 infants (high- and low-familial-likelihood siblings), 1,846 sessions | 59 children aged 2.7–12.9 years: 29 ASD, 30 TD |
| Setting | 3-min play with an examiner or a parent, fixed camera, visits at 6, 9, 12, 18, 24 and 36 months | SMI RED eye tracker while watching 25 image and video stimuli |
| Released signals | Per-frame 68 facial and 56 eye landmarks, 35 AU channels, Gaze360 gaze, adult-head and toy boxes (30 Hz); expert codes of looking, smiling and vocalising | Raw gaze samples, event class, point of regard, pupil size (some files) |
| Labels | Best-estimate clinical diagnosis per visit (ADOS and DSM-5) and at 36 months | Clinical diagnosis; CARS score for ASD |
| Used here | Task A: 18-, 24- and 36-month sessions; Task B: 12-month sessions | 375 child-by-experiment recordings of 57 children |


**ASD-FEAT.** Because the cohort includes high-likelihood siblings who may have other developmental concerns, children without ASD at 36 months are called non-ASD rather than TD.

**Eye-tracking dataset.** Cilia et al. recorded children in France watching static images and short videos designed to elicit social attention [9]. The release provides one file per experiment, containing only the children who took part in it, so children contribute different numbers of experiments. We treat each child-by-experiment pair as one recording and evaluate at the child level. Two ASD children listed in the metadata (IDs 12 and 16) appear in no recording file, leaving 57 children. The groups differ in sex ratio, recording quality and amount of usable data per child (Table 3); Section 4.1 tests how far these differences alone predict the diagnosis.

**Table 3:** Analysed participants. Age in years (eye-tracking) or months (ASD-FEAT); mean ± SD and range. Tracking loss is the share of raw samples marked as lost by the eye tracker; analysed duration counts the windows kept after quality control.

|  | Eye-tracking ASD | Eye-tracking TD | ASD-FEAT A, ASD at any visit | ASD-FEAT A, never ASD | ASD-FEAT B, ASD at 36 months | ASD-FEAT B, non-ASD |
| --- | --- | --- | --- | --- | --- | --- |
| Children | 27 | 30 | 23 | 97 | 33 | 194 |
| Boys | 23 (85%) | 13 (43%) | 15 (65%) | 43 (44%) | 21 (64%) | 104 (54%) |
| Age | 7.6 ± 2.7 (2.7–12.3) | 8.0 ± 2.9 (3.7–12.9) | 18, 24, 36 | 18, 24, 36 | 12 | 12 |
| Evaluation units | 27 children | 30 children | 45 ASD child-visits | 255 non-ASD child-visits | 33 children | 194 children |
| Recordings per unit | 5.3 ± 2.1 experiments | 7.7 ± 3.4 experiments | 2.7 sessions | 2.8 sessions | 2.0 sessions | 1.9 sessions |
| Native sampling rate (children) | 60 Hz: 5; about 50 Hz: 22 | 60 Hz: 8; about 50 Hz: 22 | 30 Hz video | 30 Hz video | 30 Hz video | 30 Hz video |
| Tracking loss | 9.3% ± 7.0% | 2.8% ± 2.4% |  |  |  |  |
| Analysed duration | 3.9 ± 2.7 min | 8.1 ± 4.4 min |  |  |  |  |


In Task A, 9 of the 120 children change diagnosis between visits. Each child-visit keeps its own visit-level label, and all visits of a child are always assigned to the same cross-validation fold.

**Table 4:** Participant flow for ASD-FEAT (318 infants, 1,846 sessions in the release). Counts are sessions / child-visits / children, with ASD units in brackets.

| Step | Task A (18, 24, 36 months) | Task B (12 months) |
| --- | --- | --- |
| Sessions at the task ages | 916 / 336 / 134 | 470 / 252 / 252 |
| With a clinical label for the target | 823 / 301 (45) / 120 (23) | 428 / 230 (34) / 230 (34) |
| Readable, at least ten valid 6-s windows | 820 / 300 (45) / 120 (23) | 425 / 227 (33) / 227 (33) |
| With expert codes available (analysed) | 820 / 300 (45) / 120 (23) | 425 / 227 (33) / 227 (33) |
| Sessions excluded for tracking, non-ASD vs ASD | 2 of 702 vs 1 of 121 | 2 of 361 vs 1 of 67 |


Tracking-based exclusion is rare and similar across groups (Table 4), so it is unlikely to bias the ASD-FEAT results. The share of untracked frames is nevertheless tested as a reference model in Section 4.2.

## Behavioural Channels

A recording i is a multichannel time series X~i~ ∈ ℝ^Ti×C^. Channels are grouped into modalities: head, gaze and face for ASD-FEAT, and gaze and events for the eye-tracking data. In ASD-FEAT, frames in which the face tracker fails (OpenFace success = 0 or confidence < 0.5) are set to missing.

For ASD-FEAT we derive 29 channels at 15 Hz from the released 30 Hz features:

- Head (6): roll from the outer eye corners; a yaw proxy, the horizontal offset of the nose tip between the jaw ends normalised by face width; a pitch proxy, the vertical position of the nose tip between the eye line and the chin; log inter-ocular distance (a proxy for distance to the camera); and the face-centre coordinates.
- Gaze (3): the Gaze360 3-D gaze direction [28].
- Face (20): eye aspect ratio, mouth aspect ratio, a facial-asymmetry index (mean distance between each left landmark and the mirror image of its right partner, divided by inter-ocular distance) and the 17 OpenFace action-unit (AU) intensities [27].

The expert behaviour codes released with ASD-FEAT are never model inputs; they serve only as a reference model. For the eye-tracking data we use six channels on a common 30 Hz grid, because the raw data mix 50 Hz and 60 Hz sessions: the binocular point of regard (x, y) and four 0/1 indicators of the tracker-reported event class (fixation, saccade, blink, tracking lost). Pupil diameter is excluded: it is missing in 8 of the 25 experiment files, so its availability would act as a proxy for the experiment.

**Choice of channels.** Each modality targets behaviour in which differences between autistic and non-autistic children have been reported. For the head, children with ASD showed greater yaw displacement and faster yaw and roll movement than children without ASD while watching social stimuli [3]. In [4], OpenFace 2.0 head-pose series analysed with multiscale entropy showed more stereotyped and larger head movement during face-to-face conversation. For gaze, reduced eye contact early in life is thought to contribute to the developmental pathway that leads to an ASD diagnosis [31]. ASD-FEAT provides only the 3-D gaze direction, whereas the eye-tracking data give the point of regard on the stimulus. For the face, a review of automated facial-expression studies reports more neutral and fewer positive expressions, fewer social smiles and weaker spontaneous facial mimicry in autistic children, stable from infancy into childhood [32]. The AU intensities and the eye and mouth aperture channels are intended to capture these differences. Greater facial asymmetry was replicated with three-dimensional photogrammetry in 84 autistic children compared with 110 typically developing children and 49 siblings, and greater lateral asymmetry was associated with more restricted and repetitive behaviour on ADOS-2 [33]. Our asymmetry index is a two-dimensional, frame-by-frame proxy that mixes facial structure with expression and head pose. It does not reproduce that measurement and is only one of the twenty face channels.

## Window Descriptors

Missing samples are linearly interpolated over gaps of up to 0.5 s in ASD-FEAT (8 frames at 15 Hz) and up to 0.2 s in the eye-tracking data (6 samples at 30 Hz); longer gaps remain missing. Each recording is then cut into windows of length L with stride s (ASD-FEAT: L = 6 s, s = 3 s; eye-tracking: L = 4 s, s = 2 s). Windows with more than 50% missing samples in any channel are discarded. ASD-FEAT sessions require at least ten valid windows, and eye-tracking recordings at least three. For window w and channel c we compute ten descriptors in three families:

- Raw (4): mean, standard deviation, 25th and 75th percentiles.
- Delta (3): with Δx~t~ = x~t~ − x~t−1~, the mean and 90th percentile of |Δx| and the standard deviation of Δx.
- MSE (3): sample entropy SampEn(m = 2, r = 0.2·SD of the window) of the coarse-grained series at scales τ = 1, 2, 3 [12,13]. Multiscale entropy has been used in the same way to quantify the stereotypy of head movement in autistic children [4].

The coarse-grained series at scale τ and the sample entropy are

$$y_j^{(\tau)} = \frac{1}{\tau}\sum_{t=(j-1)\tau+1}^{j\tau} x_t, \qquad \mathrm{SampEn}(m,r) = -\ln\frac{A}{B} \qquad (1)$$

where B and A count pairs of templates of length m and m + 1 within Chebyshev distance r. When A or B is zero, SampEn is undefined and we substitute its upper bound ln[(N − m)(N − m − 1)/2]. This occurred for 0.007% of entropy values in the eye-tracking data and 1.8% in ASD-FEAT. For the 0/1 event channels, SampEn measures how irregularly the tracker switches between event classes. Stacking the families over all channels gives a descriptor vector z~i,w~ ∈ ℝ^10C^ per window.

## Normative Deviation Branch

For each modality, a normative model is fitted only on windows of non-ASD training recordings: z is standardised, and PCA keeps the K components that explain 90% of the variance. For a window with standardised descriptor z̃ and PCA loading matrix P, the squared prediction error and Hotelling's statistic are [23]

$$\mathrm{SPE} = \lVert \tilde{z} - P P^{\top}\tilde{z} \rVert^2, \qquad T^2 = \sum_{k=1}^{K} \frac{p_k^2}{\lambda_k}, \quad p = P^{\top}\tilde{z} \qquad (2)$$

where λ~k~ is the variance of component k. The deviation profile of a recording has six entries per modality: the mean and 90th percentile of ln(1 + SPE) and of ln(1 + T²) over its windows, and the shares of windows whose SPE and T² exceed the 95th percentile of the reference windows. These scores quantify how far a child's behaviour lies from the non-ASD range; this is the explanation the normative branch is meant to provide [22].

Two safeguards keep the scores unbiased. Cross-fitting: because a model scores its own training windows too well, training recordings are scored by normative models fitted on three of four subject-disjoint inner folds, as in double machine learning [34]. Age norming: in Task A, a separate normative model is fitted for each visit age, and each recording is scored against the model for its own age.

## Classifier

The recording-level feature vector concatenates the mean and standard deviation over windows of every descriptor with the deviation profiles of all modalities. A class-balanced L2-regularised logistic regression is trained on this vector; the regularisation strength C ∈ {10⁻³, …, 1} is chosen by subject-grouped inner cross-validation. Recording probabilities are averaged over the recordings of an evaluation unit (a child, or a child at one visit). Fig. 1 shows the pipeline, and Algorithm 1 describes one outer split.

**Algorithm 1:** AFB for one outer cross-validation split

1. Compute window descriptors z~i,w~ for every training and test recording.
2. Split the training children into four inner folds. For each inner fold, fit a normative PCA per modality (and per age) on the non-ASD windows of the other three folds, and compute deviation profiles for the held-out fold.
3. Fit the normative PCA on all non-ASD training windows and compute deviation profiles for the test recordings.
4. Standardise recording features with training statistics and fit the logistic regression, with C chosen by inner grouped cross-validation.
5. Predict test-recording probabilities and average them per evaluation unit.

![](../figures/fig_pipeline.png)

**Figure 1:** The AFB pipeline. The descriptor and normative deviation branches are computed from the same windows and fused before a single logistic-regression classifier. The normative models see only non-ASD training children

## Evaluation Protocol

All results come from repeated, stratified, subject-grouped 5-fold cross-validation. All recordings of a child fall in the same fold, so no child appears in both training and test data. We use 10 repeats for the eye-tracking data and 5 repeats for each ASD-FEAT task. Every data-dependent step (normative PCA, standardisation, C, decision thresholds) is fitted within the training part of each outer split. Window lengths, scales, the 90% PCA variance and the 0.5 default threshold were fixed before the experiments.

**Tasks.** ASD-FEAT Task A predicts the best-estimate clinical diagnosis at the visit from sessions at 18, 24 and 36 months; the unit is the child-visit, averaging sessions with different partners. Task B predicts the 36-month diagnosis from 12-month sessions; the unit is the child. In the eye-tracking data, the unit is the child, averaging one recording per experiment.

**Primary estimate and metrics.** The primary estimate is the pooled out-of-fold AUC: each unit's probability is averaged over repeats, and a single AUC is computed. Its 95% confidence interval (CI) is obtained from 2,000 bootstrap resamples of children, so child-visits of the same child in Task A are resampled together. We also report the AUC within each test fold averaged over folds (fold-averaged AUC), and the fold means of balanced accuracy, sensitivity, specificity and the Matthews correlation coefficient (MCC). Because the default 0.5 threshold is not a clinical operating point, we also report sensitivity at a target specificity of 0.80. The threshold is chosen in each outer training set from inner cross-validated predictions and applied unchanged to the test fold (5 repeats, to limit the cost of the nested loop). Precision-recall AUC (PR-AUC), the Brier score and the calibration slope describe the probabilities [25].

**Statistical tests.** Reference models such as sex, or age and sex, have only a few distinct scores and are refitted with a different intercept in every fold; pooling their probabilities across folds therefore understates their AUC. The pre-specified primary comparisons and all comparisons with reference models therefore use the fold-averaged AUC, which is free of this artefact and is computed identically for every model; comparisons between AFB and its own ablations use the pooled AUC. In both cases, differences are tested with a paired cluster bootstrap over children (10,000 resamples): children are resampled with all their visits, each keeps its test fold, and the AUCs of both models are recomputed. The two-sided P value is twice the smaller tail share of the bootstrap differences. We pre-specified ten primary comparisons (Table 8): in each of the three tasks, the full model against the age-and-sex reference and against its own descriptor branch without deviation scores; in ASD-FEAT Tasks A and B, against the expert-code reference; and in the eye-tracking data, against the sex rule (boys scored as ASD) and against data quality alone. Before the experiments, the significance level for these comparisons was fixed at 0.05/5 = 0.01. Because this level is less strict than a Bonferroni correction over all ten comparisons (0.05/10 = 0.005), Section 4.5 also reports which results hold at 0.005. All other comparisons are exploratory and reported with uncorrected P values. A label-permutation test [24] reruns the whole pipeline (one repeat of five-fold cross-validation) after permuting diagnoses between children. Each child receives another child's whole label pattern, so in Task A the 9 children whose diagnosis changes between visits keep a within-child pattern under the null. We use 200 permutations per dataset.

**Compared models.**

- AFB with all modalities (fusion) and with each modality alone.
- Ablations: Raw only; Raw + Delta; Raw + Delta + MSE without deviation scores (the descriptor branch); deviation scores only; the full model without cross-fitting; and, for Task A, one normative model for all ages.
- Baselines on the descriptor-branch features: random forest (500 trees), RBF-kernel support vector machine (SVM) and a one-hidden-layer multilayer perceptron (MLP, 64 units). All use balanced class weighting; the MLP, which has no class-weight option, is trained on a randomly oversampled, balanced training set.
- Reference models (logistic regression): sex only; age only; age and sex; data quality only; experiment identity (eye-tracking); and the expert-coded behaviour summaries released with ASD-FEAT (frequency, duration, rate and proportion of looking at the face, looking at the object, smiling, vocalising, social smiling and social vocalising) [8]. Data quality covers, for the eye-tracking data, tracking-loss share, loss episodes per minute, native sampling rate, recorded duration and number of trials within the recording, each averaged over a child's recordings, so the number of experiments a child completed is not itself an input; for ASD-FEAT, it covers the share of untracked frames and the number of valid windows.

Fig. 2 summarises the compared models and the inputs of each.

![](../figures/fig_compared_models.png)

**Figure 2:** Overview of the compared models. (A) AFB, a class-balanced L2-regularised logistic regression on window descriptors and normative deviation scores, trained on all modalities (fusion) and on each modality alone. (B) Ablations: filled dots mark the components each variant keeps; the single normative model for all ages applies only to ASD-FEAT Task A. (C) Non-linear baselines on the descriptor-branch features (random forest, RBF-kernel SVM, one-hidden-layer MLP); class imbalance is handled by balanced class weights or, for the MLP, by random oversampling. (D) Logistic-regression reference models on non-behavioural inputs and on the expert-coded behaviour summaries released with ASD-FEAT [8]; filled dots mark the datasets on which each model is available. All models use the same subject-grouped cross-validation splits

**Implementation.** Python 3.13, scikit-learn 1.9.1 [35], imbalanced-learn 0.14.2, NumPy, pandas and Numba.

# Results

Fig. 3 summarises the pooled AUCs, and Tables 5 to 7 give all metrics.

![](../figures/fig_pooled_auc.png)

**Figure 3:** Pooled out-of-fold AUC with 95% CI from 2,000 bootstrap resamples of children, for the main model, the ablations that isolate each branch, the strongest baseline and the reference models. Expert-coded behaviour is available only for ASD-FEAT. Data quality: tracking loss, sampling rate and duration (eye-tracking); untracked frames and valid windows (ASD-FEAT)

## Eye-Tracking Dataset (57 Children)

**Table 5:** Child-level results on the eye-tracking dataset over 50 test folds (5 folds × 10 repeats) at the 0.5 threshold. AUC and balanced accuracy are mean ± SD over folds; sensitivity, specificity and MCC are fold means (SDs in results/tables/table5_eyetracking.csv); pooled out-of-fold AUC has a 95% CI from a bootstrap over children. Precision is omitted because it depends on prevalence. Bal. acc., balanced accuracy; Sens., sensitivity; Spec., specificity. The remaining models (AFB without the tracking-lost channel, Raw + Delta, without cross-fitting, SVM-RBF, MLP and experiment identity) are given in Supplementary Table S1.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| AFB (fusion) | 0.878 ± 0.073 | 0.775 ± 0.108 | 0.714 | 0.837 | 0.568 | 0.886 [0.799, 0.961] |
| AFB (events) | 0.881 ± 0.088 | 0.779 ± 0.098 | 0.748 | 0.810 | 0.573 | 0.895 [0.817, 0.963] |
| AFB (gaze) | 0.755 ± 0.150 | 0.676 ± 0.130 | 0.585 | 0.767 | 0.378 | 0.748 [0.614, 0.870] |
| Ablation: Raw | 0.913 ± 0.059 | 0.807 ± 0.094 | 0.753 | 0.860 | 0.629 | 0.915 [0.835, 0.976] |
| Ablation: Raw + Delta + MSE (descriptor branch) | 0.887 ± 0.081 | 0.772 ± 0.109 | 0.711 | 0.833 | 0.562 | 0.894 [0.808, 0.963] |
| Ablation: deviation scores only | 0.739 ± 0.105 | 0.674 ± 0.107 | 0.621 | 0.727 | 0.361 | 0.747 [0.603, 0.872] |
| Random forest | 0.875 ± 0.086 | 0.738 ± 0.091 | 0.579 | 0.897 | 0.515 | 0.865 [0.768, 0.951] |
| Reference: sex only | 0.713 ± 0.132 | 0.710 ± 0.134 | 0.854 | 0.567 | 0.439 | 0.558 [0.398, 0.723]ᵃ |
| Reference: age only | 0.493 ± 0.186 | 0.505 ± 0.136 | 0.507 | 0.503 | 0.004 | 0.463 [0.318, 0.623] |
| Reference: age + sex | 0.667 ± 0.148 | 0.704 ± 0.131 | 0.842 | 0.567 | 0.428 | 0.636 [0.487, 0.792]ᵃ |
| Reference: data quality only | 0.769 ± 0.133 | 0.724 ± 0.115 | 0.602 | 0.847 | 0.483 | 0.758 [0.619, 0.888] |
| AFB (fusion) + sex | 0.921 ± 0.079 | 0.834 ± 0.100 | 0.814 | 0.853 | 0.684 | 0.921 [0.846, 0.981] |
| AFB (fusion) + data quality | 0.886 ± 0.076 | 0.760 ± 0.109 | 0.697 | 0.823 | 0.538 | 0.900 [0.821, 0.964] |

ᵃ Sex and age + sex have few distinct scores, and the logistic model is refitted with a different intercept in every fold, so pooling their probabilities across folds lowers the pooled AUC (sex: 0.558, although the rule "boy = ASD" has an AUC of (23/27 + 17/30)/2 = 0.709). The within-fold AUC in the first column has no such artefact; all primary comparisons therefore use it for every model (Section 3.6 and Table 8; results/additional/primary_fold_auc.csv).


The eye-movement event channels carry most of the signal (0.895 alone), whereas gaze position alone reaches 0.748.

**Sex.** Because 23 of 27 analysed ASD children are boys against 13 of 30 TD children, sex alone separates the groups: the rule that scores every boy as ASD reaches a fold-averaged AUC of 0.710, and the sex-only logistic model reaches 0.713 (balanced accuracy 0.710; Table 5). Age alone carries no signal (0.493), and age and sex together reach 0.667. In fold-averaged AUC, AFB (0.878) is above age and sex (ΔAUC = 0.211, 95% CI 0.066 to 0.349, P = 0.005) and above the sex rule (ΔAUC = 0.167, 0.037 to 0.293, P = 0.011), but the second difference misses the corrected level of 0.01 (Table 8). Adding the behavioural descriptors to sex raises the fold-averaged AUC from 0.710 to 0.921 (ΔAUC = 0.211, 0.132 to 0.293, P < 0.001; exploratory). Among boys only (23 ASD, 13 TD), where sex cannot contribute, AFB reaches a pooled AUC of 0.866 (0.692 to 0.983) and the Raw descriptors 0.886 (0.713 to 1.000). The behavioural signal is therefore not only a sex effect. This evidence, however, rests on the boys-only analysis and the sex + AFB model rather than on a primary comparison, and with 13 TD boys the boys-only estimate is imprecise.

**Recording quality.** ASD children lost tracking on 9.3% of samples against 2.8% for TD children, and contributed less usable data (3.9 against 8.1 min after quality control; Table 3). A reference model built only from recording-quality measures reaches a pooled AUC of 0.758 (0.619 to 0.888) and a fold-averaged AUC of 0.769; among boys, 0.689. AFB is significantly above it (fold-averaged ΔAUC = 0.109, 0.029 to 0.195, P = 0.006; among boys 0.159, 0.028 to 0.296, P = 0.016, exploratory), and adding the quality measures to AFB does not change it (pooled 0.900). Removing only the tracking-lost channel does not remove tracking loss from the inputs, because the fixation, saccade and blink indicators sum to one minus the lost indicator.

**Tracking loss removed from the inputs.** We therefore rebuilt every descriptor from tracked samples only: samples marked as lost are dropped before binning and treated as missing, the fixation, saccade and blink shares are computed among tracked samples, and the lost channel is removed. No input then depends on how much tracking was lost. AFB is unchanged (pooled AUC 0.886, 0.799 to 0.958; fold-averaged 0.892 against 0.878 with all samples, ΔAUC = 0.014, −0.033 to 0.063, P = 0.55). The event channels alone reach 0.905 and the raw window statistics 0.917. AFB remains above the data-quality reference (fold-averaged ΔAUC = 0.123, 0.042 to 0.213, P = 0.003) and the sex rule (0.182, 0.059 to 0.306, P = 0.004). Among boys, the tracked-only model reaches 0.849 (0.680 to 0.969), and its difference from the data-quality reference is 0.151 (0.008 to 0.300, P = 0.041). The eye-tracking result is therefore not produced by tracking loss as such. It may still reflect correlated behaviour, such as how often a child looks away, which in this paradigm is part of what the task measures.

## ASD-FEAT Task A: Diagnosis at 18, 24 and 36 Months (300 Child-Visits of 120 Children)

**Table 6:** Child-visit-level results for Task A (820 sessions; 45 ASD child-visits from 23 children) over 25 test folds (5 × 5). AUC and balanced accuracy are mean ± SD; sensitivity, specificity and MCC are fold means (SDs in results/tables/table6_taskA.csv); pooled out-of-fold AUC has a 95% CI from a bootstrap over children.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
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


Automated video features give a weak signal: AFB reaches a pooled AUC of 0.617 (0.521 to 0.705), and gaze is the most informative modality (0.677). In fold-averaged AUC, AFB (0.620) is not better than age and sex (0.594; ΔAUC = 0.026, −0.153 to 0.142, P = 0.96), nor better than face alone (pooled comparison, P = 0.063). Tracking quality carries no signal (0.444). The expert-coded behaviour summaries reach 0.764 (0.675 to 0.835), significantly above AFB (fold-averaged ΔAUC = −0.150, −0.230 to −0.052, P = 0.002). Evaluating only each child's latest analysed visit, so that every child counts once, gives 0.604 for AFB and 0.710 for the expert codes. At the 0.5 threshold, the tree and kernel baselines predict non-ASD for almost every child-visit, so their balanced accuracy is 0.50 although their AUC is 0.56 to 0.59.

## ASD-FEAT Task B: 36-Month Outcome from 12-Month Sessions (227 Children)

**Table 7:** Child-level results for Task B (425 sessions; 33 children with ASD at 36 months) over 25 test folds. AUC and balanced accuracy are mean ± SD; sensitivity, specificity and MCC are fold means (SDs in results/tables/table7_taskB.csv); pooled out-of-fold AUC has a bootstrap 95% CI.

| Model | AUC | Bal. acc. | Sens. | Spec. | MCC | Pooled AUC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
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


No model predicts the 36-month outcome from 12-month behaviour: no pooled AUC has a 95% CI that lies above 0.5, including tracking quality (0.590) and the expert codes (0.559). Every automated model in Table 7 has a pooled AUC below 0.5; for AFB (gaze, 0.369 [0.265, 0.482]) and the random forest (0.359 [0.257, 0.479]), the 95% CI lies entirely below 0.5. A below-chance AUC is not a usable signal. It can arise when cross-validation is run on small, imbalanced samples without signal, but we did not test this with permutations in Task B.

## Ablation

- **Temporal and entropy descriptors.** On the eye-tracking data, raw window statistics alone match the full model (0.915 vs 0.886; ΔAUC = −0.028, −0.091 to 0.024, P = 0.32). On Task A, Delta and MSE raise the pooled AUC from 0.585 to 0.622, a non-significant gain (full model vs Raw, P = 0.44).
- **Normative deviation scores.** Deviation scores alone are weaker than the full model on both datasets (eye-tracking 0.747 vs 0.886, P = 0.002; Task A 0.550 vs 0.617, P = 0.23), and adding them to the descriptors changes nothing (eye-tracking ΔAUC = −0.007, P = 0.70; Task A −0.005, P = 0.71).
- **Cross-fitting and age norming.** Their effect on discrimination is negligible (Task A without cross-fitting ΔAUC = 0.002, P = 0.90; one reference for all ages −0.004, P = 0.49), because the logistic regression can down-weight a mis-calibrated score.

## Primary Comparisons, Operating Point, Calibration and Permutation Tests

Table 8 collects the pre-specified comparisons in fold-averaged AUC (paired cluster bootstrap over children, 10,000 resamples; pre-specified significance level 0.01). It is generated by scripts/primary_comparisons.py and scripts/make_tables.py from results/additional/primary_comparisons.csv. At the stricter Bonferroni level for all ten comparisons (0.005), only the comparison with the expert codes in Task A (P = 0.002) remains significant; on the eye-tracking data, the differences from age and sex (P = 0.005) and from data quality alone (P = 0.006) lie at or just above that level.

**Table 8:** Pre-specified primary comparisons of AFB (fusion) in fold-averaged AUC, with paired child-level bootstrap 95% CI and two-sided P (pre-specified significance level 0.01; a Bonferroni level over all ten comparisons would be 0.005). The fold-averaged AUCs in this table are recomputed from the stored out-of-fold predictions (scripts/primary_comparisons.py), so they can differ in the third decimal from Tables 5 to 7 (for example, age + sex in Task B: 0.548 vs 0.550 in Table 7). The sex rule scores every boy as ASD; it differs from the sex-only logistic model in Table 5 (0.713).

| Dataset | Comparison | Fold-averaged AUC | ΔAUC [95% CI] | P |
| --- | --- | --- | --- | --- |
| Eye-tracking | AFB vs age + sex | 0.878 vs 0.667 | +0.211 [0.066, 0.349] | 0.005 |
| Eye-tracking | AFB vs descriptor branch | 0.878 vs 0.887 | −0.010 [−0.034, 0.016] | 0.45 |
| Eye-tracking | AFB vs sex rule | 0.878 vs 0.710 | +0.167 [0.037, 0.293] | 0.011 |
| Eye-tracking | AFB vs data quality | 0.878 vs 0.769 | +0.109 [0.029, 0.195] | 0.006 |
| Task A | AFB vs age + sex | 0.620 vs 0.594 | +0.026 [−0.153, 0.142] | 0.96 |
| Task A | AFB vs descriptor branch | 0.620 vs 0.619 | +0.000 [−0.008, 0.015] | 0.82 |
| Task A | AFB vs expert codes | 0.620 vs 0.769 | −0.150 [−0.230, −0.052] | 0.002 |
| Task B | AFB vs age + sex | 0.425 vs 0.548 | −0.123 [−0.240, −0.007] | 0.041 |
| Task B | AFB vs descriptor branch | 0.425 vs 0.429 | −0.004 [−0.015, 0.007] | 0.49 |
| Task B | AFB vs expert codes | 0.425 vs 0.571 | −0.146 [−0.272, −0.017] | 0.025 |


**Operating point.** For each outer split, we set the threshold giving a specificity of 0.80 on inner cross-validated predictions of the training part and applied it unchanged to the test fold (5 repeats of five-fold cross-validation, 25 test folds). On the eye-tracking data, AFB then reaches a sensitivity of 0.76 ± 0.21 at a specificity of 0.80 ± 0.14. The raw-statistics model reaches 0.86 ± 0.13 at 0.81, and data quality alone 0.65 ± 0.21 at 0.81. The sex reference, whose two-valued score cannot be thresholded finely, reaches 0.82 at a specificity of only 0.59. On Task A, the same procedure gives AFB a sensitivity of 0.35 ± 0.17 at a specificity of 0.77 ± 0.09, its descriptor branch 0.35 at 0.78, and the expert-code reference 0.56 ± 0.15 at 0.80. At a specificity a screening programme might accept, the video descriptors would therefore miss about two thirds of autistic children at 18 to 36 months.

**Probabilities.** The PR-AUC is 0.894 on the eye-tracking data (prevalence 0.47) and 0.195 on Task A (prevalence 0.15), against 0.400 for the expert-code reference; on Task B it is 0.133, below the prevalence of 0.145. Brier scores are 0.153 on the eye-tracking data and 0.183 on Task A. Calibration slopes are far from 1: 2.28 on the eye-tracking data, so the regularised probabilities are too cautious, and 0.51 on Task A, so they are too extreme for the little signal present. The negative calibration intercept on Task A (−1.47) shows that probabilities are too high on average, as expected from class-balanced weighting at a prevalence of 15%. The probabilities should be read as ranking scores, and any clinical use would require recalibration on the target population.

**Permutation test.** We reran the whole pipeline (one repeat of subject-grouped five-fold cross-validation) 200 times on each dataset after permuting diagnoses between children (Section 3.6). On the eye-tracking data, the observed pooled AUC of 0.904 exceeded all 200 permuted runs (null mean 0.506, 95th percentile 0.679, maximum 0.788), giving P = 0.005, the smallest value 200 permutations allow. On ASD-FEAT Task A, the observed AUC of 0.602 lay just below the 95th percentile of the null (null mean 0.504, 95th percentile 0.611, maximum 0.682; 16 of 200 permuted runs reached it), giving P = 0.085. The Task A signal is therefore not distinguishable from chance at the 0.05 level, consistent with the primary comparison against age and sex (P = 0.96). Task B was not permuted because its pooled AUC is already below 0.5.

## Comparison with the ASD-FEAT Paper's Protocol

The ASD-FEAT paper reports an AUC of 0.88 for human-coded features and 0.82 for its automated pipeline [8], against 0.764 for the expert codes under our protocol. To locate the gap, we moved the expert-code model one step at a time from our protocol to the one described in that paper (Table 9).

**Table 9:** Expert-coded behaviour model (logistic regression) under protocol variants; AUC as mean ± SD over 5 repeats, each repeat pooled over its own folds. Tables 5 to 7 instead average probabilities over repeats before pooling, so P0 (0.761) is slightly below the pooled 0.764 of the same model in Table 6.

| Step | Change | Units (ASD) | AUC |
| --- | --- | --- | --- |
| P0 | Our protocol: visits 18–36 months with usable video, child-visit unit, 5-fold grouped CV, class weights, expert codes only | 300 (45) | 0.761 ± 0.006 |
| P1 | + age and sex as inputs | 300 (45) | 0.811 ± 0.009 |
| P2 | + session instead of child-visit as unit | 820 (120) | 0.773 ± 0.008 |
| P3 | + SMOTE-Tomek resampling (synthetic minority oversampling, then Tomek-link cleaning) instead of class weights | 820 (120) | 0.772 ± 0.009 |
| P4 | + 10 folds instead of 5 | 820 (120) | 0.774 ± 0.007 |
| P5 | + sessions without usable video | 823 (121) | 0.780 ± 0.003 |
| P6 | + visits at 6 to 12 months | 1,675 (125) | 0.852 ± 0.004 |
| P7 | P6 with folds not grouped by child | 1,675 (125) | 0.864 ± 0.002 |


Two steps account for most of the difference. Adding age and sex raises the AUC by 0.05. Adding the 6- to 12-month visits raises it by a further 0.07: almost no infant has an ASD diagnosis at those visits (4 of 852 sessions), so the model can separate them by age alone. Ungrouped folds add 0.01; resampling and the number of folds matter little. Our tasks keep the age range narrow and leave age out of the behavioural models, so their AUCs measure behaviour rather than visit age.

# Discussion

**What the eye-tracking result means.** The result passes most of the checks a screening model should pass; these checks are reported in Sections 4.1 and 4.5. Against the sex rule alone, however, the primary comparison narrowly misses the corrected level (P = 0.011), so the claim that the descriptors carry signal beyond sex rests on the boys-only and sex + AFB analyses. The result may still share behaviour that also causes tracking loss, such as looking away from the screen, and parts of it may not transfer to settings with different equipment, calibration or instructions.

**Why automated video falls short of expert codes on ASD-FEAT.** The expert codes measure social behaviour directly: whether the child looks at the adult's face, smiles at the adult or vocalises. Our channels describe the child's face and head in isolation, from one fixed camera, with gaze estimated by a model that was not developed for infants [28] and may be less reliable under their frequent non-frontal poses. Gaze is the most informative of our modalities, consistent with the expert codes being dominated by looking behaviour, but a simple geometric estimate of gaze towards the adult did not close the gap (Supplementary Section S3). Better social-gaze estimation, not more temporal statistics, is the likely path to improvement. The higher AUCs in the ASD-FEAT paper are largely explained by including age and very early visits, where diagnosis is almost absent (Table 9).

**What the ablation says about normative modelling.** Deviation from a normative model of non-ASD behaviour is an appealing basis for explainable screening, because it states how unusual a child's behaviour is. On the eye-tracking data and in Task A, however, deviation scores alone are weaker than the descriptors they are computed from and add nothing when combined with them. Cross-fitting and age norming, which make the scores statistically sound, do not change discrimination. We therefore present the normative branch as a way to describe a child's behaviour in clinically readable terms (Supplementary Section S2), not as a source of accuracy. For explainable AI in healthcare, this is a useful negative result: the most readable representation was not the most predictive, and claims that it is should be tested with the same ablation.

**Early prediction.** The absence of any signal at 12 months, even for the expert codes, is consistent with the prospective study of Ozonoff et al.: gaze to faces, social smiles and directed vocalisations were similar in both groups at 6 months and then declined in the ASD group, with significant differences in gaze to faces and vocalisations from 12 months and in social smiles from 18 months [36]. At 12 months these differences are only beginning to emerge and may still be too small to classify individual children. Claims of video-based ASD prediction before 12 months should be treated with caution unless validated on independent cohorts.

**Limitations.**

- Small samples: 57 children in the eye-tracking data and 23 children with ASD in Task A. Confidence intervals are wide, and the boys-only analysis rests on 13 TD boys.
- The eye-tracking groups differ in sex ratio, recording quality, amount of data and the set of experiments each child completed. Our reference models and boys-only analysis reduce but cannot remove these concerns.
- The eye-tracking data compare diagnosed children aged 2.7 to 12.9 years with TD children, a case-control design rather than population screening.
- ASD-FEAT is an enriched infant-sibling cohort; precision and negative predictive value do not transfer to population screening.
- Head pose is approximated from 2-D landmarks because the release contains no 3-D pose; Gaze360 and OpenFace are less reliable for infants and non-frontal faces.
- No external validation: each dataset is evaluated by cross-validation within itself, because the two datasets do not share signals.
- The social-gaze sign convention used label-related information from 60 sessions that were not excluded from evaluation; the extension is exploratory.

# Conclusion

Temporal descriptors of eye-tracking behaviour separate autistic from typically developing children with a pooled AUC of 0.886 (95% CI 0.799 to 0.961). This result is significantly above age and sex and above recording quality alone at the pre-specified level, unchanged when tracking loss is removed from the inputs, and present among boys only, but not significantly above the sex rule at the corrected level. Face, head and gaze descriptors from infant play video carry at most a weak signal at 18 to 36 months (0.617, not distinguishable from a permutation null, P = 0.085) and none at 12 months, and remain below human-coded social behaviour (0.764). Normative deviation scores give a readable description of how atypical a child's behaviour is but do not improve discrimination, and simple window statistics perform as well as the full model. Future work should focus on better estimation of social gaze from video, on reporting data-quality references alongside every screening result, and on external validation across cohorts.

**Acknowledgement:** We thank the creators of the ASD-FEAT and eye-tracking datasets for making their data public. During the preparation of this manuscript, the authors used Claude (Anthropic), an AI assistant, to help write analysis code, run the experiments, and draft and edit the text. The authors reviewed and edited all output, checked every reported number against the code outputs, and take full responsibility for the content of the publication.

**Funding Statement:** The authors received no specific funding for this study.

**Author Contributions:** The authors confirm contribution to the paper as follows: study conception and design: Nguyen Trong Tung, Do Nang Toan; analysis and interpretation of results: Nguyen Trong Tung, Dang Vinh; draft manuscript preparation: Nguyen Trong Tung; language editing and proofreading of the manuscript: Dang Vinh; supervision and critical revision of the manuscript: Do Nang Toan. Data collection is not applicable (public data). All authors reviewed the results and approved the final version of the manuscript.

**Availability of Data and Materials:** The data supporting the findings of this study are openly available. ASD-FEAT is available from Zenodo at https://doi.org/10.5281/zenodo.22261227 under its research-use terms, and the eye-tracking dataset from Figshare at https://doi.org/10.6084/m9.figshare.20113592 under CC BY 4.0. All code to reproduce the features, experiments, tables and figures, with pinned package versions, is available at https://github.com/tungqn/AFB_CMC; every table can be regenerated from the stored result files with scripts/make_tables.py.

**Ethics Approval:** This study is a secondary analysis of de-identified, publicly released data and involved no new data collection. The original studies obtained ethical approval and informed consent from parents or guardians [8,9]. We made no attempt to re-identify participants and complied with each dataset's terms of use.

**Conflicts of Interest:** The authors declare no conflicts of interest to report regarding the present study.

**Supplementary Materials:** Supplementary Sections S1 to S3 (full eye-tracking results, standardised coefficients and the exploratory social-gaze channel) and Tables S1 and S2 are provided in a separate file.

# References {.unnumbered}

1. Falck-Ytter T. Gaze performance during face-to-face communication: a live eye tracking study of typical children and children with autism. Res Autism Spectr Disord. 2015;17:78–85. doi:10.1016/j.rasd.2015.06.007.
2. Liu W, Li M, Yi L. Identifying children with autism spectrum disorder based on their face processing abnormality: a machine learning framework. Autism Res. 2016;9(8):888–98. doi:10.1002/aur.1615.
3. Martin KB, Hammal Z, Ren G, Cohn JF, Cassell J, Ogihara M, et al. Objective measurement of head movement differences in children with and without autism spectrum disorder. Mol Autism. 2018;9:14. doi:10.1186/s13229-018-0198-4.
4. Zhao Z, Zhu Z, Zhang X, Tang H, Xing J, Hu X, et al. Atypical head movement during face-to-face interaction in children with autism spectrum disorder. Autism Res. 2021;14(6):1197–208. doi:10.1002/aur.2478.
5. Krishnappa Babu PR, Di Martino JM, Chang Z, Perochon S, Carpenter KLH, Compton S, et al. Exploring complexity of facial dynamics in autism spectrum disorder. IEEE Trans Affect Comput. 2023;14(2):919–30. doi:10.1109/TAFFC.2021.3113876.
6. Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. NeuroImage. 2018;180:68–77. doi:10.1016/j.neuroimage.2017.06.061.
7. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804.
8. Liaqat S, Helvaci H, Cheung SC, Wu C, Chen D, Chuah CN, et al. ASD-FEAT: a multi-modal infant video-derived dataset for early ASD risk prediction [preprint]. arXiv:2610.04051. 2026. Dataset: Zenodo. doi:10.5281/zenodo.22261227.
9. Cilia F, Carette R, Elbattah M, Guérin JL, Dequen G. Eye-tracking dataset to support the research on autism spectrum disorder. In: Proceedings of the 1st Workshop on Scarce Data in Artificial Intelligence for Healthcare (SDAIH 2022). Setúbal: SCITEPRESS; 2022. p. 59–64. doi:10.5220/0011540900003523. Dataset: Figshare. doi:10.6084/m9.figshare.20113592.
10. Hashemi J, Dawson G, Carpenter KLH, Campbell K, Qiu Q, Espinosa S, et al. Computer vision analysis for quantification of autism risk behaviors. IEEE Trans Affect Comput. 2021;12(1):215–26. doi:10.1109/TAFFC.2018.2868196.
11. Campbell K, Carpenter KLH, Hashemi J, Espinosa S, Marsan S, Schaich Borg J, et al. Computer vision analysis captures atypical attention in toddlers with autism. Autism. 2019;23(3):619–28. doi:10.1177/1362361318766247.
12. Costa M, Goldberger AL, Peng CK. Multiscale entropy analysis of complex physiologic time series. Phys Rev Lett. 2002;89(6):068102. doi:10.1103/PhysRevLett.89.068102.
13. Richman JS, Moorman JR. Physiological time-series analysis using approximate entropy and sample entropy. Am J Physiol Heart Circ Physiol. 2000;278(6):H2039–49. doi:10.1152/ajpheart.2000.278.6.H2039.
14. Banire B, Al Thani D, Qaraqe M, Mansoor B. Face-based attention recognition model for children with autism spectrum disorder. J Healthc Inform Res. 2021;5(4):420–45. doi:10.1007/s41666-021-00101-y.
15. Rezaee K, Attar H, Khosravi M. A review of machine learning-based methods for automatically detecting autism spectrum disorder in children's faces. In: 2023 2nd International Engineering Conference on Electrical, Energy, and Artificial Intelligence (EICEEAI). IEEE; 2023. p. 1–5. doi:10.1109/EICEEAI60672.2023.10590257.
16. Zhao Z, Xing J, Zhang X, Qu X, Hu X, Lu J. Random and short-term excessive eye movement in children with autism during face-to-face conversation. J Autism Dev Disord. 2022;52(8):3699–710. doi:10.1007/s10803-021-05255-7.
17. Noris B, Nadel J, Barker M, Hadjikhani N, Billard A. Investigating gaze of children with ASD in naturalistic settings. PLoS One. 2012;7(9):e44144. doi:10.1371/journal.pone.0044144.
18. da Silva Sá RO, Michelassi GC, Butrico DS, Franco FO, Sumiya FM, Portolese J, et al. Enhancing ensemble classifiers utilizing gaze tracking data for autism spectrum disorder diagnosis. Comput Biol Med. 2024;182:109184. doi:10.1016/j.compbiomed.2024.109184.
19. Fakhar U, Elkarami B, Alkhateeb A. Machine learning model to predict autism spectrum disorder using eye gaze tracking. In: 2023 IEEE International Conference on Bioinformatics and Biomedicine (BIBM). Istanbul, Türkiye: IEEE; 2023. p. 4002–6. doi:10.1109/BIBM58861.2023.10386016.
20. Carette R, Elbattah M, Cilia F, Dequen G, Guérin JL, Bosche J. Learning to predict autism spectrum disorder based on the visual patterns of eye-tracking scanpaths. In: Proceedings of the 12th International Joint Conference on Biomedical Engineering Systems and Technologies (BIOSTEC 2019), Volume 5: HEALTHINF. Prague, Czech Republic: SCITEPRESS; 2019. p. 103–12. doi:10.5220/0007402601030112.
21. Su T, Yang M, Zhou W, Tao Y, Ni M, Zheng W, et al. Joint probabilistic modeling analysis of head and eye behaviors in autism spectrum disorder children based on a social interaction paradigm. Biomed Signal Process Control. 2025;106:107669. doi:10.1016/j.bspc.2025.107669.
22. Marquand AF, Rezek I, Buitelaar J, Beckmann CF. Understanding heterogeneity in clinical cohorts using normative models: beyond case-control studies. Biol Psychiatry. 2016;80(7):552–61. doi:10.1016/j.biopsych.2015.12.023.
23. Jackson JE, Mudholkar GS. Control procedures for residuals associated with principal component analysis. Technometrics. 1979;21(3):341–9. doi:10.1080/00401706.1979.10489779.
24. Ojala M, Garriga GC. Permutation tests for studying classifier performance. J Mach Learn Res. 2010;11:1833–63.
25. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS One. 2015;10(3):e0118432. doi:10.1371/journal.pone.0118432.
26. Li J, Chheang V, Kullu P, Brignac E, Guo Z, Bhat A, et al. MMASD: a multimodal dataset for autism intervention analysis. In: International Conference on Multimodal Interaction (ICMI 2023). Paris, France: ACM; 2023. p. 397–405. doi:10.1145/3577190.3614117.
27. Baltrušaitis T, Zadeh A, Lim YC, Morency LP. OpenFace 2.0: facial behavior analysis toolkit. In: 2018 13th IEEE International Conference on Automatic Face & Gesture Recognition (FG 2018). Xi'an, China: IEEE; 2018. p. 59–66. doi:10.1109/FG.2018.00019.
28. Kellnhofer P, Recasens A, Stent S, Matusik W, Torralba A. Gaze360: physically unconstrained gaze estimation in the wild. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). Seoul, Korea: IEEE; 2019. p. 6911–20. doi:10.1109/ICCV.2019.00701.
29. Ahmed ZAT, Albalawi E, Aldhyani THH, Jadhav ME, Janrao P, Obeidat MRM. Applying eye tracking with deep learning techniques for early-stage detection of autism spectrum disorders. Data. 2023;8(11):168. doi:10.3390/data8110168.
30. El Ayat N, Boutalline M, Tannouche A. Graph neural networks and sequential architectures for autism detection from eye-tracking biomarkers: a multi-site study. BMC Psychiatry. 2026;26:621. doi:10.1186/s12888-026-08256-x.
31. Stuart N, Whitehouse A, Palermo R, Bothe E, Badcock N. Eye gaze in autism spectrum disorder: a review of neural evidence for the eye avoidance hypothesis. J Autism Dev Disord. 2023;53(5):1884–905. doi:10.1007/s10803-022-05443-z.
32. Yang P, Fang R, Weng X. Atypical facial expression characteristics in children with autism spectrum disorder and their application in early screening. Adv Psychol Sci. 2025;33(4):588–97. doi:10.3724/SP.J.1042.2025.0588. (In Chinese.)
33. Boutrus M, Gilani SZ, Alvares GA, Maybery MT, Tan DW, Mian A, et al. Increased facial asymmetry in autism spectrum conditions is associated with symptom presentation. Autism Res. 2019;12(12):1774–83. doi:10.1002/aur.2161.
34. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W, et al. Double/debiased machine learning for treatment and structural parameters. Econom J. 2018;21(1):C1–68. doi:10.1111/ectj.12097.
35. Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. Scikit-learn: machine learning in Python. J Mach Learn Res. 2011;12:2825–30.
36. Ozonoff S, Iosif AM, Baguio F, Cook IC, Hill MM, Hutman T, et al. A prospective study of the emergence of early behavioral signs of autism. J Am Acad Child Adolesc Psychiatry. 2010;49(3):256–66.e2. doi:10.1016/j.jaac.2009.11.009.
