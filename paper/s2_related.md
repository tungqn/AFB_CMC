## 2 Related Work

### 2.1 Facial Behaviour and Its Dynamics

Children with ASD show atypical facial expressiveness and reduced attention to faces compared with TD children [@falck; @liu]. Computer-vision studies have quantified these differences from video: Hashemi et al. measured head turns, gaze and affect during structured tasks [@hashemi], and Campbell et al. found atypical attention to social stimuli in toddlers from tablet-camera video [@campbell]. Krishnappa Babu et al. applied multiscale entropy to landmark trajectories of the eyebrow and mouth regions and reported more complex, less predictable facial dynamics in autistic children [@babu]. Multiscale entropy [@costa], built on sample entropy [@richman], summarises the irregularity of a signal at several time scales with few parameters. Face-based attention recognition [@banire] and the wider literature on face-based ASD detection [@rezaee] mostly classify single images, which ignores these dynamics.

### 2.2 Gaze and Head Movement

Reduced looking at the eyes and face and shorter, more scattered fixations are among the most replicated findings in ASD [@falck; @zhaoeye; @noris]. Eye-tracking classifiers have used fixation and saccade statistics with ensembles [@sa; @fakhar] and scanpath images with convolutional networks [@carette]. Martin et al. found that children with ASD move the head faster and over a wider range when viewing social stimuli [@martin], Zhao et al. reported less stable head movement during face-to-face conversation [@zhaohead], and Su et al. jointly modelled head and eye behaviour in a social-interaction paradigm [@su].

### 2.3 Normative Modelling and Evaluation Under Small Samples

Normative models describe the typical range of a measure in a reference population and score individuals by their deviation from it, which suits heterogeneous conditions such as ASD and gives each prediction a direct reading as a distance from the typical range [@marquand]. PCA residual (squared prediction error, SPE) and Hotelling T² statistics are the classical way to do this for multivariate data [@jackson]. With small clinical samples, cross-validation estimates have wide error bars [@varoquaux], and leakage between training and test data, for example recordings of one child in both, is a common cause of inflated results in machine-learning-based science [@kapoor]. Label-permutation tests [@ojala] and precision-recall analysis under class imbalance [@saito] are standard safeguards.

### 2.4 Public ASD Behaviour Datasets and Published Results

Most video-based ASD studies use private data. Public resources include the eye-tracking recordings of 59 children released by Cilia et al. [@cilia], the MMASD therapy-session dataset, which has no comparison group [@mmasd], and, since 2026, ASD-FEAT, which releases per-frame OpenFace [@openface] and Gaze360 [@gaze360] features with clinical outcomes for an infant-sibling cohort [@asdfeat].

Several studies report results on the Cilia et al. data (Table 1). Near-perfect accuracies come from protocols that split individual gaze samples rather than children into training and test sets, so the same child's samples appear on both sides; such numbers measure recognition of individuals rather than of diagnosis. The one study we found with participant-level validation pooled these data with a second dataset and reports AUCs of 0.81 to 0.86, close to our estimates.

**Table 1:** Published results on the Cilia et al. eye-tracking dataset. Splitting unit as described in each paper; "sample-level" means that rows of gaze data were split without grouping by child.

| Study | Input and model | Validation and splitting unit | Reported result |
|---|---|---|---|
| Cilia et al. 2022 [@cilia] | Dataset release | No classification reported | — |
| Ahmed et al. 2023 [@ahmed] | 16 selected gaze features per sample; LSTM, CNN-LSTM, GRU, BiLSTM | Train/test split of about 1.17 million samples; no grouping by child described | Accuracy 96.4–98.3% |
| Al-Adhaileh et al. 2025 [@aladhaileh] | Gaze features per sample; LSTM, CNN-LSTM | Stratified 5-fold CV over about 1.05 million samples; fold sizes indicate sample-level splits | Accuracy 99.7–99.8% |
| El Ayat et al. 2026 [@elayat] | 128 window features; GNN, BiLSTM, MLP; Cilia data pooled with Saliency4ASD (84 children) | Leave-one-subject-out (participant level) | AUC 0.81–0.86 |
| This work | Window descriptors (+ normative deviation); logistic regression | Repeated 5-fold CV grouped by child | Pooled AUC 0.886 (0.799–0.961) |
