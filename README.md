# AFB (Atypical Facial Behaviour) — an open baseline pipeline and reproducible benchmark for ASD screening from facial, head and gaze behaviour

Code for the revised manuscript *"How Far Do Temporal Facial, Head and Gaze Behaviour Descriptors Go in Autism Screening? A Reproducible Benchmark on Two Public Datasets"*. AFB (Atypical Facial Behaviour) was earlier called "AFB-Net"; it is a feature-and-linear-model pipeline, not a neural network.

Every number reported in the manuscript is produced by the scripts in this repository on the two
public datasets below. Nothing is hand-entered.

## Datasets (not redistributed here — download from the original sources)

| Dataset | Content | Access | Licence |
|---|---|---|---|
| **ASD-FEAT** (Liaqat et al., 2026), Zenodo [10.5281/zenodo.22261227](https://doi.org/10.5281/zenodo.22261227) | 1,846 three-minute adult–child play sessions from 318 infants (6–36 months), per-frame OpenFace landmarks, AUs and Gaze360 gaze at 30 Hz; clinical ASD outcome | Open download, no registration | Research-only use terms (cite, no re-identification, no commercial deployment); OpenFace 2.0 and Gaze360 non-commercial terms propagate |
| **Eye-tracking dataset for ASD research** (Cilia et al., 2022), Figshare [20113592](https://figshare.com/articles/dataset/Eye_tracking_Dataset_to_Support_the_Research_on_Autism_Spectrum_Disorder/20113592) | Raw eye-tracking (SMI RED, 50/60 Hz) of 59 children (29 ASD, 30 TD, 3–13 y) watching 25 video/image stimuli | Open download | CC BY 4.0 |

Only `parquet_files.tar.gz` (5.6 GB) and `metadata.tar.gz` are needed from ASD-FEAT.

## Pipeline

1. **Behavioural channels.** ASD-FEAT: 29 channels in 3 modalities (head: roll, yaw/pitch proxies,
   scale, position; gaze: Gaze360 3-D vector; face: EAR, MAR, asymmetry, 17 AU intensities), 15 Hz.
   Cilia: gaze point (x, y) and eye-movement event indicators (fixation, saccade, blink, track loss), 30 Hz.
2. **Window descriptors** (`afb/features.py`): sliding windows; per channel *raw* statistics, *delta*
   (first-difference) statistics and *multiscale sample entropy* (scales 1–3).
3. **Normative anomaly branch** (`afb/model.py`): PCA models fitted on non-ASD training windows only
   (per modality, optionally per age stratum); window SPE and Hotelling T² summarised per recording.
   Training-set scores are **cross-fitted** (subject-disjoint inner folds).
4. **Classifier**: class-balanced L2 logistic regression, C tuned by inner subject-grouped CV.
5. **Evaluation** (`afb/evaluate.py`): repeated stratified *subject-grouped* K-fold CV; recording
   probabilities averaged per evaluation unit (child, or child-visit); metrics per fold (mean ± SD),
   pooled out-of-fold AUC with bootstrap 95% CI, paired bootstrap tests. Balanced accuracy is
   computed with scikit-learn and always equals (sensitivity + specificity)/2.

## Reproduce

```bash
pip install -r requirements.txt
# Cilia et al.
python scripts/extract_cilia.py --root "/path/Eye-Tracking Dataset" --out data/cilia_windows_v2.pkl
python scripts/run_experiments.py --dataset cilia --cache data/cilia_windows_v2.pkl --repeats 10
# (the paper's age/sex and experiment-identity checks are part of this run; they were
#  originally run separately into results/cilia_refs)
# ASD-FEAT
python scripts/extract_asdfeat.py --root /path/asdfeat --out data
python scripts/run_experiments.py --dataset asdfeat_taskA --cache data/asdfeat_taskA.pkl --repeats 5
python scripts/run_experiments.py --dataset asdfeat_taskB --cache data/asdfeat_taskB.pkl --repeats 5
# exploratory social-gaze channel (Section 6.5)
AFB_SOCIAL=1 python scripts/extract_asdfeat.py --root /path/asdfeat --out data_social
python scripts/run_experiments.py --dataset asdfeat_taskA_social --cache data_social/asdfeat_taskA.pkl --repeats 5 \
    --only "AFB (fusion),AFB (social),Abl: Raw+Delta+MSE"
python scripts/make_figures.py
```

Results are written to `results/<dataset>/` (`summary.csv`, per-fold metrics, out-of-fold
predictions, paired tests).

## Main results (pooled out-of-fold AUC, 95% bootstrap CI)

| Task | AFB (fusion) | Descriptors only | Anomaly only | Reference |
|---|---|---|---|---|
| Eye-tracking, 57 children | 0.886 [0.799, 0.961] | 0.894 [0.808, 0.963] | 0.747 [0.603, 0.872] | age+sex 0.636 |
| ASD-FEAT A, diagnosis at 18–36 mo (300 child-visits) | 0.617 [0.535, 0.691] | 0.622 [0.540, 0.697] | 0.550 [0.455, 0.644] | expert codes 0.764 |
| ASD-FEAT B, 36-mo outcome from 12 mo (227 children) | 0.443 [0.331, 0.557] | 0.437 [0.327, 0.552] | 0.486 [0.380, 0.592] | expert codes 0.559 |

Full tables: `figures/table_*.csv`; paired tests: `results/*/paired_tests.csv`.
The exploratory social-gaze channel is enabled with `AFB_SOCIAL=1` when running `extract_asdfeat.py`.
