# AFB (Atypical Facial Behaviour) — a reproducible benchmark for autism screening from facial, head-movement and gaze behaviour

Code and results for the manuscript

> Nguyen Trong Tung, Do Nang Toan, Dang Vinh. *Evaluating Temporal Facial, Head-Movement and Gaze Behaviour Descriptors for Autism Screening in Children: A Reproducible Benchmark on Two Public Datasets.* Submitted to *Computers, Materials & Continua*.

AFB is an open, linear baseline pipeline (window descriptors + normative deviation scores + logistic regression), not a neural network; it was earlier called "AFB-Net". The final manuscript text is in [`paper/manuscript_CMC_final.md`](paper/manuscript_CMC_final.md) and the supplementary material in [`paper/supplementary_CMC_final.md`](paper/supplementary_CMC_final.md).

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
pip install -r requirements.txt   # pinned versions, Python 3.13
# Cilia et al.
python scripts/extract_cilia.py --root "/path/Eye-Tracking Dataset" --out data/cilia_windows_v2.pkl
python scripts/run_experiments.py --dataset cilia --cache data/cilia_windows_v2.pkl --repeats 10
# (the paper's age/sex and experiment-identity checks are part of this run; they were
#  originally run separately into results/cilia_refs)
# ASD-FEAT
python scripts/extract_asdfeat.py --root /path/asdfeat --out data
python scripts/run_experiments.py --dataset asdfeat_taskA --cache data/asdfeat_taskA.pkl --repeats 5
python scripts/run_experiments.py --dataset asdfeat_taskB --cache data/asdfeat_taskB.pkl --repeats 5
# exploratory social-gaze channel (Supplementary Section S3)
AFB_SOCIAL=1 python scripts/extract_asdfeat.py --root /path/asdfeat --out data_social
python scripts/run_experiments.py --dataset asdfeat_taskA_social --cache data_social/asdfeat_taskA.pkl --repeats 5 \
    --only "AFB (fusion),AFB (social),Abl: Raw+Delta+MSE"
python scripts/make_figures.py          # figures at 600 dpi (CMC requirement) and figures/table_*.csv

# Reference models, confound checks, calibration, permutation tests (outputs in results/additional/)
python scripts/cilia_quality.py --root "/path/Eye-Tracking Dataset"   # per-recording data-quality covariates
python scripts/additional_analyses.py cilia      # sex/age/data-quality references, AFB+covariates, boys only, MLP
python scripts/additional_analyses.py asdfeat    # participant flow, tracking-quality reference, MLP
python scripts/additional_analyses.py cluster    # Task A child-level bootstrap CIs and paired tests
python scripts/additional_analyses.py fixedspec  # sensitivity at specificity 0.80 (threshold from inner CV)
python scripts/additional_analyses.py calib      # PR-AUC, Brier score, calibration slope
python scripts/additional_analyses.py perm       # label-permutation test (whole pipeline rerun)
python scripts/additional_analyses.py protocol   # step-by-step reproduction of the dataset paper's protocol
python scripts/explain.py data/cilia_windows_v2.pkl cilia            # standardised coefficients
python scripts/explain.py data/asdfeat_taskA.pkl asdfeat_taskA
python scripts/deviation_profile.py            # per-child share of deviating windows
# Eye-tracking with tracking loss removed from every input (lost samples dropped, no `lost` channel)
AFB_TRACKED_ONLY=1 python scripts/extract_cilia.py --root "/path/Eye-Tracking Dataset" --out data/cilia_windows_tracked.pkl
python scripts/additional_analyses.py tracked
python scripts/additional_analyses.py perm asdfeat_taskA 200   # 200 label permutations for Task A
# Effect of the splitting unit (Table 6): leakage-free vs leaky splits, with permuted labels as control
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/leakage_experiment.py true --repeats 10 --jobs 4
python scripts/leakage_experiment.py perm --n-perm 200 --jobs 4     # about 1 h on 4 cores; resumable
python scripts/leakage_experiment.py report
# Deep-learning baselines (Table 5): 1D-CNN and GRU on the same outer folds, CPU only
python scripts/extract_cilia.py --root "/path/Eye-Tracking Dataset" --out data/cilia_windows_v2.pkl --save-series data/cilia_series.pkl
python scripts/deep_baselines.py run --jobs 4                       # about 20 min on 4 cores; resumable
python scripts/deep_baselines.py report
# Primary comparisons (Table 9): fold-averaged AUC, paired child-level cluster bootstrap (100,000 resamples), Holm
python scripts/primary_comparisons.py
# Every manuscript table, regenerated from the result files
python scripts/make_tables.py                  # results/tables/*.csv and results/tables/tables.md
python scripts/check_numbers.py paper/manuscript_CMC_final.md # lists 3-decimal numbers not found in results/
# Manuscript figures (Figures 1-3, PDF/SVG and PNG/TIFF at 600 dpi)
python scripts/make_fig_pipeline_auc.py        # Figure 1 (pipeline) and Figure 3 (pooled AUC, read from results/tables)
python scripts/make_fig_compared_models.py     # Figure 2 (ablations and reference models)
```

Long jobs (`perm`, `fixedspec`) run fastest with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

Results are written to `results/<dataset>/` (`summary.csv`, per-fold metrics, out-of-fold
predictions, paired tests).

A map from every manuscript table, figure and section to its result file is in [`results/README.md`](results/README.md).

## Main results (pooled out-of-fold AUC, 95% bootstrap CI)

| Task | AFB (fusion) | Descriptors only | Anomaly only | Reference |
|---|---|---|---|---|
| Eye-tracking, 57 children | 0.886 [0.799, 0.961] | 0.894 [0.808, 0.963] | 0.747 [0.603, 0.872] | age+sex 0.636 |
| ASD-FEAT A, diagnosis at 18–36 mo (300 child-visits, 120 children) | 0.617 [0.521, 0.705]† | 0.622 [0.526, 0.709]† | 0.550 [0.465, 0.636]† | expert codes 0.764 |
| ASD-FEAT B, 36-mo outcome from 12 mo (227 children) | 0.443 [0.331, 0.557] | 0.437 [0.327, 0.552] | 0.486 [0.380, 0.592] | expert codes 0.559 |

† Task A CIs resample children (cluster bootstrap, `results/additional/asdfeat_taskA_cluster_ci.csv`).
Eye-tracking checks (fold-averaged AUC, paired child-level bootstrap, `results/additional/primary_comparisons.csv`):
AFB 0.878 vs age + sex 0.667 (Holm-adjusted P = 0.041), vs data quality 0.769 (0.0498, borderline), vs the sex rule 0.710
(0.082, not significant). With tracking loss removed from every input AFB is unchanged (pooled 0.886);
boys only 0.866 (all samples) and 0.849 (tracked samples only).

Full tables: `figures/table_*.csv`; paired tests: `results/*/paired_tests.csv`.
The exploratory social-gaze channel is enabled with `AFB_SOCIAL=1` when running `extract_asdfeat.py`.

Effect of the splitting unit (random forest on 4-s windows, `results/leakage/leakage_table.csv`): AUC 0.608 when folds are
split by child, 0.878 when split by window, and still 0.837 when split by window with diagnoses permuted between children.
Deep-learning baselines (`results/deep/summary.csv`): pooled AUC 0.772 (1D-CNN) and 0.835 (GRU).

## Manuscript figures and tables

| Manuscript | File | Produced by |
|---|---|---|
| Figure 1 | `figures/fig_pipeline.*` | `scripts/make_fig_pipeline_auc.py` |
| Figure 2 | `figures/fig_compared_models.*` | `scripts/make_fig_compared_models.py` |
| Figure 3 | `figures/fig_pooled_auc.*` | `scripts/make_fig_pipeline_auc.py` |
| Tables 3-10, S1, S2 | `results/tables/*.csv`, `results/tables/tables.md` | `scripts/make_tables.py` |
| Table 6 (splitting unit) | `results/leakage/` | `scripts/leakage_experiment.py` |
| Table 5, 1D-CNN and GRU rows | `results/deep/` | `scripts/deep_baselines.py` |
| Table 9 (primary comparisons) | `results/additional/primary_comparisons.csv` | `scripts/primary_comparisons.py` |

The ten primary comparisons are adjusted together with the Holm method (adjusted P < 0.05). The analysis
plan was not preregistered: a first version compared pooled AUCs, and the fold-averaged AUC replaced them
after the pooling artefact described in `scripts/primary_comparisons.py` had been observed. The Git history
keeps both versions.

A step-by-step guide in Vietnamese is in [`docs/HUONG_DAN_THUC_NGHIEM.md`](docs/HUONG_DAN_THUC_NGHIEM.md).

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The licence does not cover the two
datasets or files derived from them (`results/`): ASD-FEAT stays under its research-use terms and the
non-commercial terms of OpenFace 2.0 and Gaze360, and the eye-tracking data under CC BY 4.0.

## Citation

If you use this code, please cite the manuscript above and the two datasets (Liaqat et al., ASD-FEAT, doi:10.5281/zenodo.22261227; Cilia et al., 2022, doi:10.6084/m9.figshare.20113592).
