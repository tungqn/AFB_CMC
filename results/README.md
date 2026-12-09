# Result files behind the manuscript

Every number in the manuscript and supplementary material comes from a file below. All files are
written by the scripts named in the top-level README; none is edited by hand.

| Manuscript item | File(s) |
|---|---|
| Table 3 (participants), Table 4 (ASD-FEAT flow) | `tables/table3_eyetracking.csv`, `tables/table4_asdfeat_flow.csv`, `reviewer/*_participants.csv`, `reviewer/asdfeat_flow.csv` |
| Tables 5–7, S1 (all metrics) | `tables/table5_eyetracking.csv`, `tables/table6_taskA.csv`, `tables/table7_taskB.csv`; per model: `cilia/`, `asdfeat_taskA/`, `asdfeat_taskB/` (`summary.csv`, `folds_*.csv`, out-of-fold predictions, `paired_tests.csv`) |
| Task A child-level CIs | `reviewer/asdfeat_taskA_cluster_ci.csv`, `reviewer/asdfeat_taskA_cluster_paired.csv` |
| Section 4.1, sex and age references, boys only | `reviewer/cilia_summary.csv`, `reviewer/cilia_boys_summary.csv`, `reviewer/cilia_boys_paired.csv`, `reviewer/cilia_paired.csv` |
| Section 4.1, tracking loss removed from inputs | `reviewer/cilia_tracked_summary.csv`, `tables/table8b_tracked_only.csv` |
| Table 8 (primary comparisons) | `reviewer/primary_comparisons.csv`, `reviewer/primary_fold_auc.csv`, `tables/table8_primary.csv` |
| Section 4.5, significance at 0.01 and 0.005 | `reviewer/primary_comparisons_alpha.csv` (`scripts/significance_levels.py`) |
| Section 4.5, operating point (specificity 0.80) | `reviewer/fixed_spec80.csv`, `reviewer/fixedspec_*.csv`, `tables/fixed_specificity.csv` |
| Section 4.5, PR-AUC, Brier score, calibration | `reviewer/calibration.csv`, `tables/calibration.csv` |
| Section 4.5, permutation tests | `reviewer/permutation.csv`, `reviewer/perm_null_*.npy`, `tables/permutation.csv` |
| Section 4.2, one visit per child | `reviewer/asdfeat_taskA_one_visit_per_child.csv` |
| Table 9 (ASD-FEAT protocol reproduction) | `reviewer/asdfeat_protocol_reproduction.csv`, `tables/table9_protocol.csv` |
| Supplementary S2, Table S2 (coefficients, deviating windows) | `reviewer/explain_cilia.csv`, `reviewer/explain_asdfeat_taskA.csv`, `reviewer/deviation_cilia.csv`, `tables/table10_coefficients.csv` |
| Supplementary S3 (social-gaze channel) | `asdfeat_taskA_social/`, `asdfeat_taskB_social/` |
| Figure 3 | read from `tables/table5_eyetracking.csv`, `tables/table6_taskA.csv`, `tables/table7_taskB.csv` |

The extracted feature caches (`data/*.pkl`) are not included because they are derived from the
datasets, which are not redistributed; `scripts/extract_*.py` rebuilds them from the public downloads.
