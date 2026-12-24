# Result files behind the manuscript

Every number in the manuscript and supplementary material comes from a file below. All files are
written by the scripts named in the top-level README; none is edited by hand.

| Manuscript item | File(s) |
|---|---|
| Table 3 (participants), Table 4 (ASD-FEAT flow) | `tables/table3_eyetracking.csv`, `tables/table4_asdfeat_flow.csv`, `additional/*_participants.csv`, `additional/asdfeat_flow.csv` |
| Tables 5, 7, 8, S1 (all metrics) | `tables/table5_eyetracking.csv`, `tables/table7_taskA.csv`, `tables/table8_taskB.csv`; per model: `cilia/`, `asdfeat_taskA/`, `asdfeat_taskB/` (`summary.csv`, `folds_*.csv`, out-of-fold predictions, `paired_tests.csv`) |
| Table 5, 1D-CNN and GRU | `deep/summary.csv`, `deep/comparison.csv`, `deep/oof_*.csv`, `deep/folds_*.csv` |
| Table 6 (splitting unit) | `leakage/leakage_table.csv`, `leakage/leakage_diff.csv`; per unit `leakage/leakage_oof.csv.gz`, per permutation `leakage/leakage_perm.csv` |
| Task A child-level CIs | `additional/asdfeat_taskA_cluster_ci.csv`, `additional/asdfeat_taskA_cluster_paired.csv` |
| Section 4.1, sex and age references, boys only | `additional/cilia_summary.csv`, `additional/cilia_boys_summary.csv`, `additional/cilia_boys_paired.csv`, `additional/cilia_paired.csv` |
| Section 4.1, tracking loss removed from inputs | `additional/cilia_tracked_summary.csv`, `tables/tracked_only.csv` |
| Table 9 (primary comparisons) | `additional/primary_comparisons.csv`, `additional/primary_fold_auc.csv`, `tables/table9_primary.csv` |
| Section 4.6, operating point (specificity 0.80) | `additional/fixed_spec80.csv`, `additional/fixedspec_*.csv`, `tables/fixed_specificity.csv` |
| Section 4.6, PR-AUC, Brier score, calibration | `additional/calibration.csv`, `tables/calibration.csv` |
| Section 4.6, permutation tests | `additional/permutation.csv`, `additional/perm_null_*.npy`, `tables/permutation.csv` |
| Section 4.3, one visit per child | `additional/asdfeat_taskA_one_visit_per_child.csv` |
| Table 10 (ASD-FEAT protocol reproduction) | `additional/asdfeat_protocol_reproduction.csv`, `tables/table10_protocol.csv` |
| Supplementary S2, Table S2 (coefficients, deviating windows) | `additional/explain_cilia.csv`, `additional/explain_asdfeat_taskA.csv`, `additional/deviation_cilia.csv`, `tables/tableS2_coefficients.csv` |
| Supplementary S3 (social-gaze channel) | `asdfeat_taskA_social/`, `asdfeat_taskB_social/` |
| Figure 3 | read from `tables/table5_eyetracking.csv`, `tables/table7_taskA.csv`, `tables/table8_taskB.csv` |

The extracted feature caches (`data/*.pkl`) are not included because they are derived from the
datasets, which are not redistributed; `scripts/extract_*.py` rebuilds them from the public downloads.
