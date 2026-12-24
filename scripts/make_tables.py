"""Regenerate every manuscript table from the saved result files (nothing is typed by hand).

File names follow the table numbers of the manuscript.

    python scripts/make_tables.py        # writes results/tables/table_*.csv and results/tables/tables.md

Each table's source files are listed in its caption line in tables.md.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

OUT = "results/tables"
RV = "results/additional"


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}".replace("-", "−")


def ci(a, lo, hi):
    return f"{f3(a)} [{f3(lo)}, {f3(hi)}]"


def pval(p, digits=3):
    return "< 0.001" if p < 0.001 else f"{p:.{digits}f}"


def pm(m, s):
    return f"{f3(m)} ± {f3(s)}"


# --------------------------------------------------------------------------- Table 3 (eye-tracking part)
def table3_cilia():
    D = pickle.load(open("data/cilia_windows_v2.pkl", "rb"))
    cov = np.asarray(D["covars"], float)
    rec = pd.DataFrame(dict(rec_id=D["rec_ids"], child=D["groups"], y=D["y"], age=cov[:, 0], boy=cov[:, 1],
                            n_win=[len(w) for w in D["W"]]))
    rec["analysed_min"] = ((rec.n_win - 1) * 2 + 4) / 60          # 4-s windows, 2-s stride
    q = pd.read_csv("data/cilia_quality.csv").set_index("rec_id")
    rec = rec.join(q[["lost_frac", "fs_native"]], on="rec_id")
    ch = rec.groupby("child").agg(y=("y", "max"), age=("age", "first"), boy=("boy", "first"),
                                  experiments=("rec_id", "size"), analysed_min=("analysed_min", "sum"),
                                  lost=("lost_frac", "mean"), fs=("fs_native", "median"))
    rows = []
    for lab, g in ((1, "ASD"), (0, "TD")):
        c = ch[ch.y == lab]
        rows.append({"Group": g, "Children": len(c), "Boys": f"{int(c.boy.sum())} ({c.boy.mean():.0%})",
                     "Age (years)": f"{c.age.mean():.1f} ± {c.age.std():.1f} ({c.age.min():.1f}–{c.age.max():.1f})",
                     "Experiments per child": f"{c.experiments.mean():.1f} ± {c.experiments.std():.1f}",
                     "60 Hz children": int((c.fs > 55).sum()),
                     "Tracking loss": f"{c.lost.mean():.1%} ± {c.lost.std():.1%}",
                     "Analysed duration (min)": f"{c.analysed_min.mean():.1f} ± {c.analysed_min.std():.1f}"})
    return pd.DataFrame(rows), "data/cilia_windows_v2.pkl, data/cilia_quality.csv"


# --------------------------------------------------------------------------- Tables 5-7
LABELS = {"Abl: Raw": "Ablation: Raw", "Abl: Raw+Delta": "Ablation: Raw + Delta",
          "Abl: Raw+Delta+MSE": "Ablation: Raw + Delta + MSE (descriptor branch)",
          "Abl: Anomaly only": "Ablation: deviation scores only",
          "Abl: Full w/o cross-fitting": "Ablation: without cross-fitting",
          "Abl: Full w/o age-normed reference": "Ablation: one normative model for all ages",
          "Baseline: Random Forest": "Random forest", "Baseline: SVM-RBF": "SVM-RBF",
          "Baseline: MLP (class-balanced)": "MLP (balanced)", "Ref: sex only": "Reference: sex only",
          "Ref: age only": "Reference: age only", "Ref: age + sex only": "Reference: age + sex",
          "Ref: data quality only": "Reference: data quality only",
          "Ref: experiment identity (confound check)": "Reference: experiment identity",
          "Ref: tracking quality only": "Reference: tracking quality",
          "Ref: expert-coded behaviours (G)": "Reference: expert-coded behaviours",
          "AFB (fusion) w/o lost channel": "AFB (fusion) without the tracking-lost channel"}


def results_table(parts, cluster=None):
    S = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    S = S[~S.Model.isin(["Baseline: MLP"])]                 # unbalanced MLP replaced by the balanced one
    S = S.drop_duplicates("Model", keep="last")
    if cluster is not None:                                  # Task A: children, not child-visits, resampled
        C = pd.read_csv(cluster).set_index("Model")
        for i, m in S.Model.items():
            if m in C.index:
                S.loc[i, ["pooledAUC_lo", "pooledAUC_hi"]] = C.loc[m, ["child_boot_lo", "child_boot_hi"]].values
    T = pd.DataFrame({"Model": [LABELS.get(m, m) for m in S.Model],
                      "AUC": [pm(a, b) for a, b in zip(S.AUC, S.AUC_sd)],
                      "Bal. acc.": [pm(a, b) for a, b in zip(S.BalAcc, S.BalAcc_sd)],
                      "Sens.": [pm(a, b) for a, b in zip(S.Sens, S.Sens_sd)],
                      "Spec.": [pm(a, b) for a, b in zip(S.Spec, S.Spec_sd)],
                      "MCC": [pm(a, b) for a, b in zip(S.MCC, S.MCC_sd)],
                      "Pooled AUC [95% CI]": [ci(a, b, c) for a, b, c in
                                              zip(S.pooledAUC, S.pooledAUC_lo, S.pooledAUC_hi)]})
    return T, ", ".join(parts + ([cluster] if cluster else []))


# --------------------------------------------------------------------------- Table 9 and tracked-only table
def table8():
    R = pd.read_csv(f"{RV}/primary_comparisons.csv")
    R = R[R.kind == "primary"]
    name = {"cilia": "Eye-tracking", "asdfeat_taskA": "Task A", "asdfeat_taskB": "Task B"}
    short = {"Age + sex (logistic regression)": "age + sex", "Descriptor branch (Raw+Delta+MSE)": "descriptor branch",
             "Sex rule (boys scored 1)": "sex rule", "Data quality only": "data quality",
             "Expert-coded behaviours": "expert codes"}
    T = pd.DataFrame({"Dataset": [name[d] for d in R.dataset],
                      "Comparison": [f"AFB vs {short[b]}" for b in R.model_b],
                      "Fold-averaged AUC": [f"{f3(a)} vs {f3(b)}" for a, b in zip(R.AUC_a, R.AUC_b)],
                      "ΔAUC [95% CI]": [("+" if d > 0 else "") + ci(d, l, h) for d, l, h in zip(R.dAUC, R.lo, R.hi)],
                      "P": [pval(p) for p in R.P], "Holm P": [pval(p, 4 if 0.0485 < p < 0.0515 else 3) for p in R.P_holm]})
    return T, f"{RV}/primary_comparisons.csv"


def table_tracked():
    F = pd.read_csv(f"{RV}/primary_fold_auc.csv")
    keep = ["AFB (fusion)", "AFB (fusion), tracked samples only", "AFB (events), tracked samples only",
            "AFB (gaze), tracked samples only", "Raw statistics, tracked samples only",
            "Descriptor branch, tracked samples only", "Data quality only", "Sex rule (boys scored 1)",
            "AFB (fusion), boys", "AFB (fusion), boys, tracked samples only",
            "Raw statistics, boys, tracked samples only", "Data quality only, boys"]
    F = F[F.dataset.isin(["cilia", "cilia_boys"])].set_index("model").loc[keep].reset_index()
    T = pd.DataFrame({"Model": F.model, "Children": F.n_children,
                      "Fold-averaged AUC [95% CI]": [ci(a, b, c) for a, b, c in zip(F.fold_AUC, F.lo, F.hi)],
                      "Pooled AUC": [f3(a) for a in F.pooled_AUC]})
    return T, f"{RV}/primary_fold_auc.csv"


def table_leakage():
    T, d = pd.read_csv("results/leakage/leakage_table.csv"), "results/leakage/leakage_table.csv"
    unit = {"recording": "Recording", "window": "4-s window"}
    return pd.DataFrame({"Scored unit": [unit[s] for s in T.scored], "Folds split by": T.split,
                         "Classifier": T.model.str.capitalize(), "AUC [95% CI]": [ci(a, b, c) for a, b, c in zip(T.AUC, T.lo, T.hi)],
                         "Accuracy": [f3(a) for a in T.Acc],
                         "Permuted labels: AUC, mean [2.5th, 97.5th percentile]":
                             [ci(a, b, c) for a, b, c in zip(T.null_mean, T.null_lo, T.null_hi)]}), d


def table9():
    P = pd.read_csv(f"{RV}/asdfeat_protocol_reproduction.csv")
    T = pd.DataFrame({"Step": P.step, "AUC (mean ± SD over repeats)": [pm(a, b) for a, b in zip(P.AUC, P.AUC_sd_over_repeats)],
                      "Units": P.n_units, "ASD units": P.n_pos})
    return T, f"{RV}/asdfeat_protocol_reproduction.csv"


def table10():
    E = pd.read_csv(f"{RV}/explain_cilia.csv").head(10)
    T = pd.DataFrame({"Feature": E.feature, "Mean coefficient": [pm(a, b) for a, b in zip(E.coef_mean, E.coef_sd)],
                      "Top-10 share": [f"{a:.2f}" for a in E.top10_share],
                      "Sign consistency": [f"{a:.2f}" for a in E.sign_consistency]})
    return T, f"{RV}/explain_cilia.csv"


def to_md(T):
    cols = [str(c) for c in T.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in T.itertuples(index=False)]
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    tabs = {
        "table3_eyetracking": table3_cilia(),
        "table4_asdfeat_flow": (pd.read_csv(f"{RV}/asdfeat_flow.csv"), f"{RV}/asdfeat_flow.csv"),
        "table5_eyetracking": results_table(["results/cilia/summary.csv", f"{RV}/cilia_summary.csv",
                                             "results/cilia_refs/summary.csv", "results/deep/summary.csv"]),
        "table6_leakage": table_leakage(),
        "table7_taskA": results_table(["results/asdfeat_taskA/summary.csv", f"{RV}/asdfeat_taskA_summary.csv"],
                                      cluster=f"{RV}/asdfeat_taskA_cluster_ci.csv"),
        "table8_taskB": results_table(["results/asdfeat_taskB/summary.csv", f"{RV}/asdfeat_taskB_summary.csv"]),
        "table9_primary": table8(),
        "tracked_only": table_tracked(),
        "table10_protocol": table9(),
        "tableS2_coefficients": table10(),
        "fixed_specificity": (pd.read_csv(f"{RV}/fixed_spec80.csv").round(3), f"{RV}/fixed_spec80.csv"),
        "calibration": (pd.read_csv(f"{RV}/calibration.csv").round(3), f"{RV}/calibration.csv"),
        "permutation": (pd.read_csv(f"{RV}/permutation.csv").round(4), f"{RV}/permutation.csv"),
    }
    md = []
    for k, (T, src) in tabs.items():
        T.to_csv(os.path.join(OUT, f"{k}.csv"), index=False)
        md += [f"## {k}", f"Source: {src}", "", to_md(T), ""]
    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
