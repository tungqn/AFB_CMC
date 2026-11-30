"""Run all AFB-Net v2 experiments on one dataset.

    python scripts/run_experiments.py --dataset cilia   --cache data/cilia_windows.pkl
    python scripts/run_experiments.py --dataset asdfeat --cache data/asdfeat_windows.pkl

The cache (window descriptors per recording) is produced by scripts/extract_*.py.
Outputs go to results/<dataset>/: per-fold metrics, out-of-fold predictions, summary CSV.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb.evaluate import paired_auc_test, run_cv, summarise  # noqa: E402
from afb.model import Config  # noqa: E402

ALL = ("raw", "delta", "mse")


def configs(modalities, has_strata=False):
    c = []
    # ---- main model and fusion / modality study
    c.append(Config(name="AFB-Net v2 (fusion)"))
    for m in modalities:
        c.append(Config(name=f"AFB-Net v2 ({m})", modalities=(m,)))
    # ---- ablation
    c.append(Config(name="Abl: Raw", families=("raw",), anomaly=False))
    c.append(Config(name="Abl: Raw+Delta", families=("raw", "delta"), anomaly=False))
    c.append(Config(name="Abl: Raw+Delta+MSE", families=ALL, anomaly=False))
    c.append(Config(name="Abl: Anomaly only", families=ALL, descriptors=False))
    c.append(Config(name="Abl: Full w/o cross-fitting", crossfit=False))
    if has_strata:
        c.append(Config(name="Abl: Full w/o age-normed reference", stratified_norm=False))
    return c


BASELINES = {
    "Baseline: Random Forest": lambda: RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=0),
    "Baseline: SVM-RBF": lambda: make_pipeline(StandardScaler(), SVC(
        C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=0)),
    "Baseline: MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=0)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--only", default=None, help="comma-separated subset of model names")
    args = ap.parse_args()

    D = pickle.load(open(args.cache, "rb"))
    W, y, groups, units, colmeta = D["W"], np.asarray(D["y"]), np.asarray(D["groups"]), \
        np.asarray(D["units"]), D["colmeta"]
    modalities = sorted(set(c[1] for c in colmeta))
    out = os.path.join(args.out, args.dataset)
    os.makedirs(out, exist_ok=True)
    print(f"{len(W)} recordings, {len(set(groups))} subjects, {len(set(units))} units, "
          f"pos rate {y.mean():.3f}, modalities {modalities}", flush=True)

    strata = D.get("strata")
    covars = D.get("covars")
    jobs = [(c.name, c, None, covars) for c in configs(modalities, strata is not None)]
    for name, fac in BASELINES.items():
        jobs.append((name, Config(name=name, families=ALL, anomaly=False), fac, covars))
    # reference models on non-behavioural or expert-coded inputs (logistic regression)
    if covars is not None:
        jobs.append(("Ref: age + sex only", Config(name="Ref: age + sex only", descriptors=False,
                                                   anomaly=False, covariates=True), None, covars))
    for rname, M in (D.get("ref_features") or {}).items():
        jobs.append((rname, Config(name=rname, descriptors=False, anomaly=False, covariates=True),
                     None, M))
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]

    summary, oofs = [], {}
    for name, cfg, fac, cov in jobs:
        t = time.time()
        fold_df, oof_df = run_cv(W, y, groups, units, colmeta, cfg, n_splits=args.splits,
                                 n_repeats=args.repeats, clf_factory=fac, log=lambda *a: None,
                                 strata=strata, covars=cov)
        safe = name.replace(" ", "_").replace(":", "").replace("/", "-").replace("(", "").replace(")", "")
        fold_df.to_csv(os.path.join(out, f"folds_{safe}.csv"), index=False)
        oof_df.to_csv(os.path.join(out, f"oof_{safe}.csv"), index=False)
        row = summarise(fold_df, oof_df, name)
        summary.append(row)
        oofs[name] = oof_df
        print(f"{name:36s} AUC {row['AUC']:.3f}±{row['AUC_sd']:.3f}  BalAcc {row['BalAcc']:.3f}  "
              f"Sens {row['Sens']:.3f} Spec {row['Spec']:.3f}  pooledAUC {row['pooledAUC']:.3f} "
              f"[{row['pooledAUC_lo']:.3f},{row['pooledAUC_hi']:.3f}]  ({time.time()-t:.0f}s)", flush=True)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(out, "summary.csv"), index=False)

    ref = "AFB-Net v2 (fusion)"
    tests = []
    if ref in oofs:
        for name, o in oofs.items():
            if name == ref:
                continue
            d, lo, hi, p = paired_auc_test(oofs[ref], o)
            tests.append(dict(comparison=f"{ref} vs {name}", dAUC=d, lo=lo, hi=hi, p=p))
        pd.DataFrame(tests).to_csv(os.path.join(out, "paired_tests.csv"), index=False)
    json.dump(dict(n_recordings=len(W), n_subjects=int(len(set(groups))), n_units=int(len(set(units))),
                   splits=args.splits, repeats=args.repeats), open(os.path.join(out, "run_info.json"), "w"))


if __name__ == "__main__":
    main()
