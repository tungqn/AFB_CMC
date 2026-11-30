"""Subject-disjoint repeated cross-validation and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, accuracy_score, matthews_corrcoef)
from sklearn.model_selection import StratifiedGroupKFold

from .model import Config, build_features, fit_predict


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    sens = recall_score(y, yhat, zero_division=0)
    spec = recall_score(1 - y, 1 - yhat, zero_division=0)
    return dict(
        AUC=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        BalAcc=balanced_accuracy_score(y, yhat),   # == (Sens+Spec)/2 by definition
        Sens=sens, Spec=spec,
        Prec=precision_score(y, yhat, zero_division=0),
        F1=f1_score(y, yhat, zero_division=0),
        Acc=accuracy_score(y, yhat),
        MCC=matthews_corrcoef(y, yhat),
    )


def aggregate_units(unit_ids, y, p):
    """Average recording probabilities within an evaluation unit (subject or subject-visit)."""
    df = pd.DataFrame(dict(u=unit_ids, y=y, p=p)).groupby("u").agg(y=("y", "max"), p=("p", "mean"))
    return df.y.values.astype(int), df.p.values, df.index.values


def run_cv(W_list, y, groups, units, colmeta, cfg: Config, n_splits=5, n_repeats=5,
           clf_factory=None, feature_fn=None, log=print, strata=None, covars=None):
    """Return (fold_metrics DataFrame, oof DataFrame with per-unit probabilities per repeat)."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    units = np.asarray(units)
    fold_rows, oof_rows = [], []
    for r in range(n_repeats):
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1000 + r)
        for f, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
            if not cfg.descriptors and not cfg.anomaly:     # covariate-only model
                C = np.asarray(covars, dtype=float)
                Xtr, Xte = C[tr], C[te]
            elif feature_fn is not None:
                Xtr, Xte = feature_fn(tr, te)
            else:
                Xtr, Xte = build_features(W_list, y, groups, tr, te, colmeta, cfg, strata, covars)
            clf = clf_factory() if clf_factory else None
            p = fit_predict(Xtr, y[tr], groups[tr], Xte, cfg, clf=clf)
            yu, pu, uid = aggregate_units(units[te], y[te], p)
            m = metrics(yu, pu)
            m.update(repeat=r, fold=f, n_test=len(yu), n_pos=int(yu.sum()))
            fold_rows.append(m)
            oof_rows += [dict(repeat=r, unit=u, y=a, p=b) for u, a, b in zip(uid, yu, pu)]
        log(f"  [{cfg.name}] repeat {r} done")
    return pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)


def summarise(fold_df, oof_df, name, n_boot=2000, seed=0):
    """Mean +- SD across folds, plus pooled out-of-fold AUC (averaged over repeats)
    with a subject-level bootstrap 95% CI."""
    keys = ["AUC", "BalAcc", "Sens", "Spec", "Prec", "F1", "MCC", "Acc"]
    row = {"Model": name}
    for k in keys:
        row[k] = fold_df[k].mean()
        row[k + "_sd"] = fold_df[k].std()
    # pooled OOF: average each unit's probability over repeats, then AUC
    pooled = oof_df.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    yv, pv = pooled.y.values, pooled.p.values
    row["pooledAUC"] = roc_auc_score(yv, pv)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(yv), len(yv))
        if len(np.unique(yv[i])) == 2:
            bs.append(roc_auc_score(yv[i], pv[i]))
    row["pooledAUC_lo"], row["pooledAUC_hi"] = np.quantile(bs, [0.025, 0.975])
    pm = metrics(yv, pv)
    for k in ["BalAcc", "Sens", "Spec", "F1", "MCC"]:
        row["pooled" + k] = pm[k]
    row["n_units"] = len(yv)
    row["n_pos"] = int(yv.sum())
    return row


def paired_auc_test(oof_a, oof_b, n_boot=2000, seed=0):
    """Paired bootstrap over units for the difference in pooled AUC (A - B)."""
    a = oof_a.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    b = oof_b.groupby("unit").agg(p=("p", "mean"))
    d = a.join(b, rsuffix="_b")
    yv, pa, pb = d.y.values, d.p.values, d.p_b.values
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(yv), len(yv))
        if len(np.unique(yv[i])) == 2:
            diffs.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    diffs = np.asarray(diffs)
    p_two = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return obs, np.quantile(diffs, 0.025), np.quantile(diffs, 0.975), min(p_two, 1.0)
