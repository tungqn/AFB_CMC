"""Additional evaluation tools added in response to peer review.

* run_cv_fixed_spec : repeated subject-grouped CV that, in every outer fold, also
  chooses an operating threshold on *training data only* (inner cross-validated
  predictions, threshold = the value that gives 80% specificity on training non-ASD
  units) and applies it to the held-out fold.
* cluster bootstrap over children for pooled AUC and paired AUC differences, used
  when one child contributes several evaluation units (ASD-FEAT Task A).
* PR-AUC, Brier score and calibration intercept/slope of pooled OOF probabilities.
* BalancedMLP: an MLP trained on a class-balanced (random oversampled) training set,
  so that every baseline uses equal class weighting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .evaluate import aggregate_units, metrics
from .model import Config, build_features, fit_predict


class BalancedMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=(64,), alpha=1e-2, seed=0):
        self.hidden, self.alpha, self.seed = hidden, alpha, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y)
        idx = [np.where(y == c)[0] for c in (0, 1)]
        n = max(len(i) for i in idx)
        sel = np.concatenate([rng.choice(i, n, replace=len(i) < n) for i in idx])
        self.sc_ = StandardScaler().fit(X)
        self.m_ = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha, early_stopping=True,
                                max_iter=500, random_state=self.seed).fit(self.sc_.transform(X[sel]), y[sel])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(self.sc_.transform(X))


def _features(W, y, groups, tr, te, colmeta, cfg, strata, covars):
    if not cfg.descriptors and not cfg.anomaly:
        C = np.asarray(covars, dtype=float)
        return C[tr], C[te]
    return build_features(W, y, groups, tr, te, colmeta, cfg, strata, covars)


def run_cv_fixed_spec(W, y, groups, units, colmeta, cfg: Config, n_splits=5, n_repeats=5,
                      target_spec=0.80, strata=None, covars=None, clf_factory=None):
    """Like evaluate.run_cv but with a training-fold threshold for a fixed specificity.
    Returns a DataFrame of per-fold Sens/Spec at that threshold plus fold AUC, and OOF rows."""
    y, groups, units = np.asarray(y), np.asarray(groups), np.asarray(units)
    rows, oof = [], []
    for r in range(n_repeats):
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1000 + r)
        for f, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
            # inner CV on the training part only -> threshold
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2000 + r)
            pin = np.full(len(tr), np.nan)
            for a, b in inner.split(np.zeros(len(tr)), y[tr], groups[tr]):
                Xa, Xb = _features(W, y, groups, tr[a], tr[b], colmeta, cfg, strata, covars)
                pin[b] = fit_predict(Xa, y[tr[a]], groups[tr[a]], Xb, cfg,
                                     clf=clf_factory() if clf_factory else None)
            yi, pi, _ = aggregate_units(units[tr], y[tr], pin)
            thr = np.quantile(pi[yi == 0], target_spec)
            Xtr, Xte = _features(W, y, groups, tr, te, colmeta, cfg, strata, covars)
            p = fit_predict(Xtr, y[tr], groups[tr], Xte, cfg, clf=clf_factory() if clf_factory else None)
            yu, pu, uid = aggregate_units(units[te], y[te], p)
            m = metrics(yu, pu, thr=thr)
            rows.append(dict(repeat=r, fold=f, thr=thr, AUC=m["AUC"], Sens=m["Sens"], Spec=m["Spec"],
                             BalAcc=m["BalAcc"]))
            oof += [dict(repeat=r, unit=u, y=a_, p=b_, thr=thr) for u, a_, b_ in zip(uid, yu, pu)]
    return pd.DataFrame(rows), pd.DataFrame(oof)


def pooled(oof):
    return oof.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))


def child_of(unit):
    """ASD-FEAT units are '<sub>_<visit>'; Cilia units are the child id itself."""
    unit = str(unit)
    return unit.rsplit("_", 1)[0] if "_" in unit else unit


def cluster_boot_auc(oof, n_boot=2000, seed=0):
    P = pooled(oof)
    P["child"] = [child_of(u) for u in P.index]
    kids = P.child.unique()
    by = {k: P[P.child == k] for k in kids}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        S = pd.concat([by[k] for k in rng.choice(kids, len(kids))])
        if S.y.nunique() == 2:
            bs.append(roc_auc_score(S.y, S.p))
    return roc_auc_score(P.y, P.p), *np.quantile(bs, [0.025, 0.975])


def cluster_paired(oof_a, oof_b, n_boot=2000, seed=0):
    A, B = pooled(oof_a), pooled(oof_b)
    P = A.join(B[["p"]], rsuffix="_b").dropna()
    P["child"] = [child_of(u) for u in P.index]
    kids = P.child.unique()
    by = {k: P[P.child == k] for k in kids}
    obs = roc_auc_score(P.y, P.p) - roc_auc_score(P.y, P.p_b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        S = pd.concat([by[k] for k in rng.choice(kids, len(kids))])
        if S.y.nunique() == 2:
            d.append(roc_auc_score(S.y, S.p) - roc_auc_score(S.y, S.p_b))
    d = np.asarray(d)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, np.quantile(d, 0.025), np.quantile(d, 0.975), p


def calibration(oof):
    P = pooled(oof)
    y, p = P.y.values, np.clip(P.p.values, 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    return dict(PR_AUC=average_precision_score(y, p), prevalence=y.mean(), Brier=brier_score_loss(y, p),
                cal_intercept=float(lr.intercept_[0]), cal_slope=float(lr.coef_[0, 0]))
