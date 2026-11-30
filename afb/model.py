"""AFB-Net v2: normative (TD-referenced) anomaly modelling of behavioural time series.

Pipeline for one train/test split
---------------------------------
1. Window descriptors (features.py) are pre-computed per recording.
2. Descriptor branch: each recording is summarised by the mean and std of its
   window descriptors (column subset chosen by the ablation config).
3. Anomaly branch (per modality): on *training non-ASD windows only* we fit
   StandardScaler -> PCA (retaining `var` of variance). Every window gets
       SPE  = squared reconstruction error (Q statistic)
       T2   = Hotelling T^2 in the PCA subspace
   Recording-level anomaly profile = mean and 90th percentile of log(SPE), log(T2)
   and the fraction of windows exceeding the 95th percentile of the reference
   distribution.  **Cross-fitting**: scores for training recordings come from
   normative models fit on the other inner folds (subject-disjoint), so the
   classifier never sees in-sample (optimistically small) errors for training
   non-ASD recordings. Test recordings are scored with the model fit on all
   training non-ASD windows.
4. Classifier: L2 logistic regression, class-balanced, C chosen by inner
   subject-grouped CV (LogisticRegressionCV, ROC-AUC).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Config:
    families: tuple = ("raw", "delta", "mse")   # descriptor families used
    modalities: tuple | None = None             # None = all
    descriptors: bool = True                    # use descriptor branch
    anomaly: bool = True                        # use anomaly branch
    pca_var: float = 0.90
    stratified_norm: bool = True                # age-specific normative models when strata given
    covariates: bool = False                    # append covariates (e.g. age, sex)
    crossfit: bool = True                       # cross-fitted anomaly scores for training data
    inner_folds: int = 4
    Cs: tuple = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
    seed: int = 0
    name: str = "AFB-Net v2"


def _col_mask(colmeta, cfg: Config, modality=None):
    fam = np.array([c[0] for c in colmeta])
    mod = np.array([c[1] for c in colmeta])
    m = np.isin(fam, cfg.families)
    if modality is not None:
        m &= mod == modality
    elif cfg.modalities is not None:
        m &= np.isin(mod, cfg.modalities)
    return m


def descriptor_summary(W_list, mask):
    out = []
    for W in W_list:
        w = W[:, mask]
        out.append(np.concatenate([np.nanmean(w, 0), np.nanstd(w, 0)]))
    return np.asarray(out)


class NormativePCA:
    def __init__(self, var=0.9):
        self.var = var

    def fit(self, Wref):
        Wref = Wref[np.isfinite(Wref).all(1)]
        self.sc = StandardScaler().fit(Wref)
        Z = self.sc.transform(Wref)
        self.pca = PCA(n_components=self.var, svd_solver="full").fit(Z)
        spe, t2 = self._scores(Wref)
        self.thr_spe = np.quantile(spe, 0.95)
        self.thr_t2 = np.quantile(t2, 0.95)
        return self

    def _scores(self, W):
        Z = np.nan_to_num(self.sc.transform(W))
        P = self.pca.transform(Z)
        R = Z - self.pca.inverse_transform(P)
        spe = (R ** 2).sum(1)
        t2 = (P ** 2 / self.pca.explained_variance_).sum(1)
        return spe, t2

    def profile(self, W):
        spe, t2 = self._scores(W)
        ls, lt = np.log1p(spe), np.log1p(t2)
        return np.array([ls.mean(), np.quantile(ls, 0.9), lt.mean(), np.quantile(lt, 0.9),
                         (spe > self.thr_spe).mean(), (t2 > self.thr_t2).mean()])


def anomaly_features(W_list, y, groups, train_idx, test_idx, colmeta, cfg: Config, strata=None):
    """Return (F_train, F_test) anomaly profiles with cross-fitting on the training set.

    If `strata` is given and cfg.stratified_norm is True, a separate normative model is
    fitted for each stratum (e.g. visit age) and each recording is scored against the
    model of its own stratum (age-normed anomaly scores)."""
    mods = sorted(set(c[1] for c in colmeta))
    if cfg.modalities is not None:
        mods = [m for m in mods if m in cfg.modalities]
    use_strata = strata is not None and cfg.stratified_norm
    st = np.asarray(strata) if use_strata else np.zeros(len(y), dtype=int)
    F_tr = np.zeros((len(train_idx), 6 * len(mods)))
    F_te = np.zeros((len(test_idx), 6 * len(mods)))
    inner = StratifiedGroupKFold(n_splits=cfg.inner_folds, shuffle=True, random_state=cfg.seed)
    inner_splits = list(inner.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx]))
    for k, mod in enumerate(mods):
        mask = _col_mask(colmeta, cfg, modality=mod)
        sl = slice(6 * k, 6 * k + 6)

        def fit_models(idx):
            models = {}
            for s_ in np.unique(st):
                ref = [W_list[i][:, mask] for i in idx if y[i] == 0 and st[i] == s_]
                models[s_] = NormativePCA(cfg.pca_var).fit(np.vstack(ref))
            return models

        full = fit_models(train_idx)
        if cfg.crossfit:
            # cross-fitted scores for training recordings
            for a, b in inner_splits:
                inner_m = fit_models(train_idx[a])
                for j in b:
                    i = train_idx[j]
                    F_tr[j, sl] = inner_m[st[i]].profile(W_list[i][:, mask])
        else:
            # naive (original AFB) scoring: training TD windows are scored in-sample
            for j, i in enumerate(train_idx):
                F_tr[j, sl] = full[st[i]].profile(W_list[i][:, mask])
        for j, i in enumerate(test_idx):
            F_te[j, sl] = full[st[i]].profile(W_list[i][:, mask])
    return F_tr, F_te


def build_features(W_list, y, groups, train_idx, test_idx, colmeta, cfg: Config,
                   strata=None, covars=None):
    parts_tr, parts_te = [], []
    if cfg.descriptors:
        mask = _col_mask(colmeta, cfg)
        D = descriptor_summary(W_list, mask)
        parts_tr.append(D[train_idx])
        parts_te.append(D[test_idx])
    if cfg.anomaly:
        a_tr, a_te = anomaly_features(W_list, y, groups, train_idx, test_idx, colmeta, cfg, strata)
        parts_tr.append(a_tr)
        parts_te.append(a_te)
    if cfg.covariates and covars is not None:
        C = np.asarray(covars, dtype=float)
        parts_tr.append(C[train_idx])
        parts_te.append(C[test_idx])
    Xtr = np.nan_to_num(np.hstack(parts_tr))
    Xte = np.nan_to_num(np.hstack(parts_te))
    return Xtr, Xte


def fit_predict(Xtr, ytr, gtr, Xte, cfg: Config, clf=None):
    if clf is None:
        inner = StratifiedGroupKFold(n_splits=cfg.inner_folds, shuffle=True, random_state=cfg.seed)
        cv = list(inner.split(Xtr, ytr, gtr))
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=list(cfg.Cs), cv=cv, scoring="roc_auc", class_weight="balanced",
            max_iter=5000))
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]
