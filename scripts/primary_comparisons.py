"""Primary comparisons (manuscript Table 9) and fold-averaged AUCs, from saved out-of-fold files.

Why fold-averaged AUC: a reference model with only a few distinct scores (sex, age + sex) is
refitted in every fold with a different intercept. Pooling its probabilities across folds then
mixes these intercepts and lowers the pooled AUC (sex alone: pooled 0.558, within-fold 0.71).
Computing the AUC inside each test fold and averaging over the R x K folds removes that
artefact and treats every model the same way, so all primary comparisons use it.

Uncertainty: child-level cluster bootstrap. Children are resampled with replacement (with all
their visits); each child keeps its test fold, the AUC is recomputed in every fold with the
bootstrap weights and averaged over folds. Paired differences use the same resample for both
models. Two-sided P = 2 x min(share of differences <= 0, share >= 0).

Multiplicity: the P values of the ten primary comparisons are adjusted together with the Holm
step-down method; an adjusted P below 0.05 is called significant. All other comparisons are
exploratory and keep their uncorrected P values.

History: the analysis plan was not preregistered. A first version compared pooled AUCs; it was
replaced by the fold-averaged AUC after the pooling artefact described above had been observed.
The number of resamples was raised from 10,000 to 100,000 (same seed) because several P values
lie close to the significance limit.

Fold membership is not stored in the oof files; it is rebuilt exactly from the outer splitter
used by afb.evaluate.run_cv (StratifiedGroupKFold, shuffle, random_state = 1000 + repeat).
For ASD-FEAT only the labels and child ids are needed; if the feature caches are absent they
are read from results/additional/asdfeat_recordings_flow.csv, so the 5.6 GB download is optional.

    python scripts/primary_comparisons.py           # writes results/additional/primary_*.csv
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb.extra import child_of  # noqa: E402

OUT = "results/additional"
N_BOOT = 100_000
ALPHA = 0.05         # family-wise level, applied to Holm-adjusted P values


# --------------------------------------------------------------------------- folds
def _load(path):
    D = pickle.load(open(path, "rb"))
    return {k: np.asarray(D[k]) for k in ("y", "groups", "units")} | {"covars": D.get("covars")}


def _load_asdfeat(task):
    """Labels, children and units of an ASD-FEAT task, in the row order of the feature cache."""
    path = f"data/asdfeat_{task}.pkl"
    if os.path.exists(path):
        return _load(path)
    F = pd.read_csv(f"{OUT}/asdfeat_recordings_flow.csv")
    visits, target = {"taskA": ((18, 24, 36), "y_visit"), "taskB": ((12,), "y_36")}[task]
    F = F[F.analysed.astype(bool) & F.visit.isin(visits)]
    return dict(y=F[target].astype(int).values, groups=F["sub"].values.astype(str),
                units=(F["sub"] + "_" + F.visit.astype(str)).values.astype(str), covars=None)


def fold_map(D, keep=None, n_splits=5, n_repeats=10):
    """{(repeat, unit) -> fold} reproducing run_cv's outer splits."""
    y, g, u = D["y"], D["groups"], D["units"]
    if keep is not None:
        y, g, u = y[keep], g[keep], u[keep]
    m = {}
    for r in range(n_repeats):
        sp = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1000 + r)
        for f, (_, te) in enumerate(sp.split(np.zeros(len(y)), y, g)):
            for unit in np.unique(u[te]):
                m[(r, str(unit))] = f
    return m


# --------------------------------------------------------------------------- AUC machinery
class FoldAUC:
    """Pre-computes, for each (repeat, fold), the pos x neg comparison matrix so that the
    weighted AUC under any child-level bootstrap weight vector is w_pos' C w_neg / (sum sum)."""

    def __init__(self, oof: pd.DataFrame, folds: dict, kids: np.ndarray):
        o = oof.copy()
        o["unit"] = o.unit.astype(str)
        o["fold"] = [folds[(r, u)] for r, u in zip(o.repeat, o.unit)]
        kid_ix = {k: i for i, k in enumerate(kids)}
        o["kid"] = [kid_ix[child_of(u)] for u in o.unit]
        self.blocks = []
        for _, b in o.groupby(["repeat", "fold"]):
            pos, neg = b[b.y == 1], b[b.y == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            C = (pos.p.values[:, None] > neg.p.values[None, :]).astype(float)
            C += 0.5 * (pos.p.values[:, None] == neg.p.values[None, :])
            self.blocks.append((pos.kid.values, neg.kid.values, C))
        self.n_folds = len(self.blocks)

    def value(self, w=None):
        """Mean over folds of the (weighted) within-fold AUC; folds that lose a class under
        the resample are skipped."""
        a = []
        for kp, kn, C in self.blocks:
            wp = np.ones(len(kp)) if w is None else w[kp]
            wn = np.ones(len(kn)) if w is None else w[kn]
            den = wp.sum() * wn.sum()
            if den > 0:
                a.append(wp @ C @ wn / den)
        return float(np.mean(a))


    def values(self, Wb, chunk=10_000):
        """value(w) for every row w of Wb, vectorised."""
        out = []
        for s in range(0, len(Wb), chunk):
            W = Wb[s:s + chunk]
            tot, n = np.zeros(len(W)), np.zeros(len(W))
            for kp, kn, C in self.blocks:
                wp, wn = W[:, kp], W[:, kn]
                den = wp.sum(1) * wn.sum(1)
                ok = den > 0
                tot[ok] += ((wp @ C) * wn).sum(1)[ok] / den[ok]
                n += ok
            out.append(tot / n)
        return np.concatenate(out)


def holm(p):
    """Holm step-down adjusted P values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def pooled_auc(oof):
    from sklearn.metrics import roc_auc_score
    P = oof.assign(unit=oof.unit.astype(str)).groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    return roc_auc_score(P.y, P.p)


# --------------------------------------------------------------------------- models
def read(path):
    o = pd.read_csv(path)
    return o[["repeat", "unit", "y", "p"]]


def rule_oof(D, col, n_repeats, keep=None):
    """A covariate used directly as the score (no fitting), one row per unit and repeat."""
    cov = np.asarray(D["covars"], float)[:, col]
    u, y = D["units"], D["y"]
    if keep is not None:
        cov, u, y = cov[keep], u[keep], y[keep]
    df = pd.DataFrame(dict(unit=u.astype(str), y=y, p=cov)).groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    return pd.concat([df.reset_index().assign(repeat=r) for r in range(n_repeats)], ignore_index=True)


def main():
    C = _load("data/cilia_windows_v2.pkl")
    T = _load("data/cilia_windows_tracked.pkl")
    A = _load_asdfeat("taskA")
    B = _load_asdfeat("taskB")
    boys = np.asarray(C["covars"], float)[:, 1] == 1
    boys_t = np.asarray(T["covars"], float)[:, 1] == 1
    F = {"cilia": fold_map(C), "cilia_boys": fold_map(C, boys), "tracked": fold_map(T),
         "tracked_boys": fold_map(T, boys_t),
         "A": fold_map(A, n_repeats=5), "B": fold_map(B, n_repeats=5)}
    rv, rc = "results/additional", "results/cilia"
    # name -> (dataset, folds key, oof)
    M = {
        ("cilia", "AFB (fusion)"): ("cilia", read(f"{rc}/oof_AFB_fusion.csv")),
        ("cilia", "Descriptor branch (Raw+Delta+MSE)"): ("cilia", read(f"{rc}/oof_Abl_Raw+Delta+MSE.csv")),
        ("cilia", "Raw statistics only"): ("cilia", read(f"{rc}/oof_Abl_Raw.csv")),
        ("cilia", "Deviation scores only"): ("cilia", read(f"{rc}/oof_Abl_Anomaly_only.csv")),
        ("cilia", "Sex rule (boys scored 1)"): ("cilia", rule_oof(C, 1, 10)),
        ("cilia", "Age + sex (logistic regression)"): ("cilia", read("results/cilia_refs/oof_Ref_age_+_sex_only.csv")),
        ("cilia", "Age only"): ("cilia", read(f"{rv}/cilia_oof_Ref_age_only.csv")),
        ("cilia", "Data quality only"): ("cilia", read(f"{rv}/cilia_oof_Ref_data_quality_only.csv")),
        ("cilia", "AFB (fusion) + sex"): ("cilia", read(f"{rv}/cilia_oof_AFB_fusion_+_sex.csv")),
        ("cilia", "AFB (fusion) + data quality"): ("cilia", read(f"{rv}/cilia_oof_AFB_fusion_+_data_quality.csv")),
        ("cilia", "AFB (fusion), tracked samples only"): ("tracked", read(f"{rv}/cilia_tracked_oof_AFB_fusion.csv")),
        ("cilia", "AFB (events), tracked samples only"): ("tracked", read(f"{rv}/cilia_tracked_oof_AFB_events.csv")),
        ("cilia", "AFB (gaze), tracked samples only"): ("tracked", read(f"{rv}/cilia_tracked_oof_AFB_gaze.csv")),
        ("cilia", "Raw statistics, tracked samples only"): ("tracked", read(f"{rv}/cilia_tracked_oof_Abl_Raw.csv")),
        ("cilia", "Descriptor branch, tracked samples only"): ("tracked", read(f"{rv}/cilia_tracked_oof_Abl_Raw+Delta+MSE.csv")),
        ("cilia_boys", "AFB (fusion), boys"): ("cilia_boys", read(f"{rv}/cilia_boys_oof_AFB_fusion_boys.csv")),
        ("cilia_boys", "Raw statistics, boys"): ("cilia_boys", read(f"{rv}/cilia_boys_oof_Abl_Raw_boys.csv")),
        ("cilia_boys", "Age only, boys"): ("cilia_boys", read(f"{rv}/cilia_boys_oof_Ref_age_only_boys.csv")),
        ("cilia_boys", "Data quality only, boys"): ("cilia_boys", read(f"{rv}/cilia_boys_oof_Ref_data_quality_only_boys.csv")),
        ("cilia_boys", "AFB (fusion), boys, tracked samples only"): ("tracked_boys", read(f"{rv}/cilia_tracked_oof_AFB_fusion_boys.csv")),
        ("cilia_boys", "Raw statistics, boys, tracked samples only"): ("tracked_boys", read(f"{rv}/cilia_tracked_oof_Abl_Raw_boys.csv")),
    }
    for task, key in (("asdfeat_taskA", "A"), ("asdfeat_taskB", "B")):
        base = f"results/{task}"
        M[(task, "AFB (fusion)")] = (key, read(f"{base}/oof_AFB_fusion.csv"))
        M[(task, "AFB (gaze)")] = (key, read(f"{base}/oof_AFB_gaze.csv"))
        M[(task, "Descriptor branch (Raw+Delta+MSE)")] = (key, read(f"{base}/oof_Abl_Raw+Delta+MSE.csv"))
        M[(task, "Age + sex (logistic regression)")] = (key, read(f"{base}/oof_Ref_age_+_sex_only.csv"))
        M[(task, "Expert-coded behaviours")] = (key, read(f"{base}/oof_Ref_expert-coded_behaviours_G.csv"))
        M[(task, "Tracking quality only")] = (key, read(f"{rv}/{task}_oof_Ref_tracking_quality_only.csv"))

    # children per evaluation set (boys analyses use their own set)
    groups = {}
    for (ds, name), (fk, o) in M.items():
        groups.setdefault(ds, set()).update(child_of(u) for u in o.unit.astype(str))
    kids = {ds: np.array(sorted(s)) for ds, s in groups.items()}
    E = {k: FoldAUC(o, F[fk], kids[k[0]]) for k, (fk, o) in M.items()}

    # bootstrap weights: one shared set per evaluation set, so all comparisons are paired
    rng = np.random.default_rng(20261201)
    Wb = {ds: rng.multinomial(len(k), np.ones(len(k)) / len(k), size=N_BOOT).astype(float)
          for ds, k in kids.items()}
    boot = {k: e.values(Wb[k[0]]) for k, e in E.items()}

    rows = []
    for (ds, name), e in E.items():
        b = boot[(ds, name)]
        rows.append(dict(dataset=ds, model=name, fold_AUC=e.value(), lo=np.quantile(b, 0.025),
                         hi=np.quantile(b, 0.975), pooled_AUC=pooled_auc(M[(ds, name)][1]),
                         n_folds=e.n_folds, n_children=len(kids[ds])))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "primary_fold_auc.csv"), index=False)
    print(S.round(3).to_string())

    # primary comparisons (Holm-adjusted) and exploratory ones (uncorrected P)
    primary = [
        ("cilia", "AFB (fusion)", "Age + sex (logistic regression)"),
        ("cilia", "AFB (fusion)", "Descriptor branch (Raw+Delta+MSE)"),
        ("cilia", "AFB (fusion)", "Sex rule (boys scored 1)"),
        ("cilia", "AFB (fusion)", "Data quality only"),
        ("asdfeat_taskA", "AFB (fusion)", "Age + sex (logistic regression)"),
        ("asdfeat_taskA", "AFB (fusion)", "Descriptor branch (Raw+Delta+MSE)"),
        ("asdfeat_taskA", "AFB (fusion)", "Expert-coded behaviours"),
        ("asdfeat_taskB", "AFB (fusion)", "Age + sex (logistic regression)"),
        ("asdfeat_taskB", "AFB (fusion)", "Descriptor branch (Raw+Delta+MSE)"),
        ("asdfeat_taskB", "AFB (fusion)", "Expert-coded behaviours"),
    ]
    exploratory = [
        ("cilia", "AFB (fusion) + sex", "Sex rule (boys scored 1)"),
        ("cilia", "AFB (fusion) + data quality", "Data quality only"),
        ("cilia", "AFB (fusion)", "Deviation scores only"),
        ("cilia", "AFB (fusion), tracked samples only", "Data quality only"),
        ("cilia", "AFB (fusion), tracked samples only", "AFB (fusion)"),
        ("cilia", "AFB (fusion), tracked samples only", "Sex rule (boys scored 1)"),
        ("cilia", "Raw statistics, tracked samples only", "Data quality only"),
        ("cilia_boys", "AFB (fusion), boys", "Data quality only, boys"),
        ("cilia_boys", "AFB (fusion), boys, tracked samples only", "Data quality only, boys"),
        ("asdfeat_taskA", "AFB (gaze)", "Age + sex (logistic regression)"),
        ("asdfeat_taskA", "AFB (fusion)", "Tracking quality only"),
    ]
    out = []
    for kind, lst in (("primary", primary), ("exploratory", exploratory)):
        for ds, a, b in lst:
            d = boot[(ds, a)] - boot[(ds, b)]
            obs = E[(ds, a)].value() - E[(ds, b)].value()
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            p = max(p, 1.0 / N_BOOT)
            out.append(dict(kind=kind, dataset=ds, model_a=a, model_b=b, AUC_a=E[(ds, a)].value(),
                            AUC_b=E[(ds, b)].value(), dAUC=obs, lo=np.quantile(d, 0.025),
                            hi=np.quantile(d, 0.975), P=p))
    R = pd.DataFrame(out)
    pr = R.kind == "primary"
    R.loc[pr, "P_holm"] = holm(R.loc[pr, "P"])
    R["significant"] = np.where(pr, np.where(R.P_holm < ALPHA, "yes", "no"), "")
    R.to_csv(os.path.join(OUT, "primary_comparisons.csv"), index=False)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
