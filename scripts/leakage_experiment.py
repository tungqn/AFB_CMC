"""How much does ignoring child identity when splitting inflate the eye-tracking results?

Same window descriptors, same classifiers, same scored unit; only the train/test split changes.

    scored unit    leakage-free split      leaky split
    recording      by child                by recording (a child can be on both sides)
    4-s window     by child                by window    (a child can be on both sides)

Control: diagnoses are permuted between children, which removes any diagnostic signal but keeps
all recordings of a child under one label. A leaky split that still scores above 0.5 on permuted
labels is recognising children, not the diagnosis.

Features are the descriptor branch only (no normative deviation scores). A recording is summarised
by the mean and SD of its window descriptors, as in AFB; a single window by its descriptors. The
inner cross-validation that selects C uses the same kind of grouping as the outer split.

    python scripts/leakage_experiment.py true  --repeats 10
    python scripts/leakage_experiment.py perm  --n-perm 200 --jobs 4      # resumable
    python scripts/leakage_experiment.py report

Quick test: true --repeats 1 --out /tmp/leak; perm --n-perm 2 --out /tmp/leak; report --out /tmp/leak
Writes results/leakage/{leakage_oof.csv.gz, leakage_perm.csv, leakage_table.csv, leakage_diff.csv}.
Set OMP_NUM_THREADS=1 when --jobs > 1.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb.evaluate import run_cv  # noqa: E402
from afb.model import Config, descriptor_summary  # noqa: E402

CFG = Config(name="descriptors", anomaly=False)
MODELS = ("logistic regression", "random forest")
SPLITS = (("recording", "child"), ("recording", "recording"), ("window", "child"), ("window", "window"))


def load(path):
    D = pickle.load(open(path, "rb"))
    W, child = D["W"], np.asarray(D["groups"]).astype(str)
    n = np.array([len(w) for w in W])
    idx = np.repeat(np.arange(len(W)), n)
    rec = np.array([f"r{i}" for i in range(len(W))])
    win = np.array([f"w{i}" for i in range(n.sum())])
    X_rec = np.nan_to_num(descriptor_summary(W, np.ones(W[0].shape[1], bool)))
    X_win = np.nan_to_num(np.vstack(W))
    data = {"recording": dict(X=X_rec, child=child, recording=rec, unit=rec, row=np.arange(len(W))),
            "window": dict(X=X_win, child=child[idx], window=win, unit=win, row=idx)}
    return data, np.asarray(D["y"]).astype(int), child


def factory(model, n_jobs):
    if model == "logistic regression":
        return None                                      # default classifier of AFB
    return lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=0,
                                          class_weight="balanced_subsample", n_jobs=n_jobs)


def cv(data, y, scored, split, model, repeats, n_jobs=1):
    """Out-of-fold probabilities averaged over repeats, one row per scored unit."""
    d = data[scored]
    X, lab = d["X"], y[d["row"]]
    _, oof = run_cv(None, lab, d[split], d["unit"], None, CFG, n_repeats=repeats,
                    clf_factory=factory(model, n_jobs), feature_fn=lambda tr, te: (X[tr], X[te]),
                    log=lambda *a: None)
    P = oof.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    P["child"] = pd.Series(d["child"], index=d["unit"])
    return P


def permuted(y, child, seed):
    kids = np.unique(child)
    lab = np.array([y[child == k][0] for k in kids])
    new = dict(zip(kids, np.random.default_rng(seed).permutation(lab)))
    return np.array([new[c] for c in child])


def do_true(a, data, y, child):
    jobs = [(s, g, m, R) for s, g in SPLITS for m in MODELS for R in sorted({1, a.repeats})]

    def one(s, g, m, R):
        return cv(data, y, s, g, m, R).reset_index().assign(scored=s, split=g, model=m, repeats=R)
    out = Parallel(n_jobs=a.jobs)(delayed(one)(*j) for j in jobs)
    pd.concat(out).to_csv(f"{a.out}/leakage_oof.csv.gz", index=False, float_format="%.6g")


def do_perm(a, data, y, child):
    fn = f"{a.out}/leakage_perm.csv"
    done = pd.read_csv(fn) if os.path.exists(fn) else pd.DataFrame(columns=["seed", "scored", "split", "model"])
    have = set(map(tuple, done[["seed", "scored", "split", "model"]].values))
    todo = [(k, s, g, m) for k in range(a.n_perm) for s, g in SPLITS for m in MODELS
            if (k, s, g, m) not in have]

    def one(k, s, g, m):
        P = cv(data, permuted(y, child, k), s, g, m, 1)
        return dict(seed=k, scored=s, split=g, model=m, AUC=roc_auc_score(P.y, P.p),
                    Acc=accuracy_score(P.y, P.p >= 0.5))
    for i in range(0, len(todo), 80):                    # checkpoint
        res = Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in todo[i:i + 80])
        done = pd.concat([done, pd.DataFrame(res)], ignore_index=True)
        done.to_csv(fn, index=False)
        print(f"{min(i + 80, len(todo))}/{len(todo)}", flush=True)


class ClusterAUC:
    """AUC of unit scores under child-level bootstrap weights."""

    def __init__(self, P, kids):
        P = P.sort_values("p")
        ix = pd.Series(np.arange(len(kids)), index=kids)
        self.kid, self.y = ix[P.child].values, P.y.values
        self.tie = np.unique(P.p.values, return_inverse=True)[1]

    def value(self, w):
        w = w[self.kid]
        n = self.tie[-1] + 1
        pos = np.bincount(self.tie, w * self.y, n)
        neg = np.bincount(self.tie, w * (1 - self.y), n)
        den = pos.sum() * neg.sum()
        return np.nan if den == 0 else (pos * (np.cumsum(neg) - neg / 2)).sum() / den


def do_report(a, data, y, child, n_boot=2000):
    O = pd.read_csv(f"{a.out}/leakage_oof.csv.gz", dtype={"child": str})
    N = pd.read_csv(f"{a.out}/leakage_perm.csv")
    kids = np.unique(child)
    Wb = np.random.default_rng(0).multinomial(len(kids), np.ones(len(kids)) / len(kids), n_boot).astype(float)
    full, rows, diffs, boot = O[O.repeats == O.repeats.max()], [], [], {}
    for m in MODELS:
        for s, g in SPLITS:
            sel = lambda T: T[(T.scored == s) & (T.split == g) & (T.model == m)]
            P, P1 = sel(full), sel(O[O.repeats == 1])
            null = sel(N[N.seed < N.seed.max() + 1])
            E = ClusterAUC(P, kids)
            obs, b = E.value(np.ones(len(kids))), np.array([E.value(w) for w in Wb])
            boot[m, s, g] = obs, b
            one = roc_auc_score(P1.y, P1.p)
            rows.append(dict(model=m, scored=s, split=g, n_units=len(P), AUC=obs, lo=np.nanquantile(b, .025),
                             hi=np.nanquantile(b, .975), Acc=accuracy_score(P.y, P.p >= .5), AUC_1rep=one,
                             n_perm=len(null), null_mean=null.AUC.mean(), null_lo=null.AUC.quantile(.025),
                             null_hi=null.AUC.quantile(.975), null_Acc=null.Acc.mean(),
                             share_null_above_half=(null.AUC > .5).mean(),
                             P_perm=(1 + (null.AUC >= one).sum()) / (1 + len(null))))
        for s, leaky in (("recording", "recording"), ("window", "window")):
            (o1, b1), (o0, b0) = boot[m, s, leaky], boot[m, s, "child"]
            d = b1 - b0
            piv = N[(N.scored == s) & (N.model == m)].pivot(index="seed", columns="split", values="AUC")
            nd = piv[leaky] - piv["child"]
            diffs.append(dict(model=m, scored=s, inflation=o1 - o0, lo=np.nanquantile(d, .025),
                              hi=np.nanquantile(d, .975), null_inflation=nd.mean(),
                              null_inflation_lo=nd.quantile(.025), null_inflation_hi=nd.quantile(.975)))
    for name, T in (("table", rows), ("diff", diffs)):
        T = pd.DataFrame(T)
        T.to_csv(f"{a.out}/leakage_{name}.csv", index=False)
        print(T.round(3).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["true", "perm", "report"])
    ap.add_argument("--cache", default="data/cilia_windows_v2.pkl")
    ap.add_argument("--out", default="results/leakage")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"true": do_true, "perm": do_perm, "report": do_report}[a.step](a, *load(a.cache))
