"""Exploratory deep-learning baselines (1D-CNN, GRU) on the eye-tracking windows.

Same children, windows, outer folds and probability averaging as AFB. All settings below were
fixed before the first run on the outer test folds and were not tuned afterwards.

    input            4-s windows at 30 Hz: 120 steps x (6 channels + 6 missing-sample masks)
    scaling          per channel, mean/SD of the observed training samples; missing samples set to 0
    outer folds      StratifiedGroupKFold(5, random_state = 1000 + r), as in afb.evaluate.run_cv
    early stopping   validation loss on 1/5 of the *training* children (split by child)
    imbalance        class-weighted cross-entropy (weights from the training windows)
    ensembling       probabilities averaged over 3 seeds, then window -> recording -> child

    python scripts/extract_cilia.py --root "<path>" --out data/cilia_windows_v2.pkl --save-series data/cilia_series.pkl
    python scripts/deep_baselines.py run --jobs 4        # resumable; one file per repeat and model
    python scripts/deep_baselines.py report

Quick test: run --repeats 1 --seeds 1 --epochs 2 --out /tmp/deep
Writes results/deep/{oof_*, folds_*, summary.csv, comparison.csv}. CPU only; needs torch.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from afb.evaluate import aggregate_units, metrics, summarise  # noqa: E402

LR, WEIGHT_DECAY, BATCH, PATIENCE, DROPOUT = 1e-3, 1e-4, 128, 5, 0.3
MODELS = ("1D-CNN", "GRU")


class CNN(nn.Module):
    """Three convolutional layers, global average pooling, dropout."""

    def __init__(self, c, h=32):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())
        self.f = nn.Sequential(block(c, h, 7), nn.MaxPool1d(2), block(h, h, 5), nn.MaxPool1d(2), block(h, 2 * h, 3))
        self.o = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2 * h, 1))

    def forward(self, x):                                  # x: batch, time, channels
        return self.o(self.f(x.transpose(1, 2)).mean(2)).squeeze(1)


class GRU(nn.Module):
    """One GRU layer with 32 units; mean of the hidden states over time, dropout."""

    def __init__(self, c, h=32):
        super().__init__()
        self.g = nn.GRU(c, h, batch_first=True)
        self.o = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(h, 1))

    def forward(self, x):
        return self.o(self.g(x)[0].mean(1)).squeeze(1)


NET = {"1D-CNN": CNN, "GRU": GRU}


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X[i:i + 2048]) for i in range(0, len(X), 2048)])


def fit(name, Xtr, ytr, Xva, yva, seed, epochs):
    torch.manual_seed(seed)
    net = NET[name](Xtr.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss = nn.BCEWithLogitsLoss(pos_weight=(ytr == 0).sum() / (ytr == 1).sum())
    best, state, wait = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr)).split(BATCH):
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss(net(Xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        v = loss(predict(net, Xva), yva).item()
        if v < best:
            best, wait, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    return net, ep + 1


def run_repeat(name, r, D, seeds, epochs, out, n_splits=5):
    fn = f"{out}/oof_{name}_r{r}.csv"
    if os.path.exists(fn):
        return
    torch.set_num_threads(1)
    t0 = time.time()
    y, g, u = (np.asarray(D[k]) for k in ("y", "groups", "units"))
    n = np.array([len(x) for x in D["X"]])
    row, X = np.repeat(np.arange(len(n)), n), np.vstack(D["X"])
    M, ep = np.isnan(X), []
    rows = []
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1000 + r)
    for f, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, g)):
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2000 + r)
        a, b = next(inner.split(np.zeros(len(tr)), y[tr], g[tr]))
        fi, va = tr[a], tr[b]
        assert not (set(g[fi]) & set(g[va]) or set(g[tr]) & set(g[te]))
        wtr = np.isin(row, fi)
        mu, sd = np.nanmean(X[wtr], (0, 1)), np.nanstd(X[wtr], (0, 1)) + 1e-6
        Z = np.concatenate([np.nan_to_num((X - mu) / sd), M], 2).astype(np.float32)

        def part(idx):
            w = np.isin(row, idx)
            return torch.from_numpy(Z[w]), torch.from_numpy(y[row[w]].astype(np.float32)), row[w]
        Xf, yf, _ = part(fi)
        Xv, yv, _ = part(va)
        Xt, _, rt = part(te)
        p = 0
        for s in range(seeds):
            net, e = fit(name, Xf, yf, Xv, yv, 100 * r + 10 * f + s, epochs)
            p = p + torch.sigmoid(predict(net, Xt)).numpy() / seeds
            ep.append(e)
        prec = pd.Series(p).groupby(rt).mean().loc[te].values          # window -> recording
        yu, pu, uid = aggregate_units(u[te], y[te], prec)              # recording -> child
        rows += [dict(repeat=r, fold=f, unit=i, y=c, p=q) for i, c, q in zip(uid, yu, pu)]
    pd.DataFrame(rows).to_csv(fn, index=False)
    print(f"{name} repeat {r}: {time.time() - t0:.0f} s, epochs {np.mean(ep):.1f}", flush=True)


def do_run(a):
    D = pickle.load(open(a.cache, "rb"))
    os.makedirs(a.out, exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(run_repeat)(m, r, D, a.seeds, a.epochs, a.out)
                            for r in range(a.repeats) for m in MODELS)


def do_report(a, n_boot=100_000):
    import primary_comparisons as P
    C = P._load("data/cilia_windows_v2.pkl")
    folds, kids = P.fold_map(C), np.unique(C["units"].astype(str))
    ref = {"AFB (fusion)": P.read("results/cilia/oof_AFB_fusion.csv"),
           "Raw statistics only": P.read("results/cilia/oof_Abl_Raw.csv")}
    S, E = [], {k: P.FoldAUC(o, folds, kids) for k, o in ref.items()}
    for m in MODELS:
        O = pd.concat([pd.read_csv(f"{a.out}/oof_{m}_r{r}.csv") for r in range(a.repeats)])
        assert all(folds[(r, str(u))] == f for r, u, f in zip(O.repeat, O.unit, O.fold))
        F = pd.DataFrame([dict(metrics(x.y.values, x.p.values), repeat=k[0], fold=k[1])
                          for k, x in O.groupby(["repeat", "fold"])])
        S.append(summarise(F, O, m))
        F.to_csv(f"{a.out}/folds_{m}.csv", index=False)
        E[m] = P.FoldAUC(O, folds, kids)
    S = pd.DataFrame(S)
    S.to_csv(f"{a.out}/summary.csv", index=False)
    W = np.random.default_rng(20261201).multinomial(len(kids), np.ones(len(kids)) / len(kids), n_boot).astype(float)
    B, rows = {k: e.values(W) for k, e in E.items()}, []
    for m in MODELS:
        for k in ref:
            d = B[k] - B[m]
            rows.append(dict(model_a=k, model_b=m, AUC_a=E[k].value(), AUC_b=E[m].value(),
                             dAUC=E[k].value() - E[m].value(), lo=np.quantile(d, .025), hi=np.quantile(d, .975),
                             P=min(1, max(1 / n_boot, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
    R = pd.DataFrame(rows)
    R.to_csv(f"{a.out}/comparison.csv", index=False)
    print(S.round(3).T.to_string(), "\n", R.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--cache", default="data/cilia_series.pkl")
    ap.add_argument("--out", default="results/deep")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    {"run": do_run, "report": do_report}[a.step](a)
