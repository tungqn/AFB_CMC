"""Reference models, confound checks, calibration and permutation tests (outputs in results/additional/).

    python scripts/additional_analyses.py cilia      # sex / age / data-quality checks, boys-only, w/o 'lost'
    python scripts/additional_analyses.py asdfeat    # flow counts, participants, tracked-fraction reference
    python scripts/additional_analyses.py cluster    # child-level bootstrap CIs and paired tests for Task A
    python scripts/additional_analyses.py fixedspec  # sensitivity at 80% specificity (training-fold threshold)
    python scripts/additional_analyses.py calib      # PR-AUC, Brier, calibration of pooled OOF probabilities
    python scripts/additional_analyses.py perm       # label-permutation test of the full pipeline
    python scripts/additional_analyses.py protocol   # ASD-FEAT expert-code model under the original paper's protocol

All outputs go to results/additional/.  Requires the caches made by extract_*.py and
data/cilia_quality.csv made by scripts/cilia_quality.py.
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb.evaluate import paired_auc_test, run_cv, summarise  # noqa: E402
from afb.extra import (BalancedMLP, calibration, cluster_boot_auc, cluster_paired,  # noqa: E402
                       run_cv_fixed_spec)
from afb.model import Config  # noqa: E402

OUT = "results/additional"
os.makedirs(OUT, exist_ok=True)
ASDFEAT_ROOT = os.environ.get("ASDFEAT_ROOT", "/home/user/data/asdfeat")


def load(path):
    D = pickle.load(open(path, "rb"))
    for k in ("y", "groups", "units", "rec_ids"):
        D[k] = np.asarray(D[k])
    return D


def subset(D, keep):
    keep = np.asarray(keep)
    E = dict(D)
    E["W"] = [w for w, k in zip(D["W"], keep) if k]
    for k in ("y", "groups", "units", "rec_ids"):
        E[k] = D[k][keep]
    if D.get("strata") is not None:
        E["strata"] = np.asarray(D["strata"])[keep]
    if D.get("covars") is not None:
        E["covars"] = np.asarray(D["covars"])[keep]
    return E


def drop_channel(D, ch):
    keep = np.array([c[2] != ch for c in D["colmeta"]])
    E = dict(D)
    E["W"] = [w[:, keep] for w in D["W"]]
    E["colmeta"] = [c for c, k in zip(D["colmeta"], keep) if k]
    return E


def run(D, cfg, repeats, covars=None, clf=None, tag=""):
    fd, od = run_cv(D["W"], D["y"], D["groups"], D["units"], D["colmeta"], cfg, n_repeats=repeats,
                    clf_factory=clf, log=lambda *a: None, strata=D.get("strata"), covars=covars)
    row = summarise(fd, od, cfg.name)
    print(f"{tag}{cfg.name:44s} pooledAUC {row['pooledAUC']:.3f} [{row['pooledAUC_lo']:.3f},"
          f"{row['pooledAUC_hi']:.3f}]  BalAcc {row['BalAcc']:.3f}  n={row['n_units']}/{row['n_pos']}",
          flush=True)
    return row, od


def safe(name):
    return name.replace(" ", "_").replace(":", "").replace("/", "-").replace("(", "").replace(")", "").replace(",", "")


def save(rows, oofs, name, ref=None, pairs=()):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{name}_summary.csv"), index=False)
    for k, o in oofs.items():
        o.to_csv(os.path.join(OUT, f"{name}_oof_{safe(k)}.csv"), index=False)
    tests = []
    for a, b in pairs:
        d, lo, hi, p = paired_auc_test(oofs[a], oofs[b])
        tests.append(dict(comparison=f"{a} vs {b}", dAUC=d, lo=lo, hi=hi, p=p))
        print(f"   {a} vs {b}: dAUC {d:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.3f}", flush=True)
    if tests:
        pd.DataFrame(tests).to_csv(os.path.join(OUT, f"{name}_paired.csv"), index=False)


# --------------------------------------------------------------------------- Cilia
def cilia_quality(D):
    q = pd.read_csv("data/cilia_quality.csv").set_index("rec_id").loc[D["rec_ids"]]
    return np.c_[q.lost_frac, q.loss_episodes_per_min, q.fs_native,
                 np.log(q.duration_s.clip(upper=3600)), q.n_trials]


def do_cilia(R=10):
    D = load("data/cilia_windows_v2.pkl")
    cov = np.asarray(D["covars"], float)
    sex, age, Q = cov[:, 1:2], cov[:, 0:1], cilia_quality(D)
    rows, oofs = [], {}

    def add(cfg, Dx=D, covars=None, clf=None):
        r, o = run(Dx, cfg, R, covars, clf)
        rows.append(r)
        oofs[cfg.name] = o

    cov_only = dict(descriptors=False, anomaly=False, covariates=True)
    add(Config(name="AFB (fusion)"))
    add(Config(name="Abl: Raw", families=("raw",), anomaly=False))
    add(Config(name="Ref: sex only", **cov_only), covars=sex)
    add(Config(name="Ref: age only", **cov_only), covars=age)
    add(Config(name="Ref: data quality only", **cov_only), covars=Q)
    add(Config(name="AFB (fusion) + sex", covariates=True), covars=sex)
    add(Config(name="AFB (fusion) + data quality", covariates=True), covars=Q)
    Dn = drop_channel(D, "lost")
    add(Config(name="AFB (fusion) w/o lost channel"), Dx=Dn)
    add(Config(name="AFB (events) w/o lost channel", modalities=("events",)), Dx=Dn)
    add(Config(name="Baseline: MLP (class-balanced)", families=("raw", "delta", "mse"), anomaly=False),
        clf=lambda: BalancedMLP())
    save(rows, oofs, "cilia", pairs=[("AFB (fusion) + sex", "Ref: sex only"),
                                      ("AFB (fusion)", "Ref: sex only"),
                                      ("AFB (fusion) + data quality", "Ref: data quality only"),
                                      ("AFB (fusion)", "Ref: data quality only"),
                                      ("AFB (fusion)", "AFB (fusion) w/o lost channel")])
    # boys only (23 ASD vs 13 TD analysed boys)
    boys = cov[:, 1] == 1
    Db = subset(D, boys)
    covb = np.asarray(Db["covars"], float)
    rows, oofs = [], {}
    for cfg, Dx, cv in ((Config(name="AFB (fusion), boys"), Db, None),
                        (Config(name="Abl: Raw, boys", families=("raw",), anomaly=False), Db, None),
                        (Config(name="Ref: age only, boys", **cov_only), Db, covb[:, 0:1]),
                        (Config(name="Ref: data quality only, boys", **cov_only), Db, Q[boys]),
                        (Config(name="AFB (fusion) w/o lost, boys"), drop_channel(Db, "lost"), None)):
        r, o = run(Dx, cfg, R, cv, tag="[boys] ")
        rows.append(r)
        oofs[cfg.name] = o
    save(rows, oofs, "cilia_boys", pairs=[("AFB (fusion), boys", "Ref: data quality only, boys")])
    # descriptive tables
    meta = pd.read_csv(os.path.join(os.environ.get("CILIA_ROOT", "/home/user/data/cilia/et/Eye-Tracking Dataset"),
                                    "Metadata_Participants.csv"))
    meta["pid"] = meta.ParticipantID.astype(str)
    meta["analysed"] = meta.pid.isin(set(D["groups"]))
    q = pd.read_csv("data/cilia_quality.csv")
    q = q[q.rec_id.isin(D["rec_ids"])]
    q["subject"] = q.subject.astype(str)
    qs = q.groupby("subject").agg(fs=("fs_native", "median"), lost=("lost_frac", "mean"),
                                  dur=("duration_s", lambda x: x.clip(upper=3600).sum()), files=("rec_id", "size"))
    m = meta[meta.analysed].join(qs, on="pid")
    t = m.groupby("Class").agg(n=("pid", "size"), boys=("Gender", lambda g: (g == "M").sum()),
                               age_mean=("Age", "mean"), age_sd=("Age", "std"), age_min=("Age", "min"),
                               age_max=("Age", "max"), fs60=("fs", lambda x: (x > 55).sum()),
                               lost_mean=("lost", "mean"), lost_sd=("lost", "std"),
                               files_mean=("files", "mean"), dur_min_mean=("dur", lambda x: x.mean() / 60))
    t.to_csv(os.path.join(OUT, "cilia_participants.csv"))
    print(t.to_string())


# --------------------------------------------------------------------------- ASD-FEAT
def asdfeat_labels():
    from afb import data_asdfeat as A
    return A.labels(ASDFEAT_ROOT)


def do_asdfeat(R=5):
    allc = pickle.load(open("data/asdfeat_all.pkl", "rb"))
    lab = asdfeat_labels().set_index("stem")
    sys.path.insert(0, os.path.dirname(__file__))
    from extract_asdfeat import expert_features
    G = expert_features(ASDFEAT_ROOT)
    # ---------------- flow (CONSORT-style) per recording -> child-visit -> child
    recs = []
    for s, W, miss in zip(allc["stems"], allc["W"], allc["missing"]):
        r = dict(stem=s, sub=s.split("_")[0], visit=int(s.split("_")[1]), readable=W is not None and not
                 isinstance(miss, str), n_win=0 if W is None else len(W),
                 missing=np.nan if isinstance(miss, str) else miss)
        r["labelled"] = s in lab.index
        r["has_G"] = s in G.index
        if r["labelled"]:
            r["y_visit"], r["y_36"], r["male"] = lab.loc[s, "y_visit"], lab.loc[s, "y_36"], lab.loc[s, "gender"] == "Male"
        recs.append(r)
    F = pd.DataFrame(recs)
    F["ok_windows"] = F.readable & (F.n_win >= 10)
    F["analysed"] = F.ok_windows & F.labelled & F.has_G
    F.to_csv(os.path.join(OUT, "asdfeat_recordings_flow.csv"), index=False)
    flow = []
    for task, visits, tgt in (("A", (18, 24, 36), "y_visit"), ("B", (12,), "y_36")):
        S = F[F.visit.isin(visits)]
        for step, mask in (("all sessions at task ages", np.ones(len(S), bool)),
                           ("with clinical label", S.labelled),
                           ("+ readable, >=10 valid windows", S.labelled & S.ok_windows),
                           ("+ expert codes (G) available = analysed", S.analysed)):
            T = S[mask]
            cv = T.groupby(["sub", "visit"]).agg(y=(tgt, "max")) if len(T) else pd.DataFrame(columns=["y"])
            ch = T.groupby("sub").agg(y=(tgt, "max")) if len(T) else pd.DataFrame(columns=["y"])
            flow.append(dict(task=task, step=step, recordings=len(T), child_visits=len(cv),
                             child_visits_pos=int(np.nansum(cv.y.astype(float))) if len(cv) else 0,
                             children=len(ch), children_pos=int(np.nansum(ch.y.astype(float))) if len(ch) else 0))
        # exclusion for tracking by diagnosis (labelled sessions only)
        L = S[S.labelled]
        for yv, g in L.groupby(tgt):
            flow.append(dict(task=task, step=f"excluded for tracking/windows, {tgt}={int(yv)}",
                             recordings=int((~g.ok_windows).sum()), child_visits=len(g),
                             child_visits_pos=np.nan, children=np.nan, children_pos=np.nan,
                             frac=float((~g.ok_windows).mean()), missing_mean=float(g.missing.mean())))
    FL = pd.DataFrame(flow)
    FL.to_csv(os.path.join(OUT, "asdfeat_flow.csv"), index=False)
    print(FL.to_string())
    # ---------------- participants per task
    for task in ("A", "B"):
        D = load(f"data/asdfeat_task{task}.pkl")
        u = pd.DataFrame(dict(unit=D["units"], child=D["groups"], y=D["y"], visit=np.asarray(D["covars"])[:, 0],
                              male=np.asarray(D["covars"])[:, 1])).groupby("unit").max()
        c = u.groupby("child").agg(y=("y", "max"), male=("male", "max"), nvis=("visit", "size"),
                                   ychg=("y", lambda x: x.nunique() > 1))
        t = dict(task=task, units=len(u), units_pos=int(u.y.sum()), children=len(c),
                 children_ever_pos=int(c.y.sum()), boys_pos=int(c[c.y == 1].male.sum()),
                 boys_neg=int(c[c.y == 0].male.sum()), mean_visits_per_child=c.nvis.mean(),
                 children_with_label_change=int(c.ychg.sum()))
        for v, g in u.groupby("visit"):
            t[f"units_{int(v)}"] = len(g)
            t[f"pos_{int(v)}"] = int(g.y.sum())
        pd.Series(t).to_csv(os.path.join(OUT, f"asdfeat_task{task}_participants.csv"))
        print(pd.Series(t).to_string())
    # ---------------- tracked-fraction reference and cluster bootstrap
    miss = dict(zip(allc["stems"], allc["missing"]))
    nwin = dict(zip(allc["stems"], [0 if w is None else len(w) for w in allc["W"]]))
    for task in ("A", "B"):
        D = load(f"data/asdfeat_task{task}.pkl")
        Q = np.c_[[miss[s] for s in D["rec_ids"]], [nwin[s] for s in D["rec_ids"]]]
        rows, oofs = [], {}
        r, o = run(D, Config(name="Ref: tracking quality only", descriptors=False, anomaly=False,
                             covariates=True), R, Q, tag=f"[task{task}] ")
        rows.append(r)
        oofs[r["Model"]] = o
        r, o = run(D, Config(name="Baseline: MLP (class-balanced)", anomaly=False), R,
                   clf=lambda: BalancedMLP(), tag=f"[task{task}] ")
        rows.append(r)
        oofs[r["Model"]] = o
        save(rows, oofs, f"asdfeat_task{task}")


def do_cluster():
    """Child-level (cluster) bootstrap for Task A, where children contribute several visits."""
    # cluster bootstrap over children (Task A: several visits per child)
    res = []
    base = "results/asdfeat_taskA"
    S = pd.read_csv(os.path.join(base, "summary.csv"))
    oo = {}
    for m in S.Model:
        safe = m.replace(" ", "_").replace(":", "").replace("/", "-").replace("(", "").replace(")", "")
        oo[m] = pd.read_csv(os.path.join(base, f"oof_{safe}.csv"))
    oo["Ref: tracking quality only"] = pd.read_csv(os.path.join(OUT, "asdfeat_taskA_oof_Ref_tracking_quality_only.csv"))
    for m, o in oo.items():
        a, lo, hi = cluster_boot_auc(o)
        res.append(dict(Model=m, pooledAUC=a, child_boot_lo=lo, child_boot_hi=hi))
    pd.DataFrame(res).to_csv(os.path.join(OUT, "asdfeat_taskA_cluster_ci.csv"), index=False)
    print(pd.DataFrame(res).to_string())
    tests = []
    for b in oo:
        if b == "AFB (fusion)":
            continue
        d, lo, hi, p = cluster_paired(oo["AFB (fusion)"], oo[b])
        tests.append(dict(comparison=f"AFB (fusion) vs {b}", dAUC=d, lo=lo, hi=hi, p=p))
    pd.DataFrame(tests).to_csv(os.path.join(OUT, "asdfeat_taskA_cluster_paired.csv"), index=False)
    print(pd.DataFrame(tests).to_string())
    # one visit per child (the latest analysed visit), from the same OOF predictions
    one = []
    for m in ("AFB (fusion)", "Ref: expert-coded behaviours (G)", "Ref: age + sex only"):
        P = oo[m].groupby("unit").agg(y=("y", "max"), p=("p", "mean")).reset_index()
        P["child"] = P.unit.str.rsplit("_", n=1).str[0]
        P["visit"] = P.unit.str.rsplit("_", n=1).str[1].astype(int)
        L = P.sort_values("visit").groupby("child").tail(1)
        from sklearn.metrics import roc_auc_score
        one.append(dict(Model=m, n_children=len(L), n_pos=int(L.y.sum()), AUC_latest_visit=roc_auc_score(L.y, L.p)))
    pd.DataFrame(one).to_csv(os.path.join(OUT, "asdfeat_taskA_one_visit_per_child.csv"), index=False)
    print(pd.DataFrame(one).to_string())




# --------------------------------------------------------------------------- fixed specificity
def _fixedspec_job(ds, D, cfg, cv, R):
    fd, od = run_cv_fixed_spec(D["W"], D["y"], D["groups"], D["units"], D["colmeta"], cfg,
                               n_repeats=R, strata=D.get("strata"), covars=cv)
    od.to_csv(os.path.join(OUT, f"fixedspec_{ds}_{safe(cfg.name)}.csv"), index=False)
    row = dict(dataset=ds, Model=cfg.name, Sens=fd.Sens.mean(), Sens_sd=fd.Sens.std(),
               Spec=fd.Spec.mean(), Spec_sd=fd.Spec.std(), BalAcc=fd.BalAcc.mean())
    print(row, flush=True)
    return row


def do_fixedspec(R=5):
    """Sensitivity at specificity 0.80. Jobs run in parallel (one BLAS thread each);
    `fixedspec cilia` or `fixedspec asdfeat_taskA` runs one dataset."""
    from joblib import Parallel, delayed
    only = sys.argv[2] if len(sys.argv) > 2 else None
    out = []
    jobs = []
    C = load("data/cilia_windows_v2.pkl")
    Qc = cilia_quality(C)
    cov_only = dict(descriptors=False, anomaly=False, covariates=True)
    jobs += [("cilia", C, Config(name="AFB (fusion)"), None),
             ("cilia", C, Config(name="Abl: Raw", families=("raw",), anomaly=False), None),
             ("cilia", C, Config(name="Ref: sex only", **cov_only), np.asarray(C["covars"], float)[:, 1:2]),
             ("cilia", C, Config(name="Ref: data quality only", **cov_only), Qc)]
    A = load("data/asdfeat_taskA.pkl")
    G = A["ref_features"]["Ref: expert-coded behaviours (G)"]
    jobs += [("asdfeat_taskA", A, Config(name="AFB (fusion)"), None),
             ("asdfeat_taskA", A, Config(name="Abl: Raw+Delta+MSE", anomaly=False), None),
             ("asdfeat_taskA", A, Config(name="Ref: expert-coded behaviours (G)", **cov_only), G)]
    jobs = [j for j in jobs if only is None or j[0] == only]
    out = Parallel(n_jobs=min(4, len(jobs)))(delayed(_fixedspec_job)(*j, R) for j in jobs)
    fn = os.path.join(OUT, "fixed_spec80.csv")
    if only is not None and os.path.exists(fn):
        old = pd.read_csv(fn)
        out = old[old.dataset != only].to_dict("records") + out
    pd.DataFrame(out).to_csv(fn, index=False)


# --------------------------------------------------------------------------- calibration
def do_calib():
    rows = []
    for ds in ("cilia", "asdfeat_taskA", "asdfeat_taskB"):
        S = pd.read_csv(f"results/{ds}/summary.csv")
        for m in S.Model:
            safe = m.replace(" ", "_").replace(":", "").replace("/", "-").replace("(", "").replace(")", "")
            o = pd.read_csv(f"results/{ds}/oof_{safe}.csv")
            rows.append(dict(dataset=ds, Model=m, **calibration(o)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "calibration.csv"), index=False)
    print(T.to_string())


# --------------------------------------------------------------------------- tracked samples only
def do_tracked(R=10):
    """Eye-tracking models with tracking loss removed from every input: lost samples dropped
    before binning, event shares among tracked samples, no `lost` channel
    (cache built with AFB_TRACKED_ONLY=1 scripts/extract_cilia.py)."""
    D = load("data/cilia_windows_tracked.pkl")
    cov = np.asarray(D["covars"], float)
    rows, oofs = [], {}
    cfgs = [Config(name="AFB (fusion)"),
            Config(name="AFB (events)", modalities=("events",)),
            Config(name="AFB (gaze)", modalities=("gaze",)),
            Config(name="Abl: Raw", families=("raw",), anomaly=False),
            Config(name="Abl: Raw+Delta+MSE", anomaly=False)]
    for cfg in cfgs:
        r, o = run(D, cfg, R, tag="[tracked] ")
        rows.append(r)
        oofs[cfg.name] = o
    boys = cov[:, 1] == 1
    Db = subset(D, boys)
    for cfg in (Config(name="AFB (fusion), boys"),
                Config(name="Abl: Raw, boys", families=("raw",), anomaly=False)):
        r, o = run(Db, cfg, R, tag="[tracked boys] ")
        rows.append(r)
        oofs[cfg.name] = o
    save(rows, oofs, "cilia_tracked")


# --------------------------------------------------------------------------- permutation
def _perm_labels(D, seed):
    """Permute diagnoses between children; a child's visit-level label pattern moves with it."""
    rng = np.random.default_rng(seed)
    kids = np.unique(D["groups"])
    perm = dict(zip(kids, rng.permutation(kids)))
    visit = lambda u: u.rsplit("_", 1)[-1] if "_" in u else ""
    lab, any_lab = {}, {}
    for g, u, y in zip(D["groups"], D["units"], D["y"]):
        lab[(g, visit(u))] = y
        any_lab[g] = max(any_lab.get(g, 0), y)
    return np.asarray([lab.get((perm[g], visit(u)), any_lab[perm[g]]) for g, u in zip(D["groups"], D["units"])])


def _perm_auc(path, y_override):
    import os as _os
    from sklearn.metrics import roc_auc_score
    D = load(path)
    y = D["y"] if y_override is None else y_override
    fd, od = run_cv(D["W"], y, D["groups"], D["units"], D["colmeta"], Config(name="AFB (fusion)"),
                    n_repeats=1, log=lambda *a: None, strata=D.get("strata"))
    P = od.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    return roc_auc_score(P.y, P.p)


def do_perm(n_perm=200):
    """Label-permutation test of the full pipeline (1 repeat of 5-fold CV per permutation),
    run in parallel with single-threaded BLAS. Diagnoses are permuted between children: each
    child receives another child's whole label pattern, so the 9 Task A children whose
    diagnosis changes between visits keep a within-child pattern under the null.
    Usage: perm [cilia|asdfeat_taskA] [n_perm] [n_jobs]  (default: both, 200 each)."""
    from joblib import Parallel, delayed
    only = sys.argv[2] if len(sys.argv) > 2 else None
    n_perm = int(sys.argv[3]) if len(sys.argv) > 3 else n_perm
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else -1
    rows = []
    for ds, path, n in (("cilia", "data/cilia_windows_v2.pkl", n_perm),
                        ("asdfeat_taskA", "data/asdfeat_taskA.pkl", n_perm)):
        if only is not None and ds != only:
            continue
        D = load(path)
        obs = _perm_auc(path, None)
        # run in chunks and checkpoint, so an interrupted run resumes where it stopped
        part = os.path.join(OUT, f"perm_null_{ds}_partial.npy")
        done = list(np.load(part)) if os.path.exists(part) else []
        for start in range(len(done), n, 8):
            ys = [_perm_labels(D, 7000 + i) for i in range(start, min(start + 8, n))]
            done += Parallel(n_jobs=n_jobs, verbose=0)(delayed(_perm_auc)(path, yp) for yp in ys)
            np.save(part, np.asarray(done))
            print(f"  [{ds}] {len(done)}/{n} permutations", flush=True)
        null = np.asarray(done[:n])
        p = (1 + (null >= obs).sum()) / (1 + len(null))
        rows.append(dict(dataset=ds, observed_AUC_1rep=obs, n_perm=len(null), null_mean=null.mean(),
                         null_q95=np.quantile(null, 0.95), null_max=null.max(), p_perm=p))
        np.save(os.path.join(OUT, f"perm_null_{ds}.npy"), null)
        print(rows[-1], flush=True)
    fn = os.path.join(OUT, "permutation.csv")
    if only is not None and os.path.exists(fn):
        old = pd.read_csv(fn)
        rows = old[old.dataset != only].to_dict("records") + rows
    pd.DataFrame(rows).to_csv(fn, index=False)


# --------------------------------------------------------------------------- original-protocol reproduction
def do_protocol():
    """Expert-coded (G) model under protocol variants, moving one step at a time from our
    protocol towards the one described in the ASD-FEAT paper (per-session 24 G statistics +
    gender + age, SMOTE+Tomek, 10-fold CV, all visits)."""
    from imblearn.combine import SMOTETomek
    from imblearn.pipeline import make_pipeline as imb_pipe
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.dirname(__file__))
    from extract_asdfeat import expert_features
    G = expert_features(ASDFEAT_ROOT)
    lab = asdfeat_labels().set_index("stem")
    stems = [s for s in G.index if s in lab.index]
    L = lab.loc[stems]
    X = G.loc[stems].values.astype(float)
    df = pd.DataFrame(dict(stem=stems, sub=L.sub_id.values, visit=L.visit.values.astype(int),
                           y=L.y_visit.values.astype(int), male=(L.gender == "Male").values.astype(float)))
    allc = pickle.load(open("data/asdfeat_all.pkl", "rb"))
    okw = {s: (w is not None and len(w) >= 10) for s, w in zip(allc["stems"], allc["W"])}
    df["video_ok"] = df.stem.map(okw).fillna(False).astype(bool)

    def cv_auc(idx, unit, use_cov, balance, k, grouped, R=5):
        Xi = X[idx]
        if use_cov:
            Xi = np.c_[Xi, df.visit.values[idx], df.male.values[idx]]
        yi, gi = df.y.values[idx], df["sub"].values[idx]
        ui = (df["sub"] + "_" + df.visit.astype(str)).values[idx] if unit == "child-visit" else df.stem.values[idx]
        aucs = []
        for r in range(R):
            spl = (StratifiedGroupKFold(k, shuffle=True, random_state=1000 + r).split(Xi, yi, gi) if grouped
                   else StratifiedKFold(k, shuffle=True, random_state=1000 + r).split(Xi, yi))
            p = np.zeros(len(yi))
            for tr, te in spl:
                if balance == "smote":
                    m = imb_pipe(StandardScaler(), SMOTETomek(random_state=r), LogisticRegression(max_iter=5000))
                else:
                    m = imb_pipe(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
                m.fit(Xi[tr], yi[tr])
                p[te] = m.predict_proba(Xi[te])[:, 1]
            P = pd.DataFrame(dict(u=ui, y=yi, p=p)).groupby("u").agg(y=("y", "max"), p=("p", "mean"))
            aucs.append(roc_auc_score(P.y, P.p))
        return np.mean(aucs), np.std(aucs), len(P), int(P.y.sum())

    A = np.where(df.visit.isin([18, 24, 36]) & df.video_ok)[0]
    Aall = np.where(df.visit.isin([18, 24, 36]))[0]
    allv = np.arange(len(df))
    steps = [
        ("P0 ours: visits 18-36 with usable video, child-visit unit, 5-fold grouped, class weights, G only", A, "child-visit", False, "cw", 5, True),
        ("P1 + age and sex covariates", A, "child-visit", True, "cw", 5, True),
        ("P2 + session (recording) as unit", A, "session", True, "cw", 5, True),
        ("P3 + SMOTE-Tomek instead of class weights", A, "session", True, "smote", 5, True),
        ("P4 + 10-fold", A, "session", True, "smote", 10, True),
        ("P5 + all sessions at 18-36 mo (no video-quality filter)", Aall, "session", True, "smote", 10, True),
        ("P6 + all visits 6-36 mo", allv, "session", True, "smote", 10, True),
        ("P7 same as P6 but folds NOT grouped by child (leaky)", allv, "session", True, "smote", 10, False),
    ]
    rows = []
    for name, idx, unit, cov, bal, k, grp in steps:
        m, s, n, npos = cv_auc(idx, unit, cov, bal, k, grp)
        rows.append(dict(step=name, AUC=m, AUC_sd_over_repeats=s, n_units=n, n_pos=npos))
        print(f"{name:90s} AUC {m:.3f} ± {s:.3f}  ({n} units, {npos} pos)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "asdfeat_protocol_reproduction.csv"), index=False)


if __name__ == "__main__":
    {"cilia": do_cilia, "asdfeat": do_asdfeat, "cluster": do_cluster, "fixedspec": do_fixedspec, "calib": do_calib,
     "perm": do_perm, "protocol": do_protocol, "tracked": do_tracked}[sys.argv[1]]()
