"""Build window-descriptor caches for ASD-FEAT.

Step 1 (slow, once): window descriptors for every recording -> data/asdfeat_all.pkl
Step 2: task-specific caches
    taskA  : visit-level diagnosis (asd_longitudinal) at 18, 24 and 36 months;
             evaluation unit = subject-visit (sessions with different partners averaged);
             age-normed reference (strata = visit age); covariates = age, sex.
    taskB  : early prediction of the 36-month outcome (asd_36) from 12-month sessions.

    python scripts/extract_asdfeat.py --root <ASD-FEAT dir containing parquet_files/ labels/ aggregate/>
"""
import argparse
import glob
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb import data_asdfeat as A  # noqa: E402
from afb.features import descriptor_columns, interpolate_gaps, window_descriptors  # noqa: E402

WIN, STEP = 90, 45          # 6 s windows, 3 s stride at 15 Hz
SCALES = (1, 2, 3)
G_COLS = None


def _one(path):
    warnings.filterwarnings("ignore")
    try:
        X = A.read_recording(path)
    except Exception as e:  # corrupt / missing columns
        return os.path.basename(path), None, str(e)
    X = interpolate_gaps(X, max_gap=8)             # bridge gaps up to ~0.5 s
    W = window_descriptors(X, WIN, STEP, SCALES, max_missing=0.5)
    return os.path.basename(path)[:-8], W, float(np.isnan(X[:, 0]).mean())


def expert_features(root):
    """Human-coded behaviour summaries released with ASD-FEAT (labelling source G)."""
    fs = [os.path.join(root, "aggregate", f) for f in ("hj_asdtrain_G_Aggregated.csv", "hj_test_G_Aggregated.csv")]
    g = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("filename")
    g["stem"] = g.filename.str.replace(".csv", "", regex=False)
    cols = [c for c in g.columns if c not in ("filename", "sub_id", "visit", "gender", "asd_longitudinal", "stem")]
    return g.set_index("stem")[cols]


def build_task(allc, lab, G, visits, target, name, out):
    keep = [i for i, s in enumerate(allc["stems"]) if allc["W"][i] is not None and len(allc["W"][i]) >= 10]
    L = lab.set_index("stem")
    rows = []
    for i in keep:
        s = allc["stems"][i]
        if s not in L.index or s not in G.index:
            continue
        r = L.loc[s]
        if r.visit not in visits:
            continue
        rows.append((i, s, r))
    D = dict(
        W=[allc["W"][i] for i, _, _ in rows],
        y=[int(r[target]) for _, _, r in rows],
        groups=[r.sub_id for _, _, r in rows],
        units=[f"{r.sub_id}_{r.visit}" for _, _, r in rows],
        rec_ids=[s for _, s, _ in rows],
        strata=[int(r.visit) for _, _, r in rows],
        covars=np.array([[r.visit, 1.0 if r.gender == "Male" else 0.0] for _, _, r in rows]),
        ref_features={"Ref: expert-coded behaviours (G)": G.loc[[s for _, s, _ in rows]].values},
        colmeta=allc["colmeta"],
    )
    if len(visits) == 1:
        D["strata"] = None
    pickle.dump(D, open(os.path.join(out, f"asdfeat_{name}.pkl"), "wb"))
    y = np.array(D["y"])
    u = pd.DataFrame(dict(u=D["units"], y=y)).groupby("u").y.max()
    print(f"{name}: {len(rows)} recordings, {len(set(D['groups']))} subjects, {len(u)} units, "
          f"{int(u.sum())} positive units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allp = os.path.join(a.out, "asdfeat_all.pkl")
    if not os.path.exists(allp):
        files = sorted(glob.glob(os.path.join(a.root, "parquet_files", "*.parquet")))
        res = Parallel(n_jobs=-1, verbose=5)(delayed(_one)(f) for f in files)
        allc = dict(stems=[r[0] for r in res], W=[r[1] for r in res], missing=[r[2] for r in res],
                    colmeta=descriptor_columns(A.CHANNELS, A.MODALITY, SCALES))
        pickle.dump(allc, open(allp, "wb"))
    allc = pickle.load(open(allp, "rb"))
    lab = A.labels(a.root)
    G = expert_features(a.root)
    build_task(allc, lab, G, (18, 24, 36), "y_visit", "taskA", a.out)
    build_task(allc, lab, G, (12,), "y_36", "taskB", a.out)


if __name__ == "__main__":
    main()
