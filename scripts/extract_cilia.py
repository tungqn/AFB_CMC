"""Build the window-descriptor cache for the Cilia et al. eye-tracking dataset.

    python scripts/extract_cilia.py --root "<path>/Eye-Tracking Dataset" --out data/cilia_windows_v2.pkl

Add --save-series data/cilia_series.pkl to also store the time series of exactly the same windows
(120 steps x 6 channels, short gaps interpolated, remaining gaps NaN) for scripts/deep_baselines.py.
"""
import argparse
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb import data_cilia  # noqa: E402
from afb.features import descriptor_columns, interpolate_gaps, window_descriptors  # noqa: E402

WIN, STEP = 120, 60      # 4 s windows, 2 s stride at 30 Hz
SCALES = (1, 2, 3)


def _one(r):
    X = interpolate_gaps(r["X"], max_gap=6)          # bridge gaps up to 0.2 s
    S = [X[t:t + WIN] for t in range(0, len(X) - WIN + 1, STEP)]
    S = [w for w in S if not (np.isnan(w).mean(0) > 0.5).any()]     # same rule as window_descriptors
    return window_descriptors(X, WIN, STEP, SCALES, max_missing=0.5), np.asarray(S, dtype=np.float32)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-series", default=None)
    a = ap.parse_args()
    recs = list(data_cilia.load(a.root))
    Ws, Ss = zip(*Parallel(n_jobs=-1)(delayed(_one)(r) for r in recs))
    keep = [i for i, w in enumerate(Ws) if w is not None and len(w) >= 3]
    D = dict(W=[Ws[i] for i in keep], y=[recs[i]["label"] for i in keep],
             groups=[recs[i]["subject"] for i in keep], units=[recs[i]["unit"] for i in keep],
             rec_ids=[recs[i]["rec_id"] for i in keep],
             colmeta=descriptor_columns(data_cilia.CHANNELS, data_cilia.MODALITY, SCALES))
    meta = pd.read_csv(os.path.join(a.root, "Metadata_Participants.csv"))
    meta.index = meta.ParticipantID.astype(str)
    D["covars"] = np.array([[meta.loc[s, "Age"], 1.0 if meta.loc[s, "Gender"] == "M" else 0.0]
                            for s in D["groups"]])
    exps = sorted(set(recs[i]["experiment"] for i in keep), key=int)
    onehot = np.array([[1.0 if recs[i]["experiment"] == e else 0.0 for e in exps] for i in keep])
    # confound check: can the *identity of the experiment* a recording comes from predict the
    # class? (participants did not all see the same stimuli sets)
    D["ref_features"] = {"Ref: experiment identity (confound check)": onehot}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pickle.dump(D, open(a.out, "wb"))
    if a.save_series:
        assert all(len(Ws[i]) == len(Ss[i]) for i in keep)
        pickle.dump(dict(X=[Ss[i] for i in keep], channels=data_cilia.CHANNELS,
                         **{k: D[k] for k in ("y", "groups", "units", "rec_ids")}),
                    open(a.save_series, "wb"))
    print(f"kept {len(keep)}/{len(recs)} recordings; windows: "
          f"{np.percentile([len(w) for w in D['W']], [0, 50, 100])}")


if __name__ == "__main__":
    main()
