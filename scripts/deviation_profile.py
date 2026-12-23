"""Out-of-fold normative deviation of each child (worked example of the explanation the
normative branch provides): share of a child's windows outside the 95th percentile of
non-ASD training windows (SPE or T2), per modality, from 5-fold grouped CV.

    python scripts/deviation_profile.py data/cilia_windows_v2.pkl cilia
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afb.model import Config, anomaly_features  # noqa: E402


def main(path, tag):
    D = pickle.load(open(path, "rb"))
    y, g, u = np.asarray(D["y"]), np.asarray(D["groups"]), np.asarray(D["units"])
    mods = sorted(set(c[1] for c in D["colmeta"]))
    cfg = Config(crossfit=False)
    rows = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1000).split(y, y, g):
        _, F = anomaly_features(D["W"], y, g, tr, te, D["colmeta"], cfg, D.get("strata"))
        for j, i in enumerate(te):
            r = dict(unit=u[i], y=y[i])
            for k, m in enumerate(mods):
                r[f"{m}_SPE_exceed"] = F[j, 6 * k + 4]
                r[f"{m}_T2_exceed"] = F[j, 6 * k + 5]
            rows.append(r)
    P = pd.DataFrame(rows).groupby("unit").mean()
    P.to_csv(f"results/additional/deviation_{tag}.csv")
    print(P.groupby("y").agg(["mean", "median"]).T.round(3).to_string())
    from sklearn.metrics import roc_auc_score
    for c in P.columns[1:]:
        print(c, round(roc_auc_score(P.y, P[c]), 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
