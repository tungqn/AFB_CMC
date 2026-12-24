"""Which descriptors drive AFB? Standardised logistic-regression coefficients of the
fusion model, refitted in every outer training fold (5 folds x 5 repeats), with the
share of folds in which each feature is among the 10 largest |coefficients|.

    python scripts/explain.py data/cilia_windows_v2.pkl cilia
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
from afb.model import Config, _col_mask, build_features, fit_predict  # noqa: E402


def names(colmeta, cfg, mods):
    m = _col_mask(colmeta, cfg)
    base = [f"{c[2]}.{c[3]}" for c, k in zip(colmeta, m) if k]
    out = [b + " (window mean)" for b in base] + [b + " (window SD)" for b in base]
    for mod in mods:
        out += [f"anomaly[{mod}].{s}" for s in ("logSPE_mean", "logSPE_q90", "logT2_mean", "logT2_q90",
                                                "SPE_exceed", "T2_exceed")]
    return out


def main(path, tag, R=5):
    D = pickle.load(open(path, "rb"))
    y, g = np.asarray(D["y"]), np.asarray(D["groups"])
    cfg = Config(name="AFB (fusion)")
    mods = sorted(set(c[1] for c in D["colmeta"]))
    nm = names(D["colmeta"], cfg, mods)
    coefs = []
    for r in range(R):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1000 + r).split(y, y, g):
            Xtr, Xte = build_features(D["W"], y, g, tr, te, D["colmeta"], cfg, D.get("strata"))
            from sklearn.linear_model import LogisticRegressionCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(Xtr, y[tr], g[tr]))
            m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(cfg.Cs), cv=inner, scoring="roc_auc",
                                                                     class_weight="balanced", max_iter=5000))
            m.fit(Xtr, y[tr])
            coefs.append(m[-1].coef_[0])
    C = np.asarray(coefs)
    top = np.zeros_like(C, dtype=bool)
    for i, c in enumerate(C):
        top[i, np.argsort(-np.abs(c))[:10]] = True
    T = pd.DataFrame(dict(feature=nm, coef_mean=C.mean(0), coef_sd=C.std(0), top10_share=top.mean(0),
                          sign_consistency=np.abs(np.sign(C).mean(0))))
    T = T.reindex(T.coef_mean.abs().sort_values(ascending=False).index)
    os.makedirs("results/additional", exist_ok=True)
    T.to_csv(f"results/additional/explain_{tag}.csv", index=False)
    print(T.head(15).to_string())
    # modality share of |coef|
    T["block"] = [f.split(".")[0] if not f.startswith("anomaly") else "anomaly" for f in T.feature]
    print((T.groupby("block").coef_mean.apply(lambda x: x.abs().sum()) / T.coef_mean.abs().sum()).sort_values())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
