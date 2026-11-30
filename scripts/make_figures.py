"""Figures and LaTeX-ready tables from results/<dataset>/ (run after run_experiments.py)."""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = "results"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)


def safe(name):
    return name.replace(" ", "_").replace(":", "").replace("/", "-").replace("(", "").replace(")", "")


def pooled(ds, name):
    o = pd.read_csv(os.path.join(RES, ds, f"oof_{safe(name)}.csv"))
    p = o.groupby("unit").agg(y=("y", "max"), p=("p", "mean"))
    return p.y.values, p.p.values


def roc_plot(ds, names, title, fn):
    S = pd.read_csv(os.path.join(RES, ds, "summary.csv")).set_index("Model")
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)
    for n in names:
        if n not in S.index:
            continue
        y, p = pooled(ds, n)
        fpr, tpr, _ = roc_curve(y, p)
        r = S.loc[n]
        ax.plot(fpr, tpr, lw=1.6, label=f"{n} ({r.pooledAUC:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fn), dpi=600)  # CMC: >=500 dpi
    plt.close(fig)


def table(ds):
    S = pd.read_csv(os.path.join(RES, ds, "summary.csv"))
    cols = ["AUC", "BalAcc", "Sens", "Spec", "Prec", "F1", "MCC"]
    rows = []
    for _, r in S.iterrows():
        row = {"Model": r.Model}
        for c in cols:
            row[c] = f"{r[c]:.3f} ± {r[c + '_sd']:.3f}"
        row["Pooled AUC [95% CI]"] = f"{r.pooledAUC:.3f} [{r.pooledAUC_lo:.3f}, {r.pooledAUC_hi:.3f}]"
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, f"table_{ds}.csv"), index=False)
    return T


if __name__ == "__main__":
    for ds in sorted(os.listdir(RES)):
        if not os.path.exists(os.path.join(RES, ds, "summary.csv")):
            continue
        table(ds)
        S = pd.read_csv(os.path.join(RES, ds, "summary.csv"))
        names = list(S.Model)
        roc_plot(ds, [n for n in names if n.startswith("AFB")], f"{ds}: modalities", f"roc_{ds}_modalities.png")
        roc_plot(ds, [n for n in names if n.startswith("Abl") or n == "AFB (fusion)"],
                 f"{ds}: ablation", f"roc_{ds}_ablation.png")
        roc_plot(ds, [n for n in names if n.startswith(("Baseline", "Ref")) or n == "AFB (fusion)"],
                 f"{ds}: baselines", f"roc_{ds}_baselines.png")
    print(sorted(glob.glob(os.path.join(OUT, "*"))))
