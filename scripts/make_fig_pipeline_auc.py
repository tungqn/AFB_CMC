"""Figures 1 and 3 of the manuscript.

Figure 1: the AFB pipeline (schematic, no data).
Figure 3: pooled out-of-fold AUC with 95% CI by model and task, read from
          results/tables/table5_eyetracking.csv, table7_taskA.csv and table8_taskB.csv
          (run scripts/make_tables.py first). Nothing is hand-entered.

Usage:  python scripts/make_fig_pipeline_auc.py [outdir]     (default: figures/)
Writes fig_pipeline.{pdf,svg,png} and fig_pooled_auc.{pdf,svg,png}; PNG and
RGB TIFF at 900 dpi. Figures are drawn at their printed size (6.3 in wide) with text of 8 pt or more,
so insert them in Word at 100% (16 cm wide).
"""
import logging
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # missing Arial is fine
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})
DPI = 900                                                # CMC minimum for line art
INK, QUIET, EDGE, ACCENT = "black", "black", "#4a5568", "#2b6cb0"   # CMC asks for black labels


def save(fig, name):
    small = [t.get_text() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_fontsize() < 8]
    assert not small, f"text below 8 pt: {small}"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI)
    with Image.open(OUT / f"{name}.png") as im:
        im.convert("RGB").save(OUT / f"{name}.tif", dpi=(DPI, DPI), compression="tiff_lzw")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ Figure 1: pipeline
def pipeline():
    W, H = 6.3, 3.45                                     # inches, printed size
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 760); ax.set_ylim(416, 4); ax.axis("off")

    def box(x, y, w, h, title, lines, main=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                    fc="#e8f0fa" if main else "white", ec=ACCENT if main else EDGE,
                                    lw=1.4 if main else 0.9))
        ax.text(x + w / 2, y + 22, title, ha="center", va="center", fontsize=9, weight="bold", color=INK)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, y + 44 + 16 * i, s, ha="center", va="center", fontsize=8,
                    color=INK if main else QUIET)

    def arrow(pts):
        for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x0, x1], [y0, y1], color=EDGE, lw=0.9)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9,
                                     lw=0.9, color=EDGE, shrinkA=0, shrinkB=0))

    box(14, 20, 182, 96, "Behavioural channels",
        ["head pose, gaze, face", "(ASD-FEAT) or gaze and", "eye-movement events"])
    box(232, 20, 180, 96, "Sliding windows",
        ["4–6 s, 50% overlap", "missing frames masked,", "short gaps interpolated"])
    box(448, 20, 298, 96, "Window descriptors",
        ["Raw: mean, SD, quartiles", "Delta: |Δx| mean, 90th pct., SD of Δx", "MSE: SampEn at scales 1–3"])
    box(176, 170, 240, 96, "Descriptor branch",
        ["mean and SD of each", "descriptor over the", "recording's windows"])
    box(448, 170, 298, 96, "Normative deviation branch",
        ["PCA per modality on non-ASD", "training windows (per age in Task A);", "SPE and T², cross-fitted"], main=True)
    box(448, 330, 210, 76, "Logistic regression", ["class-balanced, L2;", "C by inner grouped CV"])
    ax.add_patch(FancyBboxPatch((680, 330), 66, 76, boxstyle="round,pad=0,rounding_size=8",
                                fc="#edf2f7", ec=EDGE, lw=0.9))
    ax.text(713, 358, "P(ASD)", ha="center", va="center", fontsize=9, weight="bold", color=INK)
    ax.text(713, 380, "per unit", ha="center", va="center", fontsize=8, color=QUIET)
    arrow([(196, 68), (232, 68)])
    arrow([(412, 68), (448, 68)])
    arrow([(597, 116), (597, 170)])
    arrow([(597, 116), (597, 143), (296, 143), (296, 170)])
    arrow([(296, 266), (296, 305), (520, 305), (520, 330)])
    arrow([(597, 266), (597, 330)])
    arrow([(658, 368), (680, 368)])
    ax.text(306, 320, "early fusion of all modalities", fontsize=8, color=QUIET, va="center")
    save(fig, "fig_pipeline")


# ------------------------------------------------------------------ Figure 3: pooled AUC
ROWS = [  # (label in the figure, row name in the tables)
    ("AFB (fusion)", "AFB (fusion)"),
    ("Descriptor branch", "Ablation: Raw + Delta + MSE (descriptor branch)"),
    ("Deviation scores only", "Ablation: deviation scores only"),
    ("Random forest", "Random forest"),
    ("Age + sex", "Reference: age + sex"),
    ("Data quality", ("Reference: data quality only", "Reference: tracking quality")),
    ("Expert-coded behaviour", "Reference: expert-coded behaviours"),
]
PANELS = [("Eye-tracking\n(57 children)", "table5_eyetracking.csv"),
          ("ASD-FEAT Task A\n(18–36 months)", "table7_taskA.csv"),
          ("ASD-FEAT Task B\n(12 → 36 months)", "table8_taskB.csv")]


def parse(cell):
    v = [float(x) for x in re.findall(r"-?\d+\.\d+", str(cell))]
    return v[0], v[1], v[2]


def pooled_auc():
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.0), sharey=True)
    for ax, (title, fname) in zip(axes, PANELS):
        t = pd.read_csv(ROOT / "results" / "tables" / fname).set_index("Model")
        col = [c for c in t.columns if c.startswith("Pooled AUC")][0]
        for i, (label, key) in enumerate(ROWS):
            keys = key if isinstance(key, tuple) else (key,)
            hit = [k for k in keys if k in t.index]
            if not hit:
                ax.text(0.6, i, "n/a", ha="center", va="center", fontsize=8, color=QUIET)
                continue
            auc, lo, hi = parse(t.loc[hit[0], col])
            c = ACCENT if i == 0 else "#718096"
            ax.plot([lo, hi], [i, i], color=c, lw=1.6, solid_capstyle="butt")
            ax.plot(auc, i, "o", color=c, ms=4.5)
        ax.axvline(0.5, color="#a0aec0", lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(0.2, 1.0); ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="x", color="#e2e8f0", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=8)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[0] for r in ROWS], fontsize=8)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].invert_yaxis()
    fig.supxlabel("Pooled out-of-fold AUC (dashed line: chance)", fontsize=8, color=QUIET, y=0.02)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_pooled_auc")


if __name__ == "__main__":
    pipeline()
    pooled_auc()
