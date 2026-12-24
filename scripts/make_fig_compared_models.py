"""Figure 2: which components each ablation keeps (A) and which reference models exist (B).

Usage:  python scripts/make_fig_compared_models.py [outdir]     (default: figures/)
Writes fig_compared_models.{pdf,svg,png,tif}, 6.3 in wide, text of 8 pt or more, 600 dpi.
AFB itself is drawn in Figure 1; the baselines are described in Section 3.6.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from make_fig_pipeline_auc import ACCENT, EDGE, INK, QUIET, save

W, H = 6.3, 2.62
ABL = "#2f855a"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def txt(x, y, s, size=8, ha="left", **kw):
    ax.text(x, y, s, fontsize=size, ha=ha, va="center", color=kw.pop("color", INK), linespacing=1.0, **kw)


def matrix(x0, x1, title, cols, xs, rows, col, top=2.49, first=1.86, pitch=0.23):
    txt(x0, top, title, size=9, weight="bold")
    for x, c in zip(xs, cols):
        txt(x, first + 0.30, c, ha="center")
    ax.plot([x0, x1], [first + 0.13] * 2, color=EDGE, lw=0.8)
    for i, (lab, flags) in enumerate(rows):
        y = first - i * pitch
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((x0, y - pitch / 2), x1 - x0, pitch, fc="#f1f5f9", ec="none", zorder=0))
        txt(x0 + 0.05, y, lab, weight="bold" if lab == "Full AFB" else "normal")
        for x, f in zip(xs, flags):
            ax.add_patch(Circle((x, y), 0.052, fc=col if f else "white", ec=col if f else "#a0aec0", lw=0.8))
    ax.plot([x0, x1], [first - (len(rows) - 0.5) * pitch] * 2, color=EDGE, lw=0.8)


matrix(0.05, 3.80, "(A) AFB and its ablations", ["Raw", "Delta", "MSE", "Dev.", "Cross-\nfit", "Age\nnorm*"],
       [1.72 + 0.375 * i for i in range(6)],
       [("Full AFB", [1, 1, 1, 1, 1, 1]), ("Raw", [1, 0, 0, 0, 0, 0]), ("Raw + Delta", [1, 1, 0, 0, 0, 0]),
        ("Descriptor branch", [1, 1, 1, 0, 0, 0]), ("Deviation scores only", [0, 0, 0, 1, 1, 1]),
        ("No cross-fitting", [1, 1, 1, 1, 0, 1]), ("One norm for all ages", [1, 1, 1, 1, 1, 0])], ABL)
matrix(4.0, 6.25, "(B) Reference models", ["Eye-\ntracking", "ASD-\nFEAT"], [5.55, 6.02],
       [("Sex", [1, 0]), ("Age", [1, 0]), ("Age + sex", [1, 1]), ("Data quality", [1, 1]),
        ("Experiment identity", [1, 0]), ("Expert codes", [0, 1])], ACCENT)
txt(0.05, 0.10, "Filled dot: component included (A) or model available (B).   * Task A only.", color=QUIET)
save(fig, "fig_compared_models")
