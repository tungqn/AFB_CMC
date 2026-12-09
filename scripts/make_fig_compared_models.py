"""Figure: overview of the compared models (AFB, ablations, baselines, reference models).

Usage:  python make_fig_compared_models.py [outdir]
Writes fig_compared_models.{pdf,svg,png}. Requires matplotlib only.
All text is editable in the SVG/PDF (fonts kept as text).
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7, "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Colour per model group (muted, prints well in greyscale; text never relies on colour alone)
C = dict(afb="#2b6cb0", abl="#2f855a", base="#b7791f", ref="#718096",
         ink="#1a202c", light="#f7fafc", grid="#cbd5e0")
W, H = 7.2, 6.55                                 # inches (double-column width)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc="white", ec=C["ink"], lw=0.8, r=0.06, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, **kw)
    ax.add_patch(p); return p


def txt(x, y, s, size=7, ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=kw.pop("color", C["ink"]), **kw)


def arrow(x0, y0, x1, y1, col=C["ink"], lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=lw, color=col, shrinkA=0, shrinkB=0))


def panel(x, y, w, h, key, title, subtitle):
    col = C[key]
    box(x, y, w, h, fc="white", ec=col, lw=1.1)
    box(x, y + h - 0.36, w, 0.36, fc=col, ec=col, lw=1.1)
    txt(x + 0.1, y + h - 0.18, title, size=8, weight="bold", color="white")
    txt(x + w - 0.1, y + h - 0.18, subtitle, size=6.3, ha="right", color="white", style="italic")


def dot(x, y, on, col, r=0.055):
    ax.add_patch(Circle((x, y), r, fc=col if on else "white", ec=col if on else C["grid"], lw=0.8))


M = 0.12                     # outer margin
GAP = 0.12
PW = (W - 2 * M - GAP) / 2   # panel width
TOP = H - M
ROW1_H, ROW2_H = 2.75, 2.85
y1 = TOP - ROW1_H
y2 = y1 - GAP - ROW2_H
xL, xR = M, M + PW + GAP

# ---------------------------------------------------------------- shared protocol bar
BAR_H = 0.40
box(M, M, W - 2 * M, BAR_H, fc="#edf2f7", ec=C["ink"], lw=0.7)
txt(W / 2, M + BAR_H / 2, "All models: identical subject-grouped, stratified 5-fold cross-validation splits "
    "(10 repeats eye-tracking, 5 per ASD-FEAT task);\nevery data-dependent step is fitted on the training part "
    "of each outer split. Primary metric: pooled out-of-fold AUC with child-level bootstrap CI.",
    size=6.2, ha="center", linespacing=1.25)

# ---------------------------------------------------------------- (a) AFB
panel(xL, y1, PW, ROW1_H, "afb", "A  AFB (main model)", "logistic regression")
ya = y1 + ROW1_H - 0.62
txt(xL + 0.12, ya, "Input: window descriptors (Raw + Delta + MSE)\n+ normative deviation scores, per modality",
    size=6.5, va="top")
# modality chips
cy = ya - 0.72
chips = [("ASD-FEAT", ["Face", "Head", "Gaze"]), ("Eye-tracking", ["Gaze", "Events"])]
yy = cy
for name, mods in chips:
    txt(xL + 0.12, yy, name, size=6.5, weight="bold")
    for k, m in enumerate(mods):
        bx = xL + 0.84 + k * 0.46
        box(bx, yy - 0.12, 0.42, 0.24, fc="#ebf4ff", ec=C["afb"], lw=0.7, r=0.04)
        txt(bx + 0.21, yy, m, size=6.2, ha="center")
    yy -= 0.42
txt(xL + 0.12, cy - 0.70, "(modalities differ by dataset)", size=5.8, color="#4a5568", style="italic")
# bracket collecting the modalities, then the two kinds of AFB model
bxk = xL + 2.25
ax.plot([bxk - 0.06, bxk, bxk, bxk - 0.06], [cy + 0.16, cy + 0.16, cy - 0.58, cy - 0.58], color=C["afb"], lw=0.8)
ox = xL + 2.42; ow = PW - 2.42 - 0.12
box(ox, cy - 0.02, ow, 0.42, fc=C["afb"], ec=C["afb"], r=0.05)
txt(ox + ow / 2, cy + 0.19, "Fusion\n(all modalities)", size=6.5, ha="center", color="white", weight="bold")
box(ox, cy - 0.74, ow, 0.42, fc="white", ec=C["afb"], r=0.05)
txt(ox + ow / 2, cy - 0.53, "Single modality\n(one model each)", size=6.5, ha="center")
arrow(bxk, cy - 0.21, ox - 0.02, cy + 0.19, col=C["afb"])
arrow(bxk, cy - 0.21, ox - 0.02, cy - 0.53, col=C["afb"])
txt(xL + 0.12, y1 + 0.14, "Class-balanced L2 logistic regression; C chosen by\nsubject-grouped inner cross-validation. Probabilities\nare averaged over the recordings of each unit.",
    size=5.9, va="bottom", color="#4a5568")

# ---------------------------------------------------------------- (b) Ablations
panel(xR, y1, PW, ROW1_H, "abl", "B  Ablations", "logistic regression")
cols = ["Raw", "Delta", "MSE", "Dev.", "Cross-\nfit", "Age\nnorm"]
rows = [("Full AFB (reference)", [1, 1, 1, 1, 1, 1], True),
        ("Raw only", [1, 0, 0, 0, 0, 0], False),
        ("Raw + Delta", [1, 1, 0, 0, 0, 0], False),
        ("Descriptor branch (no deviation)", [1, 1, 1, 0, 0, 0], False),
        ("Deviation scores only", [0, 0, 0, 1, 1, 1], False),
        ("Full, without cross-fitting", [1, 1, 1, 1, 0, 1], False),
        ("Full, one norm for all ages †", [1, 1, 1, 1, 1, 0], False)]
cx0 = xR + 1.95; dx = 0.25
hy = y1 + ROW1_H - 0.76
for j, c in enumerate(cols):
    txt(cx0 + j * dx, hy, c, size=5.8, ha="center", va="center", linespacing=0.9)
# bracket over descriptor families and normative branch
for (j0, j1, lab) in [(0, 2, "descriptors"), (3, 5, "normative branch")]:
    x0, x1 = cx0 + j0 * dx - 0.1, cx0 + j1 * dx + 0.1
    ax.plot([x0, x0, x1, x1], [hy + 0.2, hy + 0.25, hy + 0.25, hy + 0.2], color=C["abl"], lw=0.6)
    txt((x0 + x1) / 2, hy + 0.33, lab, size=5.6, ha="center", color=C["abl"], style="italic")
ry = hy - 0.28
for i, (lab, flags, bold) in enumerate(rows):
    y = ry - i * 0.215
    if i % 2 == 0:
        ax.add_patch(plt.Rectangle((xR + 0.06, y - 0.115), PW - 0.12, 0.23, fc="#f0fff4", ec="none"))
    txt(xR + 0.12, y, lab, size=6.3, weight="bold" if bold else "normal")
    for j, f in enumerate(flags):
        dot(cx0 + j * dx, y, f, C["abl"])
txt(xR + 0.12, y1 + 0.08, "\u25cf included   \u25cb not included   Dev., normative deviation scores;\n\u2020 Task A only (age norming is used only in Task A).",
    size=5.8, va="bottom", color="#4a5568")

# ---------------------------------------------------------------- (c) Baselines
panel(xL, y2, PW, ROW2_H, "base", "C  Non-linear baselines", "same features as descriptor branch")
iy = y2 + ROW2_H - 0.75
box(xL + 0.2, iy - 0.2, PW - 0.4, 0.4, fc="#fffaf0", ec=C["base"], r=0.05)
txt(xL + PW / 2, iy, "Descriptor-branch features: Raw + Delta + MSE\n(no deviation scores)", size=6.5, ha="center")
bw = (PW - 0.4 - 2 * 0.1) / 3
models = [("Random forest", "500 trees", "balanced class\nweights"),
          ("SVM", "RBF kernel", "balanced class\nweights"),
          ("MLP", "1 hidden layer,\n64 units", "random\noversampling\nto balance")]
by = y2 + 0.55
for k, (n, a, b) in enumerate(models):
    bx = xL + 0.2 + k * (bw + 0.1)
    arrow(xL + PW / 2 + (k - 1) * 0.6, iy - 0.21, bx + bw / 2, by + 1.08, col=C["base"])
    box(bx, by, bw, 1.06, fc="white", ec=C["base"], r=0.05)
    box(bx, by + 0.78, bw, 0.28, fc=C["base"], ec=C["base"], r=0.05)
    txt(bx + bw / 2, by + 0.92, n, size=6.8, ha="center", weight="bold", color="white")
    txt(bx + bw / 2, by + 0.60, a, size=6.2, ha="center", va="center")
    txt(bx + bw / 2, by + 0.22, b, size=6.0, ha="center", va="center", color="#744210", style="italic",
        linespacing=0.95)
txt(xL + 0.12, y2 + 0.13, "Class imbalance: balanced weights (RF, SVM); MLP has no class-weight\noption, so it is trained on a randomly oversampled training set.",
    size=5.8, va="bottom", color="#4a5568")

# ---------------------------------------------------------------- (d) Reference models
panel(xR, y2, PW, ROW2_H, "ref", "D  Reference models", "logistic regression")
hy = y2 + ROW2_H - 0.6
cE, cF = xR + PW - 0.72, xR + PW - 0.28
txt(cE, hy, "Eye-\ntracking", size=5.8, ha="center", linespacing=0.9)
txt(cF, hy, "ASD-\nFEAT", size=5.8, ha="center", linespacing=0.9)
refs = [("Sex only", 1, 1), ("Age only", 1, 1), ("Age + sex", 1, 1),
        ("Data quality only ¹", 1, 1), ("Experiment identity", 1, 0),
        ("Expert-coded behaviour summaries ²", 0, 1)]
for i, (lab, e, f) in enumerate(refs):
    y = hy - 0.3 - i * 0.22
    if i % 2 == 0:
        ax.add_patch(plt.Rectangle((xR + 0.06, y - 0.11), PW - 0.12, 0.22, fc="#f7fafc", ec="none"))
    txt(xR + 0.12, y, lab, size=6.3)
    dot(cE, y, e, C["ref"]); dot(cF, y, f, C["ref"])
fy = hy - 0.3 - len(refs) * 0.22 + 0.02
notes = ("¹ Eye-tracking: tracking-loss share, loss episodes/min, native sampling\n"
         "   rate, recorded duration, trials per recording (each averaged over a\n"
         "   child's recordings). ASD-FEAT: untracked-frame share, valid windows.\n"
         "² Frequency, duration, rate and proportion of looking at face / object,\n"
         "   smiling, vocalising, social smiling, social vocalising [8].")
txt(xR + 0.12, fy, notes, size=5.6, va="top", color="#4a5568", linespacing=1.15)

for ext in ("pdf", "svg", "png"):
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / f"fig_compared_models.{ext}"
    fig.savefig(out, dpi=600 if ext == "png" else None)
    print("wrote", out)
