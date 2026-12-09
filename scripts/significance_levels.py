"""Table 8 at two significance levels.

Reads results/reviewer/primary_comparisons.csv (scripts/primary_comparisons.py) and writes
results/reviewer/primary_comparisons_alpha.csv with, for each of the ten primary comparisons,
whether P < 0.01 (level fixed before the experiments, 0.05/5) and whether P < 0.005
(Bonferroni over all ten comparisons, 0.05/10), as reported in Section 4.5 of the manuscript.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "results" / "reviewer" / "primary_comparisons.csv"
t = pd.read_csv(src)
t = t[t["kind"] == "primary"].copy()
n = len(t)
t["sig_prespecified_0.01"] = t["P"] < 0.05 / 5
t[f"sig_bonferroni_all_{n}_({0.05 / n:g})"] = t["P"] < 0.05 / n
cols = ["dataset", "model_a", "model_b", "AUC_a", "AUC_b", "dAUC", "lo", "hi", "P",
        "sig_prespecified_0.01", f"sig_bonferroni_all_{n}_({0.05 / n:g})"]
out = ROOT / "results" / "reviewer" / "primary_comparisons_alpha.csv"
t[cols].round(4).to_csv(out, index=False)
print(t[cols].round(3).to_string(index=False))
print("wrote", out)
