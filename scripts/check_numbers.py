"""Check that every 3-decimal number in the manuscript text appears in a result file.

    python scripts/check_numbers.py manuscript.txt

Collects all numbers in results/ CSV files (rounded to 3 decimals, sign ignored) and reports
each 3-decimal number in the manuscript that is not among them. Numbers given with fewer
decimals (percentages, P values such as 0.12) are not checked automatically.
"""
import glob
import re
import sys

import numpy as np
import pandas as pd


def known_values():
    vals = set()
    for f in glob.glob("results/**/*.csv", recursive=True):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        for c in d.columns:
            v = pd.to_numeric(d[c], errors="coerce").dropna().values
            vals.update(f"{abs(x):.3f}" for x in v)
    for f in glob.glob("results/**/*.npy", recursive=True):
        a = np.load(f)
        vals.update(f"{abs(x):.3f}" for x in (a.mean(), np.quantile(a, 0.95), a.max()))
    return vals


def main():
    text = open(sys.argv[1], encoding="utf-8").read().replace("−", "-")
    vals = known_values()
    nums = sorted(set(m.lstrip("+-") for m in re.findall(r"[-+]?\d\.\d{3}(?!\d)", text)))
    missing = [n for n in nums if n not in vals]
    print(f"{len(nums)} distinct 3-decimal numbers; {len(missing)} not found in results/:")
    for n in missing:
        i = text.find(n)
        print(f"  {n}  …{text[max(0, i - 70):i + 20].replace(chr(10), ' ')}…")


if __name__ == "__main__":
    main()
