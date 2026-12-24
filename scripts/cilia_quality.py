"""Recording-quality descriptors for the Cilia et al. eye-tracking data (data-quality reference model).

Per participant x experiment file: native sampling rate (median inter-sample interval),
recorded duration, fraction of samples with tracking loss ("-"), number of loss
episodes per minute, and number of trials.  Output: data/cilia_quality.csv

    python scripts/cilia_quality.py --root "/path/Eye-Tracking Dataset"
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

COLS = ["RecordingTime [ms]", "Trial", "Participant", "Category Right"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/cilia_quality.csv")
    a = ap.parse_args()
    rows = []
    files = sorted(glob.glob(os.path.join(a.root, "Eye-tracking Output", "*.csv")),
                   key=lambda x: int(os.path.basename(x)[:-4]))
    for f in files:
        exp = os.path.basename(f)[:-4]
        d = pd.read_csv(f, usecols=lambda c: c in COLS, low_memory=False)
        d["Participant"] = d["Participant"].astype(str)
        d = d[d["Category Right"].astype(str) != "Separator"]
        for pid, dp in d.groupby("Participant"):
            dts, dur, n, lost, episodes, trials = [], 0.0, 0, 0, 0, 0
            for _, dt in dp.groupby("Trial"):
                if len(dt) <= 10:
                    continue
                dt = dt.sort_values("RecordingTime [ms]")
                t = pd.to_numeric(dt["RecordingTime [ms]"], errors="coerce").values
                dd = np.diff(t)
                dd = dd[(dd > 0) & (dd < 100)]
                dts.append(dd)
                dur += (t[-1] - t[0]) / 1000.0
                lo = (dt["Category Right"].astype(str).values == "-")
                n += len(lo)
                lost += lo.sum()
                episodes += int((np.diff(np.r_[0, lo.astype(int)]) == 1).sum())
                trials += 1
            if trials == 0:
                continue
            dd = np.concatenate(dts)
            rows.append(dict(rec_id=f"p{pid}_e{exp}", subject=pid, experiment=exp,
                             fs_native=1000.0 / np.median(dd), duration_s=dur, n_trials=trials,
                             lost_frac=lost / n, loss_episodes_per_min=episodes / max(dur / 60, 1e-6)))
        print(exp, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
