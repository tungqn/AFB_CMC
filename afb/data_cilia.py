"""Loader for the Cilia et al. (2022) eye-tracking dataset (Figshare 20113592, CC BY 4.0).

Each (participant, experiment file) pair becomes one recording. Trials are binned to
a common 30 Hz grid (the raw data mix 50 Hz and 60 Hz sessions) and concatenated.

Channels / modalities
    gaze   : gx, gy   (binocular mean point of regard, px)
    (pupil diameter is NOT used: it is missing from 8 of the 25 experiment files,
     so its availability would be confounded with the experiment/session.)
    events : fix, sac, blink, lost  (indicator of the eye-movement event class per bin)

Tracked-only variant (AFB_TRACKED_ONLY=1, reviewer check N3): samples the tracker marked as
lost ("-") are dropped before binning, so they become gaps that are masked like any other
missing data; the event shares (fix, sac, blink) are then computed among tracked samples
only, and the `lost` channel is removed. No input then depends on how much tracking was lost.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

FS = 30.0
TRACKED_ONLY = os.environ.get("AFB_TRACKED_ONLY", "0") == "1"
CHANNELS = ["gx", "gy", "fix", "sac", "blink"] + ([] if TRACKED_ONLY else ["lost"])
MODALITY = {"gx": "gaze", "gy": "gaze",
            "fix": "events", "sac": "events", "blink": "events", "lost": "events"}
USECOLS = ["RecordingTime [ms]", "Trial", "Participant", "Category Right",
           "Point of Regard Right X [px]", "Point of Regard Right Y [px]",
           "Point of Regard Left X [px]", "Point of Regard Left Y [px]"]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _bin_trial(d: pd.DataFrame) -> np.ndarray:
    if TRACKED_ONLY:
        d = d[d["Category Right"].astype(str).values != "-"]
        if len(d) < 2:
            return np.empty((0, len(CHANNELS)))
    t = d["RecordingTime [ms]"].values
    b = ((t - t[0]) / (1000.0 / FS)).astype(int)
    cat = d["Category Right"].astype(str).values
    fix = (cat == "Fixation").astype(float)
    sac = (cat == "Saccade").astype(float)
    blink = (cat == "Blink").astype(float)
    lost = (cat == "-").astype(float)
    def eyes(axis):
        cols = [c for c in (f"Point of Regard Right {axis} [px]", f"Point of Regard Left {axis} [px]")
                if c in d.columns]
        v = np.c_[tuple(_num(d[c]).values.astype(float) for c in cols)]
        v[v == 0] = np.nan
        with np.errstate(all="ignore"):
            return np.nanmean(v, 1)
    gx, gy = eyes("X"), eyes("Y")
    valid = (cat == "Fixation") | (cat == "Saccade")
    gx[~valid] = np.nan
    gy[~valid] = np.nan
    df = pd.DataFrame(dict(b=b, gx=gx, gy=gy, fix=fix, sac=sac, blink=blink, lost=lost))
    g = df.groupby("b").mean()
    # keep short gaps (<= 0.5 s) as NaN bins; cut out longer pauses (e.g. a trial
    # re-started later in the same file) so they do not create empty stretches
    keys = g.index.values
    segs, start = [], 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] - keys[i - 1] > FS * 0.5:
            seg = g.iloc[start:i]
            segs.append(seg.reindex(np.arange(keys[start], keys[i - 1] + 1))[CHANNELS].values)
            start = i
    return np.vstack(segs)


def load(root: str):
    """Yield dicts(rec_id, subject, label, X) ; label 1 = ASD."""
    meta = pd.read_csv(os.path.join(root, "Metadata_Participants.csv"))
    lab = dict(zip(meta.ParticipantID.astype(str), (meta.Class == "ASD").astype(int)))
    files = sorted(glob.glob(os.path.join(root, "Eye-tracking Output", "*.csv")),
                   key=lambda x: int(os.path.basename(x)[:-4]))
    for f in files:
        exp = os.path.basename(f)[:-4]
        d = pd.read_csv(f, usecols=lambda c: c in USECOLS, low_memory=False)
        d["Participant"] = d["Participant"].astype(str)
        d = d[d["Participant"].isin(lab.keys())]
        d = d[d["Category Right"].astype(str) != "Separator"]
        for pid, dp in d.groupby("Participant"):
            parts = [_bin_trial(dt.sort_values("RecordingTime [ms]"))
                     for _, dt in dp.groupby("Trial") if len(dt) > 10]
            if not parts:
                continue
            X = np.vstack(parts)
            yield dict(rec_id=f"p{pid}_e{exp}", subject=pid, unit=pid, label=lab[pid],
                       experiment=exp, X=X)
