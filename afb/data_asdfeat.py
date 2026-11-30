"""Loader for ASD-FEAT (Liaqat et al., 2026; Zenodo 10.5281/zenodo.22261227).

Per-frame OpenFace/Gaze360 features at 30 Hz are converted into 29 behavioural
channels in three modalities and down-sampled to 15 Hz. Expert behaviour labels
(look_face, smile, ...) are NOT used as model inputs.

head  (6): roll, yaw proxy, pitch proxy, log face scale, face centre x, y
gaze  (3): Gaze360 3D gaze direction (gaze0, gaze1, gaze2)
face (20): eye aspect ratio, mouth aspect ratio, facial asymmetry, 17 AU intensities
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

FS_IN, DS = 30.0, 2           # 30 Hz -> 15 Hz
FS = FS_IN / DS
AU_R = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU12", "AU14",
        "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU45"]
HEAD = ["roll", "yaw", "pitch", "log_scale", "cx", "cy"]
GAZE = ["gaze0", "gaze1", "gaze2"]
FACE = ["ear", "mar", "asym"] + [a + "_r" for a in AU_R]
CHANNELS = HEAD + GAZE + FACE
MODALITY = {**{c: "head" for c in HEAD}, **{c: "gaze" for c in GAZE}, **{c: "face" for c in FACE}}

# Exploratory extension (added after the pre-specified analysis, reported separately):
# social-gaze geometry = cosine between the child's image-plane gaze direction and the
# direction from the child's face to the interacting adult's head box. The sign convention
# (-gaze0, -gaze1) was chosen because it is the one of four under which this cosine
# agrees with the expert frame-level look_face code (frame AUC 0.70 on 60 sessions);
# look_face itself is never used as a model input.
SOCIAL = os.environ.get("AFB_SOCIAL", "0") == "1"
if SOCIAL:
    CHANNELS = CHANNELS + ["gaze_adult_cos"]
    MODALITY = {**MODALITY, "gaze_adult_cos": "social"}

LMK = list(range(68))
COLS = (["C_ confidence", "C_ success"] + [f"C_ x_{i}" for i in LMK] + [f"C_ y_{i}" for i in LMK]
        + [f"C_ {a}_r" for a in AU_R] + GAZE + ["tl_x", "tl_y", "br_x", "br_y"])
# mirror pairs (left, right) of the 68-point iBUG scheme used for asymmetry
MIRROR = [(0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9), (17, 26), (18, 25),
          (19, 24), (20, 23), (21, 22), (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
          (31, 35), (32, 34), (48, 54), (49, 53), (50, 52), (59, 55), (58, 56), (60, 64), (61, 63),
          (67, 65)]


def _ear(x, y, idx):
    p = lambda k: np.c_[x[:, idx[k]], y[:, idx[k]]]  # noqa: E731
    d = lambda a, b: np.linalg.norm(p(a) - p(b), axis=1)  # noqa: E731
    return (d(1, 5) + d(2, 4)) / (2 * d(0, 3) + 1e-6)


def frame_channels(df: pd.DataFrame) -> np.ndarray:
    x = df[[f"C_ x_{i}" for i in LMK]].values.astype(float)
    y = df[[f"C_ y_{i}" for i in LMK]].values.astype(float)
    ok = (df["C_ success"].values == 1) & (df["C_ confidence"].values >= 0.5)
    iod = np.hypot(x[:, 45] - x[:, 36], y[:, 45] - y[:, 36]) + 1e-6
    roll = np.arctan2(y[:, 45] - y[:, 36], x[:, 45] - x[:, 36])
    width = x[:, 16] - x[:, 0]
    yaw = ((x[:, 30] - x[:, 0]) - (x[:, 16] - x[:, 30])) / (np.abs(width) + 1e-6)
    eye_y = (y[:, 36] + y[:, 45]) / 2
    pitch = (y[:, 30] - eye_y) / (y[:, 8] - eye_y + 1e-6)
    cx, cy = x[:, 27:36].mean(1), y[:, 27:36].mean(1)
    ear = (_ear(x, y, [36, 37, 38, 39, 40, 41]) + _ear(x, y, [42, 43, 44, 45, 46, 47])) / 2
    mar = np.hypot(x[:, 62] - x[:, 66], y[:, 62] - y[:, 66]) / (np.hypot(x[:, 60] - x[:, 64], y[:, 60] - y[:, 64]) + 1e-6)
    # asymmetry: reflect right-side points about the midline (nose bridge 27-30 line)
    mx = x[:, 27:31].mean(1, keepdims=True)
    L = np.array([a for a, _ in MIRROR])
    R = np.array([b for _, b in MIRROR])
    asym = (np.hypot((mx - x[:, L]) - (x[:, R] - mx), y[:, L] - y[:, R]).mean(1)) / iod
    au = df[[f"C_ {a}_r" for a in AU_R]].values.astype(float)
    g = df[GAZE].values.astype(float)
    yaw = np.clip(yaw, -1, 1)
    pitch = np.clip(pitch, -0.5, 1.5)
    asym = np.clip(asym, 0, 3)
    X = np.c_[roll, yaw, pitch, np.log(iod), cx, cy, g, ear, mar, asym, au]
    if SOCIAL:
        ax = (df["tl_x"].values + df["br_x"].values) / 2 - cx
        ay = (df["tl_y"].values + df["br_y"].values) / 2 - cy
        gx, gy = -g[:, 0], -g[:, 1]
        cos = (gx * ax + gy * ay) / (np.sqrt((gx ** 2 + gy ** 2) * (ax ** 2 + ay ** 2)) + 1e-9)
        X = np.c_[X, cos]
    X[~ok] = np.nan
    # down-sample by block-averaging
    T = (len(X) // DS) * DS
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = np.nanmean(X[:T].reshape(-1, DS, X.shape[1]), axis=1)
    return X


def read_recording(path: str) -> np.ndarray:
    df = pd.read_parquet(path, columns=COLS)
    return frame_channels(df)


def labels(root: str) -> pd.DataFrame:
    s = pd.read_csv(os.path.join(root, "labels", "session_labels.csv"))
    subj = pd.read_csv(os.path.join(root, "labels", "subject_labels.csv"))
    s["stem"] = s.filename.str.replace(".csv", "", regex=False)
    s = s.merge(subj[["sub_id", "visit", "asd_36"]], on=["sub_id", "visit"], how="left")
    s["y_visit"] = (s.asd_longitudinal == "ASD").astype(int)
    s["y_36"] = (s.asd_36 == "ASD").astype(int)
    s["partner"] = s.stem.str.split("_").str[-1]
    return s
