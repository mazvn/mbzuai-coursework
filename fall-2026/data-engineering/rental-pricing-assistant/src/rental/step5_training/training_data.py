"""Training examples: the features of day D joined with the labels of day D.

Each set (train, val, test) is written once as plain arrays in work/training/<run>/<set>/:
  X.npy   base features, float32, columns in feature_columns(cfg) order
  p.npy   log_price_ratio, float32 (kept apart: it enters the model through the price term)
  y.npy   label, float32
  meta.parquet  keys and columns needed for evaluation, not model inputs
The Dataset then reads batches from these files on disk instead of holding them in memory.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rental.step0_setup import io
from rental.step3_features.features import PRICE_FEATURE, feature_columns
from rental.step5_training.split import is_holdout

KEYS = ["listing_id", "snapshot_date", "night"]
META = KEYS + ["lead", "price_eur", "ref_price_eur", "area_ref_price_eur", "area_rate", "label_res"]


def examples(cfg, days) -> pd.DataFrame:
    """Labelled rows of the given days (features joined to labels on the same day and night)."""
    frames = []
    for d in days:
        f = io.read_partition(cfg, "features", d)
        lab = io.read_partition(cfg, "labels", d)
        if f is None or lab is None:
            continue
        m = f.merge(lab[KEYS + ["label", "label_res"]], on=KEYS, how="inner", validate="one_to_one")
        frames.append(m[m["label"].notna()])
    if not frames:
        raise ValueError("no labelled examples for these days")
    out = pd.concat(frames, ignore_index=True)
    held = {l: is_holdout(l, cfg) for l in out["listing_id"].unique()}
    out["holdout"] = out["listing_id"].map(held).astype(bool)
    return out


def write_arrays(df: pd.DataFrame, folder: Path, cfg) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "X.npy", df[feature_columns(cfg)].to_numpy(dtype=np.float32))
    np.save(folder / "p.npy", df[PRICE_FEATURE].to_numpy(dtype=np.float32))
    np.save(folder / "y.npy", df["label"].to_numpy(dtype=np.float32))
    io.write_parquet(df[META + ["holdout"]].reset_index(drop=True), folder / "meta.parquet")
    info = {"rows": int(len(df)), "positive_rate": round(float(df["label"].mean()), 4),
            "listings": int(df["listing_id"].nunique())}
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    return info


def build_sets(cfg, split, folder: Path) -> dict:
    """train and val: without the held-out listings."""
    info = {}
    for name, days in [("train", split.train), ("val", split.val), ("test", split.test)]:
        if not days:
            continue
        df = examples(cfg, days)
        if name != "test":
            df = df[~df["holdout"]]
        info[name] = write_arrays(df, folder / name, cfg)
    return info


def load_arrays(folder: Path, mmap: bool = True):
    mode = "r" if mmap else None
    return (np.load(folder / "X.npy", mmap_mode=mode), np.load(folder / "p.npy", mmap_mode=mode),
            np.load(folder / "y.npy", mmap_mode=mode), io.read_parquet(folder / "meta.parquet"))
