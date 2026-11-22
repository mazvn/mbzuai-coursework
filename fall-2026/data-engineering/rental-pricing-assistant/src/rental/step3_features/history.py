"""Each listing's history, kept as small daily sums that are added up when needed.

Each day writes two small tables of counts and sums per listing:
  price_agg/date=D   n_price, sum_log_price, min and max log price, from the open priced nights of D
  label_agg/date=D   n_lab, pos_lab           from the labels of day D (written once they mature)
Sums from separate days simply add up, so the history "as of D" is a sum over a range of
partitions: no rescan of raw data, and rebuilding day D never touches other days.
"""
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from rental.step0_setup import io
from rental.step2_labels.labels import is_true


def price_aggregate(snap_day: pd.DataFrame) -> pd.DataFrame:
    priced = snap_day[is_true(snap_day["available"]) & snap_day["rate_eur"].notna()]
    return (priced.assign(log_price=np.log(priced["rate_eur"]))
            .groupby("listing_id", as_index=False)
            .agg(n_price=("log_price", "size"), sum_log_price=("log_price", "sum"),
                 min_log_price=("log_price", "min"), max_log_price=("log_price", "max")))


def label_aggregate(labels: pd.DataFrame) -> pd.DataFrame:
    known = labels[labels["label"].notna()]
    return (known.groupby("listing_id", as_index=False)
            .agg(n_lab=("label", "size"), pos_lab=("label", "sum")))


@dataclass
class History:
    """What the system knows about every listing and area on day `day`."""
    day: date
    listing: pd.DataFrame       # index listing_id: n_price, sum_log_price, n_lab, pos_lab,
                                #   min_log_price, max_log_price (EUR), area
    area: pd.DataFrame          # index area: same sums pooled over the area's listings
    global_n_lab: float
    global_pos_lab: float
    global_n_price: float
    global_sum_log_price: float


def build_history(day: date, price_aggs: pd.DataFrame | None, label_aggs: pd.DataFrame | None,
                  listings: pd.DataFrame) -> History:
    cols = {"n_price": 0.0, "sum_log_price": 0.0, "n_lab": 0.0, "pos_lab": 0.0}
    sums = [f[["listing_id"] + [c for c in cols if c in f.columns]]
            for f in (price_aggs, label_aggs) if f is not None and not f.empty]
    if sums:
        per = pd.concat(sums, ignore_index=True).groupby("listing_id").sum(numeric_only=True)
    else:
        per = pd.DataFrame(columns=list(cols)).rename_axis("listing_id")
    per = per.reindex(columns=list(cols)).fillna(0.0).astype("float64")
    # lowest and highest price in the window: min and max also merge across days (a median would not)
    if price_aggs is not None and not price_aggs.empty and "min_log_price" in price_aggs.columns:
        rng = price_aggs.groupby("listing_id").agg(min_log_price=("min_log_price", "min"),
                                                   max_log_price=("max_log_price", "max"))
        per = per.join(rng, how="left")
    else:
        per["min_log_price"] = np.nan
        per["max_log_price"] = np.nan
    per["area"] = per.index.map(listings.set_index("listing_id")["area"])
    area = per.dropna(subset=["area"]).groupby("area")[list(cols)].sum()
    return History(day=day, listing=per, area=area,
                   global_n_lab=float(per["n_lab"].sum()), global_pos_lab=float(per["pos_lab"].sum()),
                   global_n_price=float(per["n_price"].sum()), global_sum_log_price=float(per["sum_log_price"].sum()))


def load_history(cfg, day: date, listings: pd.DataFrame) -> History:
    """History as of `day`."""
    window = cfg.features["price_window_days"]
    price_days = [day - timedelta(days=i) for i in range(window - 1, -1, -1)]
    label_until = day - timedelta(days=cfg.label["horizon_days"])
    label_days = [d for d in io.available_days(cfg, "label_agg") if d <= label_until]
    return build_history(day,
                         io.read_partitions(cfg, "price_agg", price_days),
                         io.read_partitions(cfg, "label_agg", label_days),
                         listings)
