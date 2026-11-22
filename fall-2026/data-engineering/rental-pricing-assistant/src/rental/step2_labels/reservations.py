"""Turn reservations into one row per night they cover.

A reservation from 10 to 13 November covers the nights of 10, 11 and 12 November (the check-out
day is not a night of the stay). The label check in labels.py needs this "one row per night"
form, so it can match a taken night with the booking that took it.
"""
from datetime import date

import numpy as np
import pandas as pd


def reservation_nights(res: pd.DataFrame, start: date, end: date, created_until: date) -> pd.DataFrame:
    """Nights between `start` and `end` covered by reservations created on or before `created_until`."""
    # 1. Keep the reservations that existed on `created_until` and overlap the window.
    visible = res[res["created_at"] < pd.Timestamp(created_until) + pd.Timedelta(days=1)]
    visible = visible[(visible["check_out"] > pd.Timestamp(start)) & (visible["check_in"] <= pd.Timestamp(end))]
    if visible.empty:
        return pd.DataFrame(columns=["reservation_id", "listing_id", "night", "created_date", "status_group"])

    # 2. Repeat each reservation once per night of its stay, then add 0, 1, 2... days to check-in.
    nights_per_stay = (visible["check_out"] - visible["check_in"]).dt.days.to_numpy()
    rows = visible.loc[visible.index.repeat(nights_per_stay)].reset_index(drop=True)
    day_number = np.concatenate([np.arange(n) for n in nights_per_stay])
    rows["night"] = rows["check_in"] + pd.to_timedelta(day_number, unit="D")

    # 3. Keep only the nights inside the window, with the day the booking was created.
    rows = rows[(rows["night"] >= pd.Timestamp(start)) & (rows["night"] <= pd.Timestamp(end))]
    rows["created_date"] = rows["created_at"].dt.normalize()
    out = rows[["reservation_id", "listing_id", "night", "created_date", "status_group"]].copy()
    out["listing_id"] = out["listing_id"].astype(str)
    out["night"] = out["night"].astype("datetime64[ns]")
    out["created_date"] = out["created_date"].astype("datetime64[ns]")
    return out.reset_index(drop=True)
