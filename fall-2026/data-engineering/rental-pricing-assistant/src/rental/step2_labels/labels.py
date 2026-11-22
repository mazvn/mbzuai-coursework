"""The label: was an open night taken within the next seven days?

For a listing, a snapshot day D and a night n that is open on D (1 to 59 days ahead):
  window end   E = min(D + 7, n)          after night n has passed, its fate is settled
  label = 1    n is seen as taken in any snapshot after D up to E
  label = 0    n is never seen taken, and is seen open on E or the day before
               (one missing snapshot day is tolerated, e.g. 12 Sep 2026)
  label = NaN  otherwise: we cannot tell (the listing vanished from the snapshots)
A label for day D can only be computed once the snapshot of D + 7 has arrived: label delay.

label_res is the stricter check: 1 only when a reservation that covers the night was created
between D and the day the night was first seen taken. It separates bookings from hosts
blocking nights; it is a check, not the training label, because reservations are missing
for many listings.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

KEY = ["listing_id", "night"]


def is_true(s: pd.Series) -> pd.Series:
    """True where the value is True; an unknown (NA) value is not True."""
    return s.eq(True).fillna(False).astype(bool)


def is_false(s: pd.Series) -> pd.Series:
    """True where the value is False; an unknown (NA) value is not False."""
    return s.eq(False).fillna(False).astype(bool)


def candidates(snap_day: pd.DataFrame, cfg) -> pd.DataFrame:
    """Open nights of one cleaned snapshot day: the rows we predict for and label."""
    mask = is_true(snap_day["available"]) & snap_day["lead"].between(cfg.data["min_lead"], cfg.data["max_lead"])
    return snap_day.loc[mask, ["listing_id", "snapshot_date", "night", "lead"]].reset_index(drop=True)


def make_labels(day: date, snap_day: pd.DataFrame, later: pd.DataFrame | None, cfg) -> pd.DataFrame:
    """`later` holds the cleaned snapshots of the days after `day`, up to day + horizon."""
    horizon = cfg.label["horizon_days"]
    tol = cfg.label["end_tolerance_days"]
    D = pd.Timestamp(day)
    cand = candidates(snap_day, cfg)
    cand["window_end"] = cand["night"].clip(upper=D + pd.Timedelta(days=horizon))

    if later is None or later.empty:
        out = cand.assign(first_taken_day=pd.NaT, last_open_day=pd.NaT)
        out[["first_taken_day", "last_open_day"]] = out[["first_taken_day", "last_open_day"]].astype("datetime64[ns]")
    else:
        obs = later.loc[(later["snapshot_date"] > D) & (later["snapshot_date"] <= D + pd.Timedelta(days=horizon)),
                        KEY + ["snapshot_date", "available"]]
        obs = obs.merge(cand[KEY + ["window_end"]], on=KEY, how="inner")
        obs = obs[obs["snapshot_date"] <= obs["window_end"]]
        first_taken = obs[is_false(obs["available"])].groupby(KEY)["snapshot_date"].min().rename("first_taken_day")
        last_open = obs[is_true(obs["available"])].groupby(KEY)["snapshot_date"].max().rename("last_open_day")
        out = cand.merge(first_taken, on=KEY, how="left").merge(last_open, on=KEY, how="left")

    needed = (out["window_end"] - pd.Timedelta(days=tol)).clip(lower=D + pd.Timedelta(days=1))
    seen_open_at_end = out["last_open_day"].notna() & (out["last_open_day"] >= needed)
    out["label"] = np.where(out["first_taken_day"].notna(), 1.0, np.where(seen_open_at_end, 0.0, np.nan))
    assert not out.duplicated(KEY).any(), "label grain broken: one row per listing and night expected"
    return out


def confirm_with_reservations(labels: pd.DataFrame, res_nights: pd.DataFrame, cfg) -> pd.DataFrame:
    """Add label_res (see module docstring). res_nights: one row per reservation-night."""
    out = labels.copy()
    taken = out[out["label"] == 1][KEY + ["snapshot_date", "first_taken_day"]]
    rn = res_nights[res_nights["status_group"].isin(cfg.label["booking_statuses"])]
    pairs = taken.merge(rn[KEY + ["created_date"]], on=KEY, how="inner")      # fan-out on purpose ...
    ok = (pairs["created_date"] >= pairs["snapshot_date"]) & (pairs["created_date"] <= pairs["first_taken_day"])
    matched = pairs[ok].groupby(KEY).size().rename("n_matching")              # ... aggregated back to one row
    out = out.merge(matched, on=KEY, how="left")
    out["label_res"] = np.where(out["label"] == 0, 0.0,
                                np.where((out["label"] == 1) & out["n_matching"].notna(), 1.0, np.nan))
    out = out.drop(columns="n_matching")
    assert len(out) == len(labels), "joining reservations changed the number of label rows"
    return out


def label_day_for(run_day: date, cfg) -> date:
    """On run day T, the labels of day T - horizon have just matured."""
    return run_day - timedelta(days=cfg.label["horizon_days"])
