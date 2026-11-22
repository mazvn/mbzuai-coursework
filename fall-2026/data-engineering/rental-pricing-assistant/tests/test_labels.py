"""The label rule on tiny calendars where the right answer is known by hand."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from rental.step2_labels.labels import confirm_with_reservations, make_labels

D = date(2026, 9, 1)


def snap(day, rows):
    """rows: (listing, night offset from D, available)."""
    return pd.DataFrame({
        "listing_id": [r[0] for r in rows],
        "snapshot_date": pd.Timestamp(day),
        "night": [pd.Timestamp(D + timedelta(days=r[1])) for r in rows],
        "available": pd.array([r[2] for r in rows], dtype="boolean"),
    }).assign(lead=lambda s: (s["night"] - s["snapshot_date"]).dt.days)


def later(days_rows):
    return pd.concat([snap(D + timedelta(days=k), rows) for k, rows in days_rows.items()], ignore_index=True)


def label_of(out, listing, offset):
    row = out[(out["listing_id"] == listing) & (out["night"] == pd.Timestamp(D + timedelta(days=offset)))]
    return row["label"].iloc[0]


def test_taken_within_window_is_1(cfg):
    day0 = snap(D, [("A", 10, True)])
    out = make_labels(D, day0, later({k: [("A", 10, k < 4)] for k in range(1, 8)}), cfg)
    assert label_of(out, "A", 10) == 1.0
    assert out["first_taken_day"].iloc[0] == pd.Timestamp(D + timedelta(days=4))


def test_open_through_window_is_0(cfg):
    out = make_labels(D, snap(D, [("A", 10, True)]), later({k: [("A", 10, True)] for k in range(1, 8)}), cfg)
    assert label_of(out, "A", 10) == 0.0


def test_listing_vanishing_is_unknown(cfg):
    out = make_labels(D, snap(D, [("A", 10, True)]), later({1: [("A", 10, True)], 2: [("A", 10, True)]}), cfg)
    assert np.isnan(label_of(out, "A", 10))


def test_one_missing_day_at_window_end_is_tolerated(cfg):
    out = make_labels(D, snap(D, [("A", 10, True)]), later({k: [("A", 10, True)] for k in range(1, 7)}), cfg)
    assert label_of(out, "A", 10) == 0.0          # seen open on D+6, D+7 missing
