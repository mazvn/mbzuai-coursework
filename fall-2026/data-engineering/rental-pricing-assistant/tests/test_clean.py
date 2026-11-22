"""Cleaning: each rule does what its log line says, and counts one kind of row."""
from datetime import date

import pandas as pd

from rental.step1_cleaning.clean import clean_listings, clean_reservations, clean_snapshot_day
from tests.synthetic import START, make_raw


def test_snapshot_day_is_clean(cfg):
    snaps, _, _ = make_raw(n_days=2)
    raw = snaps[snaps["snapshot_date"] == START]
    clean, log = clean_snapshot_day(raw, cfg)
    steps = {e["step"]: e["rows"] for e in log}
    assert steps["exact duplicate rows removed"] == 25
    assert not clean.duplicated(["listing_id", "night"]).any()
    assert clean["lead"].between(0, 59).all()
    assert clean["currency"].dropna().isin(["EUR", "NZD", "GBP"]).all()
    priced = clean["rate"].notna()
    assert (clean.loc[priced, "rate_eur"] > 0).all()
