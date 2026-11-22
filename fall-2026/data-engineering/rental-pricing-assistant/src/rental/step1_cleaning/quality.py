"""Data validation of one snapshot day: written rules, each compared with an agreed limit.

A day can be
  ok       every rule passes
  partial  fewer listings than usual (e.g. 21 Aug 2026: 64 listings instead of ~990);
           the day is kept, and labels tolerate it, but monitoring reports it
  missing  no rows at all (12 Sep 2026); later steps skip the day
A broken schema stops the pipeline (DataError), so bad data never reaches the model.
"""
from datetime import timedelta

import pandas as pd

REQUIRED = ["listing_id", "host_id", "snapshot_date", "night", "available", "rate", "currency", "min_stay"]


class DataError(Exception):
    """The day's data breaks a rule that must hold; nothing after this step may run."""


def check_schema(raw: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise DataError(f"snapshot columns missing: {missing}")


def check_day(day, raw: pd.DataFrame, clean: pd.DataFrame, recent_listing_counts: list[int], cfg) -> dict:
    """Return the quality report of one day."""
    q = cfg.quality
    report = {"day": day.isoformat(), "raw_rows": int(len(raw)), "clean_rows": int(len(clean))}
    # No rows at all: the day is missing (12 September 2026).
    if len(raw) == 0:
        report["status"] = "missing"
        report["problems"] = ["no snapshot rows for this day"]
        report["warnings"] = []
        return report

    # The file must have every expected column, or nothing after this step can work: stop.
    check_schema(raw)
    problems, warnings = [], []
    listings = int(clean["listing_id"].nunique())
    report["listings"] = listings
    # Partial: fewer than half the usual number of listings (the median of the recent days).
    recent = recent_listing_counts[-q["recent_days"]:]
    if recent:
        typical = float(pd.Series(recent).median())
        report["typical_listings"] = typical
        if listings < q["min_rows_share_of_recent"] * typical:
            problems.append(f"only {listings} listings, typical is {typical:.0f}")

    # Rules the cleaned data must always satisfy; breaking one means a bug, so the run stops.
    wrong_day = (pd.to_datetime(clean["snapshot_date"]) != pd.Timestamp(day)).sum()
    if wrong_day:
        raise DataError(f"{wrong_day} rows belong to another snapshot day")
    if (clean["lead"] < 0).any() or (clean["lead"] > cfg.data["max_lead"]).any():
        raise DataError("lead outside 0-59 after cleaning")
    if clean.duplicated(["listing_id", "night"]).any():
        raise DataError("duplicate listing-night after cleaning")

    # Measurements of the day, saved in its report so anyone can see what the data looked like.
    open_rows = clean["available"].eq(True).fillna(False).astype(bool)
    report.update({
        "duplicate_rows_in_raw": int(raw.duplicated().sum()),
        "unknown_availability_share": round(float(clean["available"].isna().mean()), 4),
        "open_share": round(float(open_rows.mean()), 4),
        "open_without_rate_share": round(float(clean.loc[open_rows, "rate"].isna().mean()), 4)
        if open_rows.any() else None,
        "unknown_currency_rows": int((clean["rate"].notna() & clean["rate_eur"].isna()).sum()),
        "max_nights_per_listing": int(clean.groupby("listing_id").size().max()),
    })
    if report["unknown_currency_rows"]:
        warnings.append(f"{report['unknown_currency_rows']} priced rows in a currency missing from fx_to_eur")
    report["status"] = "partial" if problems else "ok"
    report["problems"] = problems
    report["warnings"] = warnings
    return report


def previous_days(day, n):
    return [day - timedelta(days=i) for i in range(n, 0, -1)]
