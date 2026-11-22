"""Cleaning. Every function returns the clean table and a log: one entry per step,
each counting exactly one kind of row."""
import re

import numpy as np
import pandas as pd


def _log(log, table, step, rows, detail):
    # One line of the cleaning log: which table, which step, how many rows it affected, and why.
    log.append({"table": table, "step": step, "rows": int(rows), "detail": detail})


def to_day(s: pd.Series) -> pd.Series:
    """Dates and timestamps -> midnight datetime64, the one date type used everywhere."""
    return pd.to_datetime(s).dt.normalize().astype("datetime64[ns]")


# snapshots: one day at a time
def clean_snapshot_day(raw: pd.DataFrame, cfg) -> tuple[pd.DataFrame, list]:
    log, t = [], "snapshots"
    df = raw.copy()

    # 1. Give every column one clear type. "available" becomes True / False / empty, so an empty
    #    value stays empty instead of silently becoming False. A price that is not a number
    #    becomes empty. Currency codes are trimmed and upper-cased ("eur " -> "EUR").
    df["snapshot_date"] = to_day(df["snapshot_date"])
    df["night"] = to_day(df["night"])
    df["available"] = df["available"].astype("boolean")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce").astype("float64")
    df["min_stay"] = pd.to_numeric(df["min_stay"], errors="coerce").astype("float64")
    df["currency"] = df["currency"].astype("string").str.strip().str.upper()

    # 2. Rows exported twice: keep one copy.
    n = len(df)
    df = df.drop_duplicates()
    _log(log, t, "exact duplicate rows removed", n - len(df), "the same row exported twice")

    # 3. The same listing, day and night twice with different values: keep the first after sorting.
    key = ["listing_id", "snapshot_date", "night"]
    n = len(df)
    df = df.sort_values(key + ["available", "rate"], na_position="last").drop_duplicates(key, keep="first")
    _log(log, t, "conflicting duplicates removed", n - len(df),
         "same listing, day and night with different values; the first after sorting is kept")

    # 4. Days ahead ("lead"), and remove nights in the past or more than 59 days ahead.
    df["lead"] = (df["night"] - df["snapshot_date"]).dt.days.astype("int64")
    n = len(df)
    df = df[(df["lead"] >= 0) & (df["lead"] <= cfg.data["max_lead"])]
    _log(log, t, "nights outside 0-59 days removed", n - len(df), "a snapshot covers the next 60 nights")

    # 5. A listing has one currency; rows of unavailable nights often leave it empty, so fill it
    #    from the same listing's other rows.
    known = df.dropna(subset=["currency"]).groupby("listing_id")["currency"].first()
    missing = df["currency"].isna()
    df.loc[missing, "currency"] = df.loc[missing, "listing_id"].map(known)
    _log(log, t, "currency filled from the listing", (missing & df["currency"].notna()).sum(),
         "empty currency on a row of a listing whose other rows name it")

    # 6. The price in euros, so prices in different currencies can be compared. A price of 0 or
    #    less, or above the limit in the settings, is impossible and becomes empty.
    fx = df["currency"].map(lambda c: cfg.to_eur(c) if isinstance(c, str) else None).astype("float64")
    df["rate_eur"] = df["rate"] * fx
    bad = df["rate"].notna() & ((df["rate"] <= 0) | (df["rate_eur"] > cfg.clean["max_rate_eur"]))
    df.loc[bad, ["rate", "rate_eur"]] = np.nan
    _log(log, t, "impossible rates set to empty", bad.sum(), f"rate <= 0 or above {cfg.clean['max_rate_eur']} EUR")

    # 7. Counted but not changed: rows whose availability is unknown, and free nights without a price.
    _log(log, t, "rows with unknown availability (kept, not used as open)", df["available"].isna().sum(),
         "available is empty; such a night is neither a candidate nor evidence")
    _log(log, t, "open nights without a rate (kept, price unknown)",
         (df["available"].eq(True).fillna(False) & df["rate"].isna()).sum(), "the calendar shows the night open with no price")

    cols = ["listing_id", "host_id", "snapshot_date", "night", "lead", "available",
            "rate", "currency", "rate_eur", "min_stay"]
    return df[cols].sort_values(["listing_id", "night"]).reset_index(drop=True), log


# reservations: the full export, filtered by created_at when used
def clean_reservations(raw: pd.DataFrame, cfg, listing_currency: pd.Series) -> tuple[pd.DataFrame, list]:
    log, t, c = [], "reservations", cfg.clean
    df = raw.copy()
    # 1. Dates as dates.
    df["check_in"] = to_day(df["check_in"])
    df["check_out"] = to_day(df["check_out"])
    df["created_at"] = pd.to_datetime(df["created_at"]).astype("datetime64[ns]")

    # 2. 15 statuses grouped into five: booked, cancelled, blocked, not a booking, unknown
    #    (the groups are listed in the settings).
    status = df["status"].astype("string").str.strip().str.upper()
    groups = {s: g for g, members in c["status_groups"].items() for s in members}
    df["status"] = status
    df["status_group"] = status.map(groups).fillna("unknown")
    _log(log, t, "status grouped as unknown", (df["status_group"] == "unknown").sum(),
         "status empty or UNKNOWN")

    # 3. The same channel written in several ways ("airbnb", "AIRBNB") becomes one name.
    channel = df["channel"].astype("string").fillna("").str.strip().str.upper()
    aliases = {k.upper(): v for k, v in c["channel_aliases"].items()}
    renamed = channel.isin(list(aliases)) | (channel != df["channel"].astype("string").fillna(""))
    df["channel"] = channel.replace(aliases)
    _log(log, t, "channel names unified", renamed.sum(), "case, spelling and blanks (airbnb -> AIRBNB, BOOKING -> BOOKING_COM)")

    # 4. A missing or "unknown" currency is filled from the listing's calendar.
    cur = df["currency"].astype("string").str.strip().str.upper()
    cur = cur.where(cur != "UNKNOWN")
    filled = cur.isna() & df["listing_id"].map(listing_currency).notna()
    df["currency"] = cur.fillna(df["listing_id"].map(listing_currency))
    _log(log, t, "currency filled from the listing's calendar", filled.sum(), "currency empty or 'unknown'")

    # 5. Impossible stays are removed: zero nights, longer than a year, or check-in years ahead.
    nights = (df["check_out"] - df["check_in"]).dt.days
    drop_short = nights <= 0
    drop_long = nights > c["max_stay_nights"]
    limit = pd.Timestamp(cfg.last_day) + pd.Timedelta(days=c["max_check_in_after_last_day_days"])
    drop_far = df["check_in"] > limit
    for mask, step in [(drop_short, "stays of zero or negative nights removed"),
                       (drop_long & ~drop_short, f"stays longer than {c['max_stay_nights']} nights removed"),
                       (drop_far & ~drop_short & ~drop_long, "check-ins more than two years after the data removed")]:
        _log(log, t, step, mask.sum(), "impossible dates")
    df = df[~(drop_short | drop_long | drop_far)].copy()
    df["nights"] = (df["check_out"] - df["check_in"]).dt.days

    # 6. The same reservation saved twice under two ids: keep one.
    n = len(df)
    df = df.sort_values("reservation_id").drop_duplicates(
        [col for col in df.columns if col != "reservation_id"], keep="first")
    _log(log, t, "duplicate reservations under another id removed", n - len(df),
         "every field equal except reservation_id")
    return df.reset_index(drop=True), log


# listings
def _kind(text) -> str:
    t = re.sub(r"[_/]", " ", str(text).lower())
    if "entire" in t:
        return "entire"
    if "private room" in t:
        return "private"
    if "shared" in t or "hotel" in t:
        return "other"
    return "unknown"


def clean_listings(raw: pd.DataFrame, cfg) -> tuple[pd.DataFrame, list]:
    log, t = [], "listings"
    df = raw.copy()
    # 1. Country in one spelling; a missing country is kept and later grouped as "other".
    df["country"] = df["country"].astype("string").str.strip().str.lower().replace("", pd.NA)
    _log(log, t, "country missing", df["country"].isna().sum(), "kept; grouped as other")

    # 2. Capacity is text like "4 maximum": keep the number. Zero guests is impossible: empty.
    df["capacity"] = pd.to_numeric(df["capacity"].astype("string").str.extract(r"(\d+)")[0], errors="coerce")
    _log(log, t, "capacity unreadable", df["capacity"].isna().sum(), "text like '4 maximum' parsed to a number")
    zero = df["capacity"].le(0).fillna(False)
    df.loc[zero, "capacity"] = np.nan
    _log(log, t, "capacity of zero set to empty", zero.sum(), "a listing cannot accept zero guests")

    # 3. The property type, written in many ways, becomes entire home / private room / other,
    #    and the number of bedrooms is read from the same text.
    df["kind"] = df["listing_type"].map(_kind)
    _log(log, t, "property kind unknown", (df["kind"] == "unknown").sum(),
         "eight spellings of the same types unified; 'Bedrooms: 2 ...' alone gives no kind")
    df["bedrooms"] = pd.to_numeric(
        df["listing_type"].astype("string").str.extract(r"Bedrooms:\s*(\d+)")[0], errors="coerce")

    # 4. The number of amenities listed.
    if "amenities" in df.columns:
        df["amenities_count"] = df["amenities"].map(
            lambda a: float(len(a)) if a is not None and not isinstance(a, float) else np.nan)
    else:
        df["amenities_count"] = np.nan
    cols = ["listing_id", "host_id", "country", "area", "latitude", "longitude",
            "capacity", "bedrooms", "kind", "amenities_count"]
    return df[cols].reset_index(drop=True), log
