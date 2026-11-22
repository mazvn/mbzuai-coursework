"""A tiny, deterministic copy of the three raw files, with the same columns and types,
so the tests never need the real data files."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from rental.step0_setup import io

START = date(2026, 8, 15)


def make_raw(n_days: int = 20, n_listings: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    listings = pd.DataFrame({
        "listing_id": [f"L{i:04d}" for i in range(1, n_listings + 1)],
        "host_id": ["H01", "H01", "H02", "H02", "H03", "H03"][:n_listings],
        "country": ["greece", "greece", "new zealand", "united kingdom", "italy", None][:n_listings],
        "area": ["A001", "A001", "A002", "A003", "A004", None][:n_listings],
        "latitude": rng.uniform(30, 50, n_listings).round(2),
        "longitude": rng.uniform(0, 30, n_listings).round(2),
        "capacity": ["4 maximum", "2 maximum", "6 maximum", "0 maximum", "3 maximum", "5 maximum"][:n_listings],
        "listing_type": ["entire_home_or_apt in apartment", "Entire home/apt in apartment",
                         "Private room in house, Bedrooms: 1 Bathrooms: 1 Beds:",
                         "Bedrooms: 2 Bathrooms: 1 Beds:", "Entire home or apartment", "shared room"][:n_listings],
        "amenities": [["wifi", "kitchen"], ["wifi"], ["wifi", "pool", "bbq grill"], [], ["kitchen"], None][:n_listings],
    })
    currency = {"L0001": "EUR", "L0002": "EUR", "L0003": "NZD", "L0004": "GBP", "L0005": "EUR", "L0006": None}

    # each listing-night gets the day on which it is booked (or never)
    nights = [START + timedelta(days=i) for i in range(n_days + 60)]
    booked_on = {}
    for lid in listings["listing_id"]:
        for n in nights:
            if rng.random() < 0.35:
                booked_on[(lid, n)] = n - timedelta(days=int(rng.integers(0, 40)))

    snaps, res = [], []
    for d in range(n_days):
        day = START + timedelta(days=d)
        for lid in listings["listing_id"]:
            for lead in range(60):
                n = day + timedelta(days=lead)
                b = booked_on.get((lid, n))
                available = not (b is not None and b <= day)
                if lid == "L0005" and lead == 3:
                    available = None                       # an unknown availability
                cur = currency[lid] if available else None
                rate = None if (lid == "L0006" or not available) else float(80 + 20 * np.sin(lead) + d)
                snaps.append({"listing_id": lid, "host_id": listings.set_index("listing_id").loc[lid, "host_id"],
                              "snapshot_date": day, "night": n, "available": available, "rate": rate,
                              "currency": cur, "min_stay": None})
    snaps = pd.DataFrame(snaps)
    snaps = pd.concat([snaps, snaps.iloc[:25]], ignore_index=True)   # exported twice, as in the real data

    for i, ((lid, n), b) in enumerate(sorted(booked_on.items())):
        if lid == "L0004":
            continue                                   # a listing whose reservations are missing
        res.append({"reservation_id": f"R{i:06d}", "listing_id": lid, "host_id": "H01",
                    "check_in": datetime.combine(n, datetime.min.time()),
                    "check_out": datetime.combine(n + timedelta(days=1), datetime.min.time()),
                    "status": "CONFIRMED" if i % 7 else "cancelled", "channel": "airbnb" if i % 2 else "AIRBNB",
                    "num_guests": "2", "accommodation_total": 100.0, "guest_total": 110.0,
                    "currency": currency[lid] or "unknown",
                    "created_at": datetime.combine(b - timedelta(days=1), datetime.min.time()) + timedelta(hours=15)})
    res = pd.DataFrame(res)
    return snaps, res, listings


def write_raw(cfg, n_days: int = 20, drop_days=(), until: date | None = None):
    """Write the three raw files into cfg.raw_dir."""
    snaps, res, listings = make_raw(n_days)
    snaps = snaps[~snaps["snapshot_date"].isin(list(drop_days))]
    if until is not None:
        snaps = snaps[snaps["snapshot_date"] <= until]
        res = res[res["created_at"] < datetime.combine(until + timedelta(days=1), datetime.min.time())]
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    io.write_parquet(snaps.reset_index(drop=True), io.raw_path(cfg, "snapshots"))
    io.write_parquet(res.reset_index(drop=True), io.raw_path(cfg, "reservations"))
    io.write_parquet(listings, io.raw_path(cfg, "listings"))
    return snaps, res, listings
