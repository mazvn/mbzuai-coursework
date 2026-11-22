"""Features of a (listing, night, price) on snapshot day D, using only what was known on D.

The same `assemble` function builds the training rows (price = the night's own rate) and the
rows of an API request (price = the requested price), so training and serving cannot drift apart.

Each feature and why it should predict a booking:
  lead, log_lead          bookings come in a typical window before the night; the chance changes as it nears
  dow_sin, dow_cos        the night's weekday as a point on a circle, so Sunday sits next to Monday
  weekend_night           Friday and Saturday nights fill differently from weekdays
  fill_next7, fill_next30 share of the listing's coming nights already taken on D: current demand
  calendar_known          0 when the listing's calendar on D is unknown (a new listing in a request)
  prev_taken, next_taken  a night between two taken nights is hard to sell, a night next to one easier
  gap_len                 length of the open run around the night; short gaps rarely fit a stay
  listing_rate            the listing's past booking rate, smoothed toward its area (labels matured by D)
  area_rate               the area's past booking rate, smoothed toward the overall rate
  log_listing_history     how many matured labels the listing has: how much to trust listing_rate
  capacity, bedrooms      size of the property: different guests, different demand
  amenities_count         better equipped listings tend to be booked more
  kind_entire, kind_private  entire homes and rooms serve different guests
  country_*               market-level differences in demand and season
  listing_known           0 for a listing missing from the listings table
  has_price               0 when the calendar shows no price for the night
  ref_from_area, ref_from_global  the typical price came from the area or all listings, not the listing
  log_price_ratio         log of price / the listing's typical price: cheaper than usual should help.
                          It enters the model only through a term whose sign is forced negative.
"""
import numpy as np
import pandas as pd

from rental.step2_labels.labels import is_false, is_true

BASE_FEATURES = [
    "lead", "log_lead", "dow_sin", "dow_cos", "weekend_night",
    "fill_next7", "fill_next30", "calendar_known", "prev_taken", "next_taken", "gap_len",
    "listing_rate", "area_rate", "log_listing_history",
    "capacity", "bedrooms", "amenities_count", "kind_entire", "kind_private",
    "listing_known", "has_price", "ref_from_area", "ref_from_global",
]
PRICE_FEATURE = "log_price_ratio"


def country_columns(cfg) -> list[str]:
    return [f"country_{c.replace(' ', '_')}" for c in cfg.features["countries"]] + ["country_other"]


def feature_columns(cfg) -> list[str]:
    """Inputs of the base network, in a fixed order."""
    return BASE_FEATURES + country_columns(cfg)


# calendar context on day D
def calendar_context(snap_day: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per listing: how full the coming nights are. Per listing-night: neighbours and open run."""
    f = cfg.features
    s = snap_day[["listing_id", "night", "lead", "available", "rate_eur"]].copy()
    s["taken"] = is_false(s["available"]).astype(float)
    s["known"] = s["available"].notna()

    def fill(max_lead):
        w = s[s["known"] & s["lead"].between(1, max_lead)]
        return w.groupby("listing_id")["taken"].mean()

    per_listing = pd.DataFrame({"fill_next7": fill(7), "fill_next30": fill(30)})

    state = np.where(is_true(s["available"]), 0.0, np.where(s["taken"] == 1.0, 1.0, f["unknown_neighbour"]))
    lookup = pd.Series(state, index=pd.MultiIndex.from_frame(s[["listing_id", "night"]]))

    def neighbour(shift_days):
        idx = pd.MultiIndex.from_arrays([s["listing_id"], s["night"] + pd.Timedelta(days=shift_days)])
        return lookup.reindex(idx).fillna(f["unknown_neighbour"]).to_numpy()

    s["prev_taken"] = neighbour(-1)
    s["next_taken"] = neighbour(+1)

    # open runs: consecutive dates of open nights within a listing
    s = s.sort_values(["listing_id", "night"])
    is_open = is_true(s["available"])
    new_run = (~is_open) | (s["listing_id"] != s["listing_id"].shift()) | \
              ((s["night"] - s["night"].shift()).dt.days != 1) | (~is_open.shift(fill_value=False))
    run_id = new_run.cumsum()
    run_len = s.groupby(run_id)["night"].transform("size")
    s["gap_len"] = np.where(is_open, np.minimum(run_len, f["gap_cap"]), 0).astype(float)
    per_night = s[["listing_id", "night", "available", "rate_eur", "prev_taken", "next_taken", "gap_len"]]
    return per_listing, per_night


# assembly
def assemble(rows: pd.DataFrame, day, per_listing: pd.DataFrame, per_night: pd.DataFrame,
             listings: pd.DataFrame, history, cfg) -> pd.DataFrame:
    """rows: listing_id, night, price_eur (NaN = unknown). Returns rows + every feature column."""
    f = cfg.features
    D = pd.Timestamp(day)
    out = rows[["listing_id", "night", "price_eur"]].copy()
    out["snapshot_date"] = D

    # Time: how many days ahead, and which weekday (as a point on a circle, so Sunday is next to Monday).
    out["lead"] = (out["night"] - D).dt.days.astype(float)
    out["log_lead"] = np.log1p(out["lead"].clip(lower=0))
    dow = out["night"].dt.day_of_week
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["weekend_night"] = dow.isin([4, 5]).astype(float)

    # The listing's calendar on day D: how full it is, and whether the neighbouring nights are taken.
    # A listing not in the day's snapshot gets neutral default values (settings: default_fill, unknown_neighbour).
    out = out.merge(per_listing, left_on="listing_id", right_index=True, how="left")
    out["calendar_known"] = out["fill_next30"].notna().astype(float)
    out["fill_next7"] = out["fill_next7"].fillna(out["fill_next30"]).fillna(f["default_fill"])
    out["fill_next30"] = out["fill_next30"].fillna(f["default_fill"])
    out = out.merge(per_night[["listing_id", "night", "prev_taken", "next_taken", "gap_len"]],
                    on=["listing_id", "night"], how="left")
    out["prev_taken"] = out["prev_taken"].fillna(f["unknown_neighbour"])
    out["next_taken"] = out["next_taken"].fillna(f["unknown_neighbour"])
    out["gap_len"] = out["gap_len"].fillna(0.0)

    # The apartment itself: size, amenities, kind, country. A missing value gets the median of all listings.
    info = listings.set_index("listing_id")
    out["listing_known"] = out["listing_id"].isin(info.index).astype(float)
    for col in ["capacity", "bedrooms", "amenities_count"]:
        out[col] = out["listing_id"].map(info[col]).astype(float).fillna(float(info[col].median()))
    kind = out["listing_id"].map(info["kind"]).astype(object)
    out["kind_entire"] = (kind == "entire").astype(float)
    out["kind_private"] = (kind == "private").astype(float)
    country = out["listing_id"].map(info["country"]).astype(object).where(lambda c: c.notna(), None)
    named = list(f["countries"])
    for c, col in zip(named, country_columns(cfg)[:-1]):
        out[col] = country.eq(c).fillna(False).astype(float)
    out["country_other"] = (~country.isin(named).fillna(False)).astype(float)
    area = out["listing_id"].map(info["area"])

    # History: how often the area and the listing were booked before, from labels known by day D only.
    # With few past nights, the listing's rate is pulled toward its area's (smoothing_m in the settings).
    m = f["smoothing_m"]
    g = (history.global_pos_lab / history.global_n_lab) if history.global_n_lab > 0 else f["prior_booking_rate"]
    a_n = area.map(history.area["n_lab"]).fillna(0.0)
    a_pos = area.map(history.area["pos_lab"]).fillna(0.0)
    out["area_rate"] = ((a_pos + m * g) / (a_n + m)).to_numpy()
    l_n = out["listing_id"].map(history.listing["n_lab"]).fillna(0.0)
    l_pos = out["listing_id"].map(history.listing["pos_lab"]).fillna(0.0)
    out["listing_rate"] = (l_pos + m * out["area_rate"]) / (l_n + m)
    out["log_listing_history"] = np.log1p(l_n)

    # Price compared with the listing's usual price over the last 28 days (or its area's, or everyone's).
    l_np = out["listing_id"].map(history.listing["n_price"]).fillna(0.0)
    l_sum = out["listing_id"].map(history.listing["sum_log_price"]).fillna(0.0)
    a_np = area.map(history.area["n_price"]).fillna(0.0)
    a_sum = area.map(history.area["sum_log_price"]).fillna(0.0)
    g_log = history.global_sum_log_price / history.global_n_price if history.global_n_price > 0 else np.nan
    own = np.where(l_np > 0, l_sum / l_np.where(l_np > 0, 1), np.nan)
    from_area = np.where(a_np > 0, a_sum / a_np.where(a_np > 0, 1), np.nan)
    ref_log = np.where(~np.isnan(own), own, np.where(~np.isnan(from_area), from_area, g_log))
    out["ref_from_area"] = (np.isnan(own) & ~np.isnan(from_area)).astype(float)
    out["ref_from_global"] = (np.isnan(own) & np.isnan(from_area)).astype(float)
    out["ref_price_eur"] = np.exp(ref_log)
    # kept (not a model input) to evaluate listings as if unseen: their price compared with the area
    out["area_ref_price_eur"] = np.exp(np.where(~np.isnan(from_area), from_area, g_log))
    has_price = out["price_eur"].notna() & (out["price_eur"] > 0) & ~np.isnan(ref_log)
    ratio = np.log(out["price_eur"].where(has_price, 1.0)) - np.where(has_price, ref_log, 0.0)
    clip = f["price_ratio_clip"]
    out[PRICE_FEATURE] = np.where(has_price, np.clip(ratio, -clip, clip), 0.0)
    out["has_price"] = has_price.astype(float)

    cols = feature_columns(cfg)
    bad = out[cols + [PRICE_FEATURE]].isna().sum()
    assert bad.sum() == 0, f"features with empty values: {bad[bad > 0].to_dict()}"
    return out
