"""What the service does with a request, apart from running the network.

The network is passed in as `scorer(X, p) -> probabilities`, so this module has no PyTorch in
it: predictor.py plugs in the trained model, tests can plug in a simple stand-in.

A request is answered with the data as known on its snapshot day D: the cleaned snapshot of D
and the state as of D, through the same feature code that built the training rows.
"""
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from rental.step0_setup import io
from rental.step3_features.features import PRICE_FEATURE, assemble, calendar_context, feature_columns
from rental.step2_labels.labels import is_true
from rental.step3_features.history import load_history


class RequestError(ValueError):
    """A request the service refuses, with the HTTP status that says why."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Context:
    """Everything known on one snapshot day."""
    day: date
    snap: pd.DataFrame
    per_listing: pd.DataFrame
    per_night: pd.DataFrame
    history: object
    currency: pd.Series          # listing_id -> currency of its prices
    snapshot_sha256: str         # fingerprint of the day's cleaned snapshot, logged with each answer


class PredictionLog:
    """One JSON line per answer, in work/predictions/date=<UTC day>/log.jsonl."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def write(self, entry: dict) -> None:
        now = datetime.now(timezone.utc)
        path = self.folder / f"date={now.date().isoformat()}" / "log.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps({"logged_at": now.isoformat(), **entry}, default=str) + "\n")

    def find(self, prediction_id: str) -> dict | None:
        for path in sorted(self.folder.glob("date=*/log.jsonl"), reverse=True):
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                if entry.get("prediction_id") == prediction_id:
                    return entry
        return None


class Server:
    def __init__(self, cfg, scorer, model_columns: list[str], version: str, run_id: str | None = None,
                 log: PredictionLog | None = None):
        # The model must have been trained on exactly the inputs this code builds, in the same order.
        if list(model_columns) != feature_columns(cfg):
            raise ValueError("the model was trained on other feature columns than this code builds; "
                             "retrain or use the matching code version")
        self.cfg, self.scorer, self.version, self.run_id = cfg, scorer, version, run_id
        self.listings = io.read_static(cfg, "listings")
        self.log = log or PredictionLog(cfg.work_dir / "predictions")
        self._cache: OrderedDict[date, Context] = OrderedDict()

    # data of a day
    def context(self, day: date) -> Context:
        """Everything known on `day`."""
        if day in self._cache:
            self._cache.move_to_end(day)
            return self._cache[day]
        snap = io.read_partition(self.cfg, "snapshots", day)
        if snap is None:
            raise RequestError(404, f"no snapshot for {day.isoformat()}: the service only answers for "
                                    "snapshot days the pipeline has processed")
        per_listing, per_night = calendar_context(snap, self.cfg)
        currency = snap.dropna(subset=["currency"]).groupby("listing_id")["currency"].first()
        ctx = Context(day, snap, per_listing, per_night, load_history(self.cfg, day, self.listings), currency,
                      io.sha256(io.partition_path(self.cfg, "snapshots", day)))
        self._cache[day] = ctx
        if len(self._cache) > self.cfg.serve["context_cache_days"]:
            self._cache.popitem(last=False)
        return ctx

    # checks
    def check(self, night: date, day: date, price: float | None = None, currency: str | None = None) -> float | None:
        """Refuse what the model cannot answer. Returns the EUR rate of `currency`, if given."""
        lead = (night - day).days
        lo, hi = self.cfg.data["min_lead"], self.cfg.data["max_lead"]
        if not lo <= lead <= hi:
            raise RequestError(422, f"night is {lead} days after the snapshot day; the model covers {lo} to {hi} "
                                    "(tonight cannot be learned from daily snapshots)")
        if price is not None and not price > 0:
            raise RequestError(422, "price must be positive")
        if currency is None:
            return None
        rate = self.cfg.to_eur(currency)
        if rate is None:
            raise RequestError(422, f"unknown currency {currency!r}; known: "
                                    f"{sorted(k for k in self.cfg.fx_to_eur if k != 'as_of')}")
        return rate

    def check_not_taken(self, ctx: Context, listing_id: str, night: date) -> None:
        """A night the calendar already shows as taken has nothing left to book."""
        row = ctx.snap[(ctx.snap["listing_id"] == listing_id) & (ctx.snap["night"] == pd.Timestamp(night))]
        if not row.empty and row["available"].eq(False).fillna(False).iloc[0]:
            raise RequestError(409, f"the night {night.isoformat()} is already taken on {ctx.day.isoformat()}")

    # features and scores
    def features(self, ctx: Context, listing_ids, nights, prices_eur) -> pd.DataFrame:
        rows = pd.DataFrame({"listing_id": [str(l) for l in listing_ids],
                             "night": pd.to_datetime(pd.Series(list(nights))).astype("datetime64[ns]"),
                             "price_eur": np.asarray(prices_eur, dtype="float64")})
        return assemble(rows, ctx.day, ctx.per_listing, ctx.per_night, self.listings, ctx.history, self.cfg)

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        X = feats[feature_columns(self.cfg)].to_numpy(dtype=np.float32)
        p = feats[PRICE_FEATURE].to_numpy(dtype=np.float32)
        return np.asarray(self.scorer(X, p), dtype=np.float64)

    def flags(self, ctx: Context, feats: pd.DataFrame) -> list[dict]:
        state = ctx.per_night.set_index(["listing_id", "night"])["available"]
        keys = pd.MultiIndex.from_frame(feats[["listing_id", "night"]])
        shown = state.reindex(keys)
        out = []
        for i, (_, f) in enumerate(feats.iterrows()):
            out.append({
                "listing_known": bool(f["listing_known"]),
                "calendar_known": bool(f["calendar_known"]),
                "has_booking_history": bool(f["log_listing_history"] > 0),
                "night_open_on_snapshot_day": None if pd.isna(shown.iloc[i]) else bool(shown.iloc[i]),
                "typical_price_from": "listing" if f["ref_from_area"] == 0 and f["ref_from_global"] == 0
                else ("area" if f["ref_from_area"] == 1 else "all listings"),
            })
        return out

    # answers
    def estimate(self, listing_id: str, night: date, day: date, price: float, currency: str,
                 log: bool = True) -> dict:
        # 1. Refuse what the model cannot answer (night too close or too far, bad price or currency).
        rate = self.check(night, day, price, currency)
        # 2. The data known on that day; a night already taken has nothing left to book.
        ctx = self.context(day)
        self.check_not_taken(ctx, listing_id, night)
        # 3. The same features as in training, with the requested price converted to euros.
        feats = self.features(ctx, [listing_id], [night], [price * rate])
        # 4. The model's probability, returned with the model version and what was known.
        prob = float(self.score(feats)[0])
        answer = {"prediction_id": str(uuid.uuid4()), "listing_id": listing_id, "night": night.isoformat(),
                  "snapshot_date": day.isoformat(), "price": price, "currency": currency.upper(),
                  "probability": round(prob, 6), "model_version": self.version, "run_id": self.run_id,
                  "flags": self.flags(ctx, feats)[0]}
        # 5. Log the answer with its inputs and the day's data fingerprint, so it can be replayed.
        if log:
            self.log.write({**answer, "endpoint": "estimate", "snapshot_sha256": ctx.snapshot_sha256,
                            "features": feats[feature_columns(self.cfg) + [PRICE_FEATURE]].iloc[0].to_dict()})
        return answer

    def suggest(self, listing_id: str, night: date, day: date, log: bool = True) -> dict:
        self.check(night, day)
        ctx = self.context(day)
        f = self.cfg.serve
        ans = {"prediction_id": str(uuid.uuid4()), "listing_id": listing_id, "night": night.isoformat(),
               "snapshot_date": day.isoformat(), "model_version": self.version, "run_id": self.run_id,
               "suggested_price": None}
        # 1. The night must be in the listing's calendar and still free.
        row = ctx.snap[(ctx.snap["listing_id"] == listing_id) & (ctx.snap["night"] == pd.Timestamp(night))]
        currency = ctx.currency.get(listing_id)
        if row.empty:
            return self._done(ans, "the listing's calendar on that day does not show this night", log, ctx=ctx)
        if not is_true(row["available"]).iloc[0]:
            return self._done(ans, "the night is not open on that day, so there is nothing to price", log, ctx=ctx)
        # 2. Today's price: the calendar's, or else the listing's usual price. No price at all: no suggestion.
        hist = ctx.history.listing
        rate_eur = row["rate_eur"].iloc[0]
        if pd.notna(rate_eur):
            base = float(rate_eur)
        elif listing_id in hist.index and hist.loc[listing_id, "n_price"] > 0:
            base = float(np.exp(hist.loc[listing_id, "sum_log_price"] / hist.loc[listing_id, "n_price"]))
        else:
            return self._done(ans, "no price history for this listing, so no price can be suggested safely", log, ctx=ctx)
        if currency is None or self.cfg.to_eur(currency) is None:
            return self._done(ans, "the listing's currency is unknown", log, ctx=ctx)
        fx = self.cfg.to_eur(currency)

        # 3. Try the prices around today's and keep the one with the most expected revenue.
        feats = self.features(ctx, [listing_id], [night], [base])
        r = self.search_prices(feats, np.array([base]), ctx.history).iloc[0]
        ans.update({
            "currency": currency,
            "current_price": round(base / fx, 2),
            "probability_at_current_price": round(float(r["p_current"]), 6),
            "suggested_price": round(float(r["best_price_eur"]) / fx, 2),
            "probability_at_suggested_price": round(float(r["p_best"]), 6),
            "expected_revenue_current": round(float(r["revenue_current"]) / fx, 2),
            "expected_revenue_suggested": round(float(r["revenue_best"]) / fx, 2),
            "at_risk": bool(r["p_current"] < self.cfg.evaluate["risk_threshold"]),
            "prices_searched": [round(float(c) / fx, 2) for c in r["prices_searched"]],
            "flags": self.flags(ctx, feats)[0],
        })
        # 4. Say why, and log the answer.
        reason = ("a different price raises expected revenue (price x probability of a booking within 7 days)"
                  if r["changed"] else "no price in the searched range raises expected revenue by "
                                       f"{int(self.cfg.serve['min_revenue_gain'] * 100)}% or more, so keep the current price")
        chosen = feats.copy()
        chosen[PRICE_FEATURE] = r["best_log_ratio"]
        chosen["has_price"] = 1.0
        return self._done(ans, reason, log, chosen, ctx)

    def search_prices(self, feats: pd.DataFrame, base_eur: np.ndarray, history,
                      at_risk: np.ndarray | None = None) -> pd.DataFrame:
        """Find the best price for each row (one row from the API, many from the daily scoring)."""
        f, clip = self.cfg.serve, self.cfg.features["price_ratio_clip"]
        n, factors = len(feats), np.asarray(f["price_factors"], dtype=float)
        base = np.asarray(base_eur, dtype=float)
        hist = history.listing
        # The lowest and highest price each listing used in the last 28 days.
        lo = np.exp(feats["listing_id"].map(hist["min_log_price"]).to_numpy(dtype=float)) if len(hist) else np.full(n, np.nan)
        hi = np.exp(feats["listing_id"].map(hist["max_log_price"]).to_numpy(dtype=float)) if len(hist) else np.full(n, np.nan)
        lo = np.where(np.isnan(lo), 0.0, np.minimum(lo, base))          # only prices the listing has used,
        hi = np.where(np.isnan(hi), np.inf, np.maximum(hi, base))       # and never excluding today's price
        # The candidate prices: one row per night, one column per factor, plus today's price last.
        cand = np.clip(base[:, None] * factors[None, :], lo[:, None], hi[:, None])
        cand = np.round(np.concatenate([cand, base[:, None]], axis=1), 6)  # last column: the current price
        # Price changes only the price inputs, so each night's other inputs are repeated once per
        # candidate and only the price ratio changes.
        k = cand.shape[1]
        cols = feature_columns(self.cfg)
        X = np.repeat(feats[cols].to_numpy(dtype=np.float32), k, axis=0)
        X[:, cols.index("has_price")] = 1.0
        ref = feats["ref_price_eur"].to_numpy(dtype=float)
        ratio = np.clip(np.log(cand / ref[:, None]), -clip, clip)
        probs = np.asarray(self.scorer(X, ratio.ravel().astype(np.float32)), dtype=float).reshape(n, k)
        revenue = cand * probs                                   # expected revenue of each candidate
        # A night at risk may only keep or lower its price.
        allowed = np.ones_like(cand, dtype=bool)
        if f.get("never_raise_at_risk", False):
            if at_risk is None:
                at_risk = probs[:, -1] < self.cfg.evaluate["risk_threshold"]
            at_risk = np.asarray(at_risk, dtype=bool)
            # compare with the current price as it appears among the candidates (rounded like them)
            allowed = ~(at_risk[:, None] & (cand > cand[:, -1:]))
        revenue = np.where(allowed, revenue, -np.inf)
        # The best candidate, kept only if it beats today's price by the minimum gain.
        best = revenue.argmax(axis=1)
        rows = np.arange(n)
        changed = revenue[rows, best] >= revenue[:, -1] * (1 + f["min_revenue_gain"])
        pick = np.where(changed, best, k - 1)
        return pd.DataFrame({
            "best_price_eur": cand[rows, pick], "p_current": probs[:, -1], "p_best": probs[rows, pick],
            "revenue_current": revenue[:, -1], "revenue_best": revenue[rows, pick],
            "best_log_ratio": ratio[rows, pick], "changed": changed & (pick != k - 1),
            "prices_searched": [sorted(set(c[a])) for c, a in zip(cand, allowed)],
        })

    def _done(self, ans: dict, reason: str, log: bool, feats: pd.DataFrame | None = None, ctx=None) -> dict:
        ans["reason"] = reason
        if log:
            entry = {**ans, "endpoint": "suggest", "snapshot_sha256": ctx.snapshot_sha256 if ctx else None}
            if feats is not None:
                entry["features"] = feats[feature_columns(self.cfg) + [PRICE_FEATURE]].iloc[0].to_dict()
            self.log.write(entry)
        return ans

    # many rows at once (batch)
    def estimate_frame(self, requests: pd.DataFrame) -> pd.DataFrame:
        """requests: listing_id, night, snapshot_date, price, currency."""
        out = requests.copy()
        out["probability"] = np.nan
        out["error"] = ""
        nights = pd.to_datetime(out["night"], errors="coerce")
        days = pd.to_datetime(out["snapshot_date"], errors="coerce")
        eur = pd.Series(np.nan, index=out.index)
        for i in out.index:
            try:
                if pd.isna(nights[i]) or pd.isna(days[i]):
                    raise RequestError(422, "night and snapshot_date must be dates (YYYY-MM-DD)")
                rate = self.check(nights[i].date(), days[i].date(), float(out.at[i, "price"]), str(out.at[i, "currency"]))
                self.check_not_taken(self.context(days[i].date()), str(out.at[i, "listing_id"]), nights[i].date())
                eur[i] = float(out.at[i, "price"]) * rate
            except (RequestError, ValueError, TypeError) as e:
                out.at[i, "error"] = str(e)
        ok = out["error"] == ""
        for day, idx in out[ok].groupby(days[ok].dt.date).groups.items():
            ctx = self.context(day)
            feats = self.features(ctx, out.loc[idx, "listing_id"], nights[idx], eur[idx])
            out.loc[idx, "probability"] = np.round(self.score(feats), 6)
        out["model_version"] = self.version
        return out
