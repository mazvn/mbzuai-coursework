"""The daily pipeline: one snapshot day at a time, as if it had just arrived.

  uv run python -m rental.step4_daily_pipeline.pipeline prepare            # clean listings and reservations, once
  uv run python -m rental.step4_daily_pipeline.pipeline backfill           # every day in order
  uv run python -m rental.step4_daily_pipeline.pipeline backfill --score   # also score and monitor each day
  uv run python -m rental.step4_daily_pipeline.pipeline run-day --day 2026-11-08

Every task is a plain function of (cfg, day). It reads only partitions of days up to `day`,
writes its own partition by replacing it, and can therefore be retried, rerun or backfilled
safely. `backfill` runs the days in order, as a daily scheduler would.

Order for run day T:
  ingest(T)            clean the snapshot of T and validate it
  aggregate_prices(T)  price sums of T for the typical-price state
  mature_labels(T)     labels of T - 7, whose window has just closed
  build_features(T)    features of every open night on T
  score_day(T)         with the trained model: probability of every open night, prices for at-risk ones
  monitor_day(T)       accuracy of the predictions of T - 7 (their labels just matured) and T's data
"""
import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from rental.step0_setup import io
from rental.step1_cleaning.clean import clean_listings, clean_reservations, clean_snapshot_day
from rental.step0_setup.config import load_config
from rental.step3_features.features import assemble, calendar_context
from rental.step2_labels.labels import candidates, confirm_with_reservations, label_day_for, make_labels
from rental.step1_cleaning.quality import DataError, check_day
from rental.step2_labels.reservations import reservation_nights
from rental.step3_features.history import label_aggregate, load_history, price_aggregate


# static tables
def listing_currency(cfg) -> pd.Series:
    """The currency of each listing."""
    snaps = io.read_parquet(io.raw_path(cfg, "snapshots"), columns=["listing_id", "currency"])
    cur = snaps.dropna(subset=["currency"])
    cur = cur.assign(currency=cur["currency"].astype(str).str.strip().str.upper())
    return cur.groupby("listing_id")["currency"].first()


def prepare_static(cfg) -> dict:
    listings, log_l = clean_listings(io.read_raw(cfg, "listings"), cfg)
    io.write_static(cfg, "listings", listings)
    res, log_r = clean_reservations(io.read_raw(cfg, "reservations"), cfg, listing_currency(cfg))
    io.write_static(cfg, "reservations", res)
    report = {"listings": len(listings), "reservations": len(res), "cleaning": log_l + log_r}
    io.write_json(cfg.work_dir / "reports" / "cleaning_static.json", report)
    return report


# daily tasks
def recent_listing_counts(cfg, day: date) -> list[int]:
    counts = []
    for i in range(2 * cfg.quality["recent_days"], 0, -1):
        rep = io.read_json(io.report_path(cfg, "reports/quality", day - timedelta(days=i)))
        if rep and rep.get("status") != "missing" and "listings" in rep:
            counts.append(rep["listings"])
    return counts


def ingest(cfg, day: date) -> dict:
    """Clean and validate the snapshot of `day`. Returns the quality report."""
    raw = io.read_raw_snapshot_day(cfg, day)
    if raw.empty:
        report = check_day(day, raw, raw, [], cfg)
    else:
        clean, log = clean_snapshot_day(raw, cfg)
        report = check_day(day, raw, clean, recent_listing_counts(cfg, day), cfg)   # may raise DataError
        report["cleaning"] = log
        io.write_partition(cfg, "snapshots", day, clean)
    io.write_json(io.report_path(cfg, "reports/quality", day), report)
    return report


def aggregate_prices(cfg, day: date) -> bool:
    """Save today's price sums per listing; added up later to give each listing's usual price."""
    snap = io.read_partition(cfg, "snapshots", day)
    if snap is None:
        return False
    io.write_partition(cfg, "price_agg", day, price_aggregate(snap))
    return True


def mature_labels(cfg, run_day: date) -> date | None:
    """Label the snapshot day whose 7-day window ends on `run_day`."""
    D = label_day_for(run_day, cfg)
    snap = io.read_partition(cfg, "snapshots", D) if D >= cfg.first_day else None
    if snap is None:
        return None
    later_days = [D + timedelta(days=i) for i in range(1, cfg.label["horizon_days"] + 1)]
    later = io.read_partitions(cfg, "snapshots", later_days)
    labels = make_labels(D, snap, later, cfg)
    res = io.read_static(cfg, "reservations")
    nights = reservation_nights(res, start=D + timedelta(days=1),
                                end=D + timedelta(days=cfg.data["max_lead"]), created_until=run_day)
    labels = confirm_with_reservations(labels, nights, cfg)
    io.write_partition(cfg, "labels", D, labels)
    report = label_report(D, labels, cfg)
    io.write_json(io.report_path(cfg, "reports/labels", D), report)
    # an unreliable day adds nothing to the listing history either (its labels are biased)
    agg = label_aggregate(labels if report["status"] == "ok" else labels.iloc[0:0])
    io.write_partition(cfg, "label_agg", D, agg)
    return D


def label_report(D: date, labels: pd.DataFrame, cfg) -> dict:
    unlabelled = float(labels["label"].isna().mean()) if len(labels) else 1.0
    taken = labels["label"] == 1
    return {
        "day": D.isoformat(),
        "rows": int(len(labels)),
        "unlabelled_share": round(unlabelled, 4),
        "positive_rate": round(float(labels["label"].mean()), 4) if labels["label"].notna().any() else None,
        "confirmed_by_reservation_share": round(float(labels.loc[taken, "label_res"].notna().mean()), 4)
        if taken.any() else None,
        "status": "ok" if unlabelled <= cfg.label["max_unlabelled_share"] else "unreliable",
    }


def usable_label_days(cfg, until: date | None = None) -> list[date]:
    """Label days whose report says ok (and, if given, that have matured by `until`)."""
    days = []
    for d in io.available_days(cfg, "labels"):
        rep = io.read_json(io.report_path(cfg, "reports/labels", d))
        if rep and rep["status"] == "ok" and (until is None or d <= until):
            days.append(d)
    return days


def features_for_rows(cfg, day: date, rows: pd.DataFrame, snap: pd.DataFrame | None,
                      listings: pd.DataFrame, history) -> pd.DataFrame:
    """Shared by build_features (training) and the predictor (serving)."""
    empty = pd.DataFrame(columns=["listing_id", "night", "lead", "available", "rate_eur"])
    per_listing, per_night = calendar_context(snap if snap is not None else empty, cfg)
    return assemble(rows, day, per_listing, per_night, listings, history, cfg)


def build_features(cfg, day: date) -> int:
    """The model's inputs for every free night of `day`, using only what was known on `day`."""
    snap = io.read_partition(cfg, "snapshots", day)
    if snap is None:
        return 0
    listings = io.read_static(cfg, "listings")
    history = load_history(cfg, day, listings)
    # the free nights 1-59 days ahead, each with its own calendar price
    rows = candidates(snap, cfg).merge(snap[["listing_id", "night", "rate_eur"]], on=["listing_id", "night"])
    rows = rows.rename(columns={"rate_eur": "price_eur"})
    feats = features_for_rows(cfg, day, rows, snap, listings, history)
    io.write_partition(cfg, "features", day, feats)
    return len(feats)


def score_day(cfg, day: date, server) -> int:
    """Score every open night of `day` with the trained model."""
    feats = io.read_partition(cfg, "features", day)
    if feats is None:
        return 0
    out = feats[["listing_id", "snapshot_date", "night", "lead", "price_eur", "ref_price_eur",
                 "has_price", "log_listing_history"]].copy()
    out["probability"] = server.score(feats)
    out["at_risk"] = out["probability"] < cfg.evaluate["risk_threshold"]
    out["model_version"] = server.version
    for col in ["suggested_price_eur", "probability_at_suggested_price", "expected_revenue_gain_eur"]:
        out[col] = float("nan")
    own_ref = (feats["ref_from_area"] == 0) & (feats["ref_from_global"] == 0)
    base = feats["price_eur"].where(feats["has_price"] == 1, feats["ref_price_eur"].where(own_ref))
    todo = out["at_risk"] & base.notna()
    if todo.any():
        ctx = server.context(day)
        r = server.search_prices(feats[todo].reset_index(drop=True), base[todo].to_numpy(), ctx.history,
                                 at_risk=np.ones(int(todo.sum()), dtype=bool))   # flagged above: never raise
        out.loc[todo, "suggested_price_eur"] = r["best_price_eur"].to_numpy()
        out.loc[todo, "probability_at_suggested_price"] = r["p_best"].to_numpy()
        out.loc[todo, "expected_revenue_gain_eur"] = (r["revenue_best"] - r["revenue_current"]).to_numpy()
    io.write_partition(cfg, "predictions_daily", day, out)
    return int(len(out))


def run_day(cfg, day: date, server=None) -> dict:
    """The daily pipeline. With a server (the trained model) it also scores and monitors."""
    report = ingest(cfg, day)
    summary = {"day": day.isoformat(), "status": report["status"]}
    if report["status"] != "missing":
        aggregate_prices(cfg, day)
    labelled = mature_labels(cfg, day)
    summary["labelled_day"] = labelled.isoformat() if labelled else None
    if report["status"] != "missing":
        summary["feature_rows"] = build_features(cfg, day)
    if server is not None:
        from rental.step8_monitoring.monitor import monitor_day
        if report["status"] != "missing":
            summary["scored_rows"] = score_day(cfg, day, server)
        mon = monitor_day(cfg, day, getattr(server, "reference", None))
        summary["alerts"] = len(mon["alerts"])
        summary["retrain_recommended"] = mon.get("retrain_recommended", False)
    return summary


def backfill(cfg, start: date, end: date, verbose: bool = False, server=None) -> list[dict]:
    """Run the pipeline for every day from start to end, in order, as the scheduler would."""
    out = []
    for day in cfg.days(start, end):
        out.append(run_day(cfg, day, server))
        if verbose:
            print(out[-1])
    return out


# command line
def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m rental.step4_daily_pipeline.pipeline")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run-day")
    r.add_argument("--day", required=True, type=date.fromisoformat)
    b = sub.add_parser("backfill")
    b.add_argument("--start", type=date.fromisoformat, default=None)
    b.add_argument("--end", type=date.fromisoformat, default=None)
    b.add_argument("--score", action="store_true", help="also score and monitor with the trained model")
    a = p.parse_args(argv)
    cfg = load_config(a.config) if a.config else load_config()
    if a.cmd == "prepare":
        rep = prepare_static(cfg)
        print({k: v for k, v in rep.items() if k != "cleaning"})
    elif a.cmd == "run-day":
        print(run_day(cfg, a.day))
    elif a.cmd == "backfill":
        server = None
        if a.score:
            from rental.step6_serving.predictor import load_server             # PyTorch only when scoring
            server = load_server(cfg)
        backfill(cfg, a.start or cfg.first_day, a.end or cfg.last_day, verbose=True, server=server)


if __name__ == "__main__":
    try:
        main()
    except DataError as e:
        raise SystemExit(f"data validation failed: {e}")
