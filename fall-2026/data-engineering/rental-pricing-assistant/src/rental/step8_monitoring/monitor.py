"""Daily monitoring: is the model still right?

The label of day D is only known on D + 7, so accuracy is checked a week late, always:
on run day T, the predictions made on T - 7 are compared with their now-matured labels.
The inputs of T itself are checked at once.

  performance   log loss and calibration of the predictions of T - 7, compared with the model's
                own validation level (from its evaluation.json)
  inputs        the quality report of T (partial or missing snapshot)
  decision      retrain_recommended when an accuracy alert repeats on `consecutive_days` days in a row

  uv run python -m rental.step8_monitoring.monitor summary      # one row per day, for the report's charts
"""
import argparse
import json
from datetime import date, timedelta

import pandas as pd

from rental.step0_setup import io
from rental.step5_training import metrics
from rental.step0_setup.config import load_config
from rental.step2_labels.labels import label_day_for

KEYS = ["listing_id", "snapshot_date", "night"]


def model_reference(cfg, version: str) -> dict:
    """The validation level of a model, read from its evaluation.json."""
    val = json.loads((cfg.models_dir / version / "evaluation.json").read_text())["val"]["model"]
    return {"version": version, "val_log_loss": val["log_loss"], "val_booked_share": val["booked_share"]}


def performance(cfg, label_day: date, reference: dict) -> dict | None:
    preds = io.read_partition(cfg, "predictions_daily", label_day)
    labels = io.read_partition(cfg, "labels", label_day)
    rep = io.read_json(io.report_path(cfg, "reports/labels", label_day))
    if preds is None or labels is None or rep is None or rep["status"] != "ok":
        return None
    m = preds.merge(labels[KEYS + ["label"]], on=KEYS, how="inner")
    m = m[m["label"].notna()]
    if m.empty:
        return None
    y, p = m["label"].to_numpy(), m["probability"].to_numpy()
    e = metrics.evaluate(y, p, cfg)
    e["calibration_gap"] = round(float(p.mean() - y.mean()), 4)
    e["log_loss_vs_validation"] = round(e["log_loss"] / reference["val_log_loss"] - 1, 4)
    e["scored_by"] = sorted(m["model_version"].unique().tolist())
    return e


def previous_reports(cfg, day: date, n: int) -> list[dict]:
    reps = [io.read_json(io.report_path(cfg, "reports/monitor", day - timedelta(days=i))) for i in range(1, n)]
    return [r for r in reps if r]


def monitor_day(cfg, run_day: date, reference: dict | None = None) -> dict:
    """The monitoring report of one day, saved in work/reports/monitor/date=<run_day>/."""
    mon = cfg.monitor
    label_day = label_day_for(run_day, cfg)                       # the day whose labels just became known
    preds_then = io.read_partition(cfg, "predictions_daily", label_day)
    preds_today = io.read_partition(cfg, "predictions_daily", run_day)

    # Which model made the predictions (today's, or a week ago's if today has no snapshot).
    version = reference["version"] if reference else next(
        (str(p["model_version"].iloc[0]) for p in (preds_today, preds_then) if p is not None and len(p)), None)
    report = {"day": run_day.isoformat(), "model_version": version, "alerts": []}
    if version is None:
        report["note"] = "no predictions to monitor (no trained model yet)"
        io.write_json(io.report_path(cfg, "reports/monitor", run_day), report)
        return report
    reference = reference or model_reference(cfg, version)

    # 1. Accuracy of the predictions made a week ago, now that their labels are known.
    perf = performance(cfg, label_day, reference)
    report["performance_of_day"] = label_day.isoformat()
    report["performance"] = perf
    # Predictions made on a partial day cover few listings, so they are shown but not alerted on.
    then = io.read_json(io.report_path(cfg, "reports/quality", label_day)) or {}
    if perf and then.get("status") == "partial":
        perf["partial_day"] = True
    if perf and not perf.get("partial_day"):
        if perf["log_loss_vs_validation"] > mon["max_log_loss_increase"]:
            report["alerts"].append(f"log loss {perf['log_loss_vs_validation']:+.0%} vs validation")
        if abs(perf["calibration_gap"]) > mon["max_calibration_gap"]:
            report["alerts"].append(f"predicted {perf['mean_predicted']:.1%} vs booked {perf['booked_share']:.1%}")

    # 2. Today's data: a partial or missing snapshot is reported.
    quality = io.read_json(io.report_path(cfg, "reports/quality", run_day)) or {}
    report["data_status"] = quality.get("status")
    if quality.get("status") in ("partial", "missing"):
        report["alerts"].append(f"snapshot is {quality['status']}: " + "; ".join(quality.get("problems", [])))
    if preds_today is not None and len(preds_today):
        report["mean_probability_today"] = round(float(preds_today["probability"].mean()), 4)
        report["at_risk_share_today"] = round(float(preds_today["at_risk"].mean()), 4)

    # 3. Recommend retraining when the accuracy alert repeats several days in a row.
    def accuracy_alert(r):
        return any(a.startswith(("log loss", "predicted")) for a in r["alerts"])
    recent = [report] + previous_reports(cfg, run_day, mon["consecutive_days"])
    report["retrain_recommended"] = (len(recent) >= mon["consecutive_days"]
                                     and all(accuracy_alert(r) for r in recent[:mon["consecutive_days"]]))
    io.write_json(io.report_path(cfg, "reports/monitor", run_day), report)
    return report


def summary(cfg) -> pd.DataFrame:
    rows = []
    for d in cfg.days():
        r = io.read_json(io.report_path(cfg, "reports/monitor", d))
        if not r or "performance" not in r:
            continue
        p = r["performance"] or {}
        rows.append({"run_day": r["day"], "label_day": r.get("performance_of_day"), "model": r["model_version"],
                     "log_loss": p.get("log_loss"), "booked_share": p.get("booked_share"),
                     "mean_predicted": p.get("mean_predicted"), "calibration_gap": p.get("calibration_gap"),
                     "alerts": len(r["alerts"]), "partial_day": bool(p.get("partial_day")),
                     "performance_alert": any(a.startswith(("log loss", "predicted")) for a in r["alerts"]),
                     "data_alert": any(a.startswith("snapshot") for a in r["alerts"]),
                     "retrain_recommended": r["retrain_recommended"]})
    return pd.DataFrame(rows)


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m rental.step8_monitoring.monitor")
    a.add_argument("cmd", choices=["summary"])
    args = a.parse_args(argv)
    cfg = load_config()
    df = summary(cfg)
    out = cfg.work_dir / "reports" / "monitor_summary.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
