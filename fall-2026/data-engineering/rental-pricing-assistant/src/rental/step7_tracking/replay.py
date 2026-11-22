"""Answer a logged prediction again, to show exactly where it came from.

  uv run python -m rental.step7_tracking.replay PREDICTION_ID

Every answer the API gives is written to the prediction log with an id. Given that id, this:
  1. finds the answer in the log (the request, the inputs the model saw, the model version,
     and the fingerprint of that day's data),
  2. loads that same model version,
  3. checks that the day's data is still byte for byte the same,
  4. computes the answer again,
  5. reports whether the data, the inputs and the answer are identical, and where the model
     came from (git commit, data fingerprints and MLflow run, from the model's run.json).
"""
import argparse
import json
from datetime import date

import numpy as np

from rental.step0_setup import io
from rental.step0_setup.config import load_config
from rental.step3_features.features import PRICE_FEATURE, feature_columns
from rental.step6_serving.predictor import load_server
from rental.step6_serving.serving import PredictionLog


def replay(cfg, prediction_id: str) -> dict:
    # 1. Find the answer in the log.
    entry = PredictionLog(cfg.work_dir / "predictions").find(prediction_id)
    if entry is None:
        raise SystemExit(f"prediction {prediction_id} is not in the log")

    # 2. Load the same model version that gave the answer.
    folder = cfg.models_dir / entry["model_version"]
    server = load_server(cfg, folder)
    day, night = date.fromisoformat(entry["snapshot_date"]), date.fromisoformat(entry["night"])

    # 3. Is the day's data still exactly the same?
    same_data = io.sha256(io.partition_path(cfg, "snapshots", day)) == entry.get("snapshot_sha256")
    report = {"prediction_id": prediction_id, "endpoint": entry["endpoint"], "logged_at": entry["logged_at"],
              "model_version": entry["model_version"], "same_data": same_data}

    # 4. Compute the answer again, without writing a new log entry.
    if entry["endpoint"] == "estimate":
        again = server.estimate(entry["listing_id"], night, day, entry["price"], entry["currency"], log=False)
        report.update({"logged_probability": entry["probability"], "replayed_probability": again["probability"],
                       "same_answer": again["probability"] == entry["probability"]})
        price_eur = entry["price"] * cfg.to_eur(entry["currency"])
    else:
        again = server.suggest(entry["listing_id"], night, day, log=False)
        report.update({"logged_suggested_price": entry.get("suggested_price"),
                       "replayed_suggested_price": again.get("suggested_price"),
                       "same_answer": again.get("suggested_price") == entry.get("suggested_price")})
        price_eur = entry["suggested_price"] * cfg.to_eur(entry["currency"]) if entry.get("suggested_price") else None

    # 5a. Are the model's inputs the same as the logged ones?
    if entry.get("features") and price_eur is not None:
        feats = server.features(server.context(day), [entry["listing_id"]], [night], [price_eur])
        cols = feature_columns(cfg) + [PRICE_FEATURE]
        logged = np.array([entry["features"][c] for c in cols], dtype=np.float64)
        # a suggested price is shown rounded to cents, so its inputs can differ in the last decimals
        tolerance = 1e-9 if entry["endpoint"] == "estimate" else 1e-4
        report["same_inputs"] = bool(np.allclose(feats[cols].iloc[0].to_numpy(dtype=np.float64), logged,
                                                 rtol=0, atol=tolerance))

    # 5b. Where the model came from.
    run = json.loads((folder / "run.json").read_text())
    report["model_lineage"] = {"git_commit": run["git"]["commit"], "data_sha256": run["data"]["raw_files"],
                               "mlflow_run_id": run["mlflow_run_id"]}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rental.step7_tracking.replay")
    parser.add_argument("prediction_id")
    args = parser.parse_args(argv)
    print(json.dumps(replay(load_config(), args.prediction_id), indent=2))


if __name__ == "__main__":
    main()
