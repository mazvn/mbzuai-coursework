"""Train one model, evaluate it, save it, and record the run.

  uv run python -m rental.step5_training.train                   # train a new model
  uv run python -m rental.step5_training.train --resume RUN_ID   # continue a stopped run from its checkpoint

The steps, in order:
  1. choose the days: train, validation, test (split.py)
  2. turn those days into arrays the model can read (training_data.py)
  3. train, stopping when the validation loss stops improving (trainer.py)
  4. score the best model and three simple rules on the validation and test days (metrics.py)
  5. save the model folder in models/<version>/ and record the run in MLflow
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rental.step0_setup.config import config_dict, load_config
from rental.step3_features.features import feature_columns
from rental.step4_daily_pipeline.pipeline import usable_label_days
from rental.step5_training import metrics
from rental.step5_training.baselines import baseline_predictions
from rental.step5_training.dataset import NightsDataset, make_loader
from rental.step5_training.model import BookingModel
from rental.step5_training.model_folder import save_model
from rental.step5_training.split import make_split
from rental.step5_training.trainer import Trainer, predict_proba, set_seed
from rental.step5_training.training_data import build_sets, load_arrays
from rental.step7_tracking import tracking


def column_stats(X, chunk: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of every input column, over the training rows only."""
    n, total, total_sq = 0, np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for i in range(0, len(X), chunk):
        block = np.asarray(X[i:i + chunk], dtype=np.float64)
        n, total, total_sq = n + len(block), total + block.sum(0), total_sq + (block ** 2).sum(0)
    mean = total / n
    return mean, np.sqrt(np.maximum(total_sq / n - mean ** 2, 0.0))


def as_unseen(X: np.ndarray, p: np.ndarray, meta, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Rewrite rows the way the system sees a listing it has no history for."""
    cols = feature_columns(cfg)
    X, p = np.array(X, dtype=np.float32), np.array(p, dtype=np.float32)
    X[:, cols.index("listing_rate")] = X[:, cols.index("area_rate")]
    X[:, cols.index("log_listing_history")] = 0.0
    has_price = X[:, cols.index("has_price")] == 1.0
    ratio = np.log(meta["price_eur"].to_numpy() / meta["area_ref_price_eur"].to_numpy())
    clip = cfg.features["price_ratio_clip"]
    p[has_price] = np.clip(ratio[has_price], -clip, clip).astype(np.float32)
    X[:, cols.index("ref_from_area")] = 1.0
    X[:, cols.index("ref_from_global")] = 0.0
    return X, p


def price_check(model, X, p, cfg) -> dict:
    """Check the price rule on real rows."""
    e = cfg.evaluate
    n = e["price_check_rows"]
    Xs, ps = np.array(X[:n], dtype=np.float32), np.array(p[:n], dtype=np.float32)
    before = predict_proba(model, Xs, ps)
    after = predict_proba(model, Xs, ps + np.float32(np.log(e["price_check_factor"])))
    return {"rows": int(len(Xs)), "factor": e["price_check_factor"],
            "max_increase": float(np.max(after - before)), "mean_change": float(np.mean(after - before))}


def evaluate_set(model, folder: Path, train_meta, train_y, cfg) -> dict:
    """Scores on one set of days (validation or test)."""
    X, p, y, meta = load_arrays(folder)
    seen = ~meta["holdout"].to_numpy()
    probs = predict_proba(model, X, p)
    out = {"model": metrics.evaluate(y[seen], probs[seen], cfg)}
    for name, prediction in baseline_predictions(train_meta, train_y, X, meta, cfg).items():
        out[f"baseline_{name}"] = metrics.evaluate(y[seen], prediction[seen], cfg)
    confirmed = seen & meta["label_res"].notna().to_numpy()
    out["model_on_reservation_confirmed_label"] = metrics.evaluate(
        meta["label_res"].to_numpy()[confirmed], probs[confirmed], cfg)
    if (~seen).any():
        Xu, pu = as_unseen(X[~seen], p[~seen], meta[~seen].reset_index(drop=True), cfg)
        out["model_unseen_listings"] = metrics.evaluate(y[~seen], predict_proba(model, Xu, pu), cfg)
    out["calibration"] = metrics.calibration_table(y[seen], probs[seen], cfg.evaluate["calibration_bins"]) \
        .round(4).to_dict(orient="records")
    return out


def train_model(cfg, split, run_dir: Path, resume: bool = False) -> tuple[BookingModel, Trainer, dict]:
    """Write the training arrays (unless resuming), then train the network."""
    if not resume or not (run_dir / "sets.json").exists():
        info = build_sets(cfg, split, run_dir)
        (run_dir / "sets.json").write_text(json.dumps(info, indent=2))
    info = json.loads((run_dir / "sets.json").read_text())

    t = cfg.train
    set_seed(t["seed"])                                       # same seed -> same model, run after run
    X_train = np.load(run_dir / "train" / "X.npy", mmap_mode="r")
    mean, std = column_stats(X_train)                         # scaling learned from training rows only
    model = BookingModel(X_train.shape[1], cfg.model["hidden"], cfg.model["dropout"],
                         torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32))
    generator = torch.Generator().manual_seed(t["seed"])      # the order of the shuffled batches
    train_loader = make_loader(NightsDataset(run_dir / "train"), t["batch_size"], shuffle=True,
                               generator=generator, num_workers=t["num_workers"])
    val_loader = make_loader(NightsDataset(run_dir / "val"), t["batch_size"], shuffle=False)
    trainer = Trainer(model, cfg, run_dir / "checkpoint.pt")  # the checkpoint sits next to its arrays
    trainer.fit(train_loader, val_loader, t["max_epochs"], t["patience"], generator=generator, resume=resume)
    return trainer.model, trainer, info


def run(cfg, run_id: str | None = None, resume: bool = False) -> dict:
    """Train, evaluate, save and record one model version. The version is the training time."""
    split = make_split(usable_label_days(cfg), cfg)
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run_dir = cfg.work_dir / "training" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print("split:", split.describe())

    lineage = tracking.lineage(cfg)                           # git commit and data fingerprints
    with tracking.training_run(cfg, run_id, lineage) as mlflow_run_id:
        started = time.time()
        model, trainer, sets = train_model(cfg, split, run_dir, resume=resume)
        seconds = round(time.time() - started, 1)

        # Score the best epoch on validation and, once, on the test days.
        _, _, train_y, train_meta = load_arrays(run_dir / "train")
        Xv, pv, _, _ = load_arrays(run_dir / "val")
        evaluation = {
            "val": evaluate_set(model, run_dir / "val", train_meta, train_y, cfg),
            "test": evaluate_set(model, run_dir / "test", train_meta, train_y, cfg),
            "price_check_val": price_check(model, Xv, pv, cfg),
            "best_epoch": trainer.best_epoch,
            "training_seconds": seconds,
            "ignored_inputs": [c for c, a in zip(feature_columns(cfg), model.scale.active.tolist()) if a == 0],
        }

        # Save the model folder, with everything needed to trace it back.
        run_record = {**lineage, "mlflow_run_id": mlflow_run_id, "seed": cfg.train["seed"], "resumed": resume,
                      "training_arrays_sha256": tracking.array_hashes(run_dir)}
        folder = save_model(model, cfg.models_dir / run_id, cfg, run_id, {
            "split": split.as_json(), "sets": sets, "evaluation": evaluation, "history": trainer.history,
            "settings": config_dict(cfg), "run": run_record,
        })
        tracking.log_results(cfg, trainer.history, evaluation, folder)

    summary = {"version": run_id, "folder": str(folder), "mlflow_run_id": mlflow_run_id,
               "best_epoch": trainer.best_epoch,
               "val_log_loss": evaluation["val"]["model"]["log_loss"],
               "test_log_loss": evaluation["test"]["model"]["log_loss"],
               "baseline_test_log_loss": {k.removeprefix("baseline_"): v["log_loss"]
                                          for k, v in evaluation["test"].items() if k.startswith("baseline_")}}
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rental.step5_training.train")
    parser.add_argument("--resume", default=None, metavar="RUN_ID", help="continue a run from its checkpoint")
    args = parser.parse_args(argv)
    run(load_config(), run_id=args.resume, resume=args.resume is not None)


if __name__ == "__main__":
    main()
