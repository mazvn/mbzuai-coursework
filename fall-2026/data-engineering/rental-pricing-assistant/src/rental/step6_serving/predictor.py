"""Load the trained model once, and connect it to the answering code in serving.py.

Which model folder is used, in this order: a folder given directly, `serve.model_dir` in the
config, the RENTAL_MODEL_DIR environment variable, otherwise the newest folder in models/.
"""
import os
from pathlib import Path

from rental.step5_training.model_folder import load_model
from rental.step5_training.trainer import predict_proba
from rental.step6_serving.serving import Server


def resolve_model_dir(cfg, model_dir: str | Path | None = None) -> Path:
    chosen = model_dir or cfg.serve.get("model_dir") or os.environ.get("RENTAL_MODEL_DIR")
    if chosen:
        return Path(chosen)
    folders = sorted(p for p in cfg.models_dir.glob("*") if (p / "manifest.json").exists())
    if not folders:
        raise FileNotFoundError(f"no trained model in {cfg.models_dir}: run the training first")
    return folders[-1]            # folder names are the training time, so the last one is the newest


def load_server(cfg, model_dir: str | Path | None = None) -> Server:
    folder = resolve_model_dir(cfg, model_dir)
    model, conf = load_model(folder)          # refuses to load if any file differs from its recorded hash
    return Server(cfg, lambda X, p: predict_proba(model, X, p), conf["feature_columns"],
                  version=conf["version"], run_id=conf["run"].get("mlflow_run_id"))
