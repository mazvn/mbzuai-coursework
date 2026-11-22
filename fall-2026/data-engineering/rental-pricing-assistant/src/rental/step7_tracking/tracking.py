"""Recording every training run.

Every training run records what is needed to find it again and to repeat it:
  code      the git commit, and whether there were uncommitted changes
  data      a SHA-256 of each raw file (the data version)
  settings  every value of configs/base.yaml
  seed      inside the settings (train.seed)
  arrays    SHA-256 of the exact training, validation and test arrays
  metrics   loss per epoch, and the evaluation of the model and the baselines
  model     the model folder, logged as artifacts
The same lineage is written into the model folder as run.json, so it travels with the model.
"""
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

from rental.step0_setup import io
from rental.step0_setup.config import ROOT, config_dict


# lineage
def git_info() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        # changes to tracked files only: new outputs (a model folder, a log) are not code changes
        return {"commit": git("rev-parse", "HEAD"),
                "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "uncommitted_changes": None, "note": "not a git repository"}


def data_version(cfg) -> dict:
    """A SHA-256 per raw file: if one byte of the data changes, the version changes."""
    return {"raw_files": {name: io.sha256(io.raw_path(cfg, name)) for name in io.RAW_FILES
                          if io.raw_path(cfg, name).exists()}}


def array_hashes(run_dir: Path) -> dict:
    return {f"{s}/{f}": io.sha256(run_dir / s / f) for s in ["train", "val", "test"]
            for f in ["X.npy", "p.npy", "y.npy"] if (run_dir / s / f).exists()}


def lineage(cfg) -> dict:
    return {"git": git_info(), "data": data_version(cfg)}


# MLflow
def _mlflow(cfg):
    import mlflow                                           # imported here: slow, and only needed when tracking
    mlflow.set_tracking_uri(cfg.tracking_uri)
    return mlflow


def artifact_location(cfg) -> str:
    """Artifacts next to the SQLite file (mlartifacts/), not wherever the command happens to run."""
    uri = cfg.tracking_uri
    if uri.startswith("sqlite:///"):
        return (Path(uri[len("sqlite:///"):]).parent / "mlartifacts").resolve().as_uri()
    return (ROOT / "mlartifacts").as_uri()


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k if k != '' else '_blank_'}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = json.dumps(v) if isinstance(v, (list, tuple)) else v
    return out


@contextmanager
def training_run(cfg, name: str, info: dict):
    """An MLflow run around a training run."""
    if not cfg.tracking["enabled"]:
        yield None
        return
    mlflow = _mlflow(cfg)
    name_exp = cfg.tracking["experiment"]
    if mlflow.get_experiment_by_name(name_exp) is None:
        mlflow.create_experiment(name_exp, artifact_location=artifact_location(cfg))
    mlflow.set_experiment(name_exp)
    with mlflow.start_run(run_name=name) as run:
        params = flat(config_dict(cfg))
        keys = sorted(params)
        for i in range(0, len(keys), 90):                   # MLflow accepts at most 100 params per call
            mlflow.log_params({k: params[k] for k in keys[i:i + 90]})
        mlflow.set_tags({"git_commit": str(info["git"]["commit"]),
                         "git_uncommitted_changes": str(info["git"]["uncommitted_changes"]),
                         **{f"data_sha256.{k}": v for k, v in info["data"]["raw_files"].items()}})
        yield run.info.run_id


def log_results(cfg, history: list[dict], evaluation: dict, folder: Path) -> None:
    if not cfg.tracking["enabled"]:
        return
    mlflow = _mlflow(cfg)
    for h in history:
        mlflow.log_metrics({"train_log_loss": h["train_log_loss"], "val_log_loss": h["val_log_loss"]}, step=h["epoch"])
    for split in ["val", "test"]:
        for who, m in evaluation[split].items():
            if isinstance(m, dict) and "log_loss" in m:
                for metric in ["log_loss", "brier", "roc_auc", "average_precision", "calibration_error"]:
                    if m[metric] == m[metric]:                # skip NaN
                        mlflow.log_metric(f"{split}.{who}.{metric}", m[metric])
    mlflow.log_metric("best_epoch", evaluation["best_epoch"])
    mlflow.log_artifacts(str(folder), artifact_path="model")
