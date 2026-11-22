"""The model folder: everything an inference service needs, and nothing it has to guess.

models/<version>/
  model.safetensors   weights, including the fitted standardization (mean, std buffers)
  config.json         architecture, feature columns in order, the settings that built the features
  signature.json      the inputs the model expects, with their meaning
  environment.json    Python and library versions used for training
  split.json          the exact train, validation and test days
  evaluation.json     metrics of the model and the baselines
  history.json        loss per epoch
  settings.json       every setting used, so the run can be repeated
  run.json            lineage: git commit, data version, hashes of the training arrays, MLflow run id
  manifest.json       a SHA-256 hash of every file above
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

from rental.step3_features.features import PRICE_FEATURE, feature_columns
from rental.step0_setup.io import sha256
from rental.step5_training.model import BookingModel

WEIGHTS = "model.safetensors"


def environment() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def save_model(model: BookingModel, folder: Path, cfg, version: str, extra: dict[str, object]) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)                  # a version is never overwritten
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, folder / WEIGHTS)
    cols = feature_columns(cfg)
    files = {
        "config.json": {"version": version, "n_features": len(cols), "hidden": cfg.model["hidden"],
                        "ignored_inputs": [c for c, a in zip(cols, model.scale.active.tolist()) if a == 0],
                        "dropout": cfg.model["dropout"], "feature_columns": cols, "price_feature": PRICE_FEATURE,
                        "feature_settings": cfg.features, "fx_to_eur": cfg.fx_to_eur, "label": cfg.label},
        "signature.json": {"inputs": {"x": f"float32 [n, {len(cols)}] in feature_columns order",
                                      PRICE_FEATURE: "float32 [n], log(price / typical price), clipped"},
                           "output": "float32 [n], probability the night is taken within 7 days"},
        "environment.json": environment(),
        **{f"{k}.json": v for k, v in extra.items()},
    }
    for name, obj in files.items():
        (folder / name).write_text(json.dumps(obj, indent=2, default=str))
    manifest = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.name != "manifest.json"}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return folder


def verify(folder: Path) -> None:
    """Every file is present and unchanged since training."""
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    for name, digest in manifest.items():
        if sha256(Path(folder) / name) != digest:
            raise ValueError(f"{name} in {folder} does not match its recorded hash")


def load_model(folder: Path) -> tuple[BookingModel, dict]:
    """The model in eval mode, and its config (with the lineage of run.json under "run")."""
    folder = Path(folder)
    verify(folder)
    conf = json.loads((folder / "config.json").read_text())
    run_file = folder / "run.json"
    conf["run"] = json.loads(run_file.read_text()) if run_file.exists() else {}
    model = BookingModel(conf["n_features"], conf["hidden"], conf["dropout"])
    state = load_file(folder / WEIGHTS)
    if "scale.active" not in state:              # saved before inputs could be switched off
        state["scale.active"] = torch.ones_like(state["scale.mean"])
    model.load_state_dict(state)
    model.eval()
    return model, conf
