"""Model and training tests.

  the price term can never raise a probability
  loss falls on a small mocked loader (the training loop learns at all)
  end to end on synthetic data: a saved model reloads and gives the same answers twice
"""
import json

import numpy as np
import pytest
import torch

from rental.step5_training.dataset import NightsDataset, make_loader
from rental.step5_training.model import BookingModel
from rental.step5_training.model_folder import load_model
from rental.step5_training.trainer import Trainer, predict_proba, set_seed
from rental.step5_training.training_data import load_arrays
from tests.conftest import config_in
from tests.fixtures_model import trained  # noqa: F401  (a pytest fixture)


def toy_arrays(folder, n=512, seed=0):
    """A learnable toy problem: booked when the first feature is positive."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "X.npy", X)
    np.save(folder / "p.npy", rng.uniform(-0.5, 0.5, n).astype(np.float32))
    np.save(folder / "y.npy", (X[:, 0] > 0).astype(np.float32))
    return folder


def test_price_never_raises_probability():
    torch.manual_seed(0)
    model = BookingModel(5, 16, 0.0).eval()
    x = torch.randn(200, 5)
    grid = torch.linspace(-1.5, 1.5, 31)
    with torch.no_grad():
        probs = torch.stack([torch.sigmoid(model(x, g.expand(200))) for g in grid], dim=1)
    assert (probs[:, 1:] - probs[:, :-1] <= 1e-7).all()


def test_loss_falls_on_a_mocked_loader(tmp_path):
    cfg = config_in(tmp_path, train={"learning_rate": 0.01})
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 5, generator=g)
    batches = [(X[i:i + 64], torch.zeros(64), (X[i:i + 64, 0] > 0).float()) for i in range(0, 512, 64)]
    set_seed(0)
    trainer = Trainer(BookingModel(5, 16, 0.0), cfg, tmp_path / "ckpt.pt")
    first = trainer.evaluate_loss(batches)
    for _ in range(20):
        trainer.train_epoch(batches)
    assert trainer.evaluate_loss(batches) < 0.5 * first


def _fit(cfg, data, ckpt, epochs, resume=False):
    set_seed(0)
    model = BookingModel(5, 16, 0.2)                            # dropout on: random state matters
    gen = torch.Generator().manual_seed(0)
    train_loader = make_loader(NightsDataset(data / "train"), 64, shuffle=True, generator=gen)
    val_loader = make_loader(NightsDataset(data / "val"), 64, shuffle=False)
    trainer = Trainer(model, cfg, ckpt)
    trainer.fit(train_loader, val_loader, max_epochs=epochs, patience=99, generator=gen, resume=resume)
    return trainer


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


# end to end on synthetic data (fixture `trained` in fixtures_model.py)
def test_reloaded_model_answers_the_same_twice(trained):
    cfg, summary = trained
    model, _ = load_model(cfg.models_dir / summary["version"])
    X, p, _, _ = load_arrays(cfg.work_dir / "training" / "test-run" / "test")
    first, second = predict_proba(model, X, p), predict_proba(model, X, p)
    assert np.array_equal(first, second)                       # eval(): dropout off
    assert ((first > 0) & (first < 1)).all()
