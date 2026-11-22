"""The training loop, with a checkpoint after every epoch so a stopped run can continue exactly.

Per batch: zero_grad -> forward -> loss -> backward -> step.
Per epoch: train on every batch, then the validation loss under model.eval() and no_grad().
The best epoch by validation log loss is kept; training stops after `patience` epochs
without improvement. After every epoch a checkpoint stores the model, the optimizer, the
best weights so far and every random state, so a stopped run resumes exactly where it was.
"""
import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """All four sources of randomness."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class Trainer:
    def __init__(self, model: nn.Module, cfg, checkpoint_path: Path):
        t = cfg.train
        self.device = torch.device(t["device"])
        self.model = model.to(self.device)                      # move first, then the optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=t["learning_rate"],
                                          weight_decay=t["weight_decay"])
        self.loss_fn = nn.BCEWithLogitsLoss()                   # log loss for a yes/no answer
        self.checkpoint_path = Path(checkpoint_path)
        self.epoch = 0
        self.best_val = float("inf")
        self.best_epoch = 0
        self.best_state = None                                  # the weights of the best epoch so far
        self.bad_epochs = 0                                     # epochs in a row without improvement
        self.history = []                                       # train and validation loss per epoch

    # one pass
    def train_epoch(self, loader) -> float:
        self.model.train()                                      # dropout on
        total, n = 0.0, 0
        for X, p, y in loader:
            X, p, y = X.to(self.device), p.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()                          # forget the previous batch's gradients
            loss = self.loss_fn(self.model(X, p), y)            # predict, and measure the error
            loss.backward()                                     # how each weight should change
            self.optimizer.step()                               # change the weights a little
            total += loss.item() * len(y)                       # .item(): a number, not the graph
            n += len(y)
        return total / n

    @torch.no_grad()
    def evaluate_loss(self, loader) -> float:
        self.model.eval()                                       # dropout off
        total, n = 0.0, 0
        for X, p, y in loader:
            X, p, y = X.to(self.device), p.to(self.device), y.to(self.device)
            total += self.loss_fn(self.model(X, p), y).item() * len(y)
            n += len(y)
        return total / n

    # the whole run
    def fit(self, train_loader, val_loader, max_epochs: int, patience: int,
            generator: torch.Generator | None = None, resume: bool = False) -> list[dict]:
        """resume: continue from the checkpoint, exactly where the run stopped."""
        if resume and self.checkpoint_path.exists():
            self.load_checkpoint(generator)
        # One epoch = one pass over all training rows, then the loss on the validation days.
        # Stop after max_epochs, or after `patience` epochs in a row without a better validation loss.
        while self.epoch < max_epochs and self.bad_epochs < patience:
            train_loss = self.train_epoch(train_loader)
            val_loss = self.evaluate_loss(val_loader)
            self.epoch += 1
            improved = val_loss < self.best_val - 1e-6
            if improved:
                self.best_val, self.best_epoch, self.bad_epochs = val_loss, self.epoch, 0
                self.best_state = copy.deepcopy(self.model.state_dict())
            else:
                self.bad_epochs += 1
            self.history.append({"epoch": self.epoch, "train_log_loss": round(train_loss, 6),
                                 "val_log_loss": round(val_loss, 6), "best": improved})
            print(self.history[-1])
            self.save_checkpoint(generator)                     # after every epoch, so a stopped run can resume
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)          # keep the best epoch, not the last
        return self.history

    # checkpoints
    def save_checkpoint(self, generator: torch.Generator | None) -> None:
        """Everything needed to continue exactly."""
        state = {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "epoch": self.epoch, "best_val": self.best_val, "best_epoch": self.best_epoch,
            "best_state": self.best_state, "bad_epochs": self.bad_epochs, "history": self.history,
            "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "rng_loader": generator.get_state() if generator is not None else None,
        }
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.checkpoint_path)

    def load_checkpoint(self, generator: torch.Generator | None) -> None:
        # weights_only=False: the file is our own and also holds random states, not only tensors
        state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epoch, self.best_val = state["epoch"], state["best_val"]
        self.best_epoch, self.best_state = state["best_epoch"], state["best_state"]
        self.bad_epochs, self.history = state["bad_epochs"], state["history"]
        torch.set_rng_state(state["rng_torch"])
        np.random.set_state(state["rng_numpy"])
        random.setstate(state["rng_python"])
        if generator is not None and state["rng_loader"] is not None:
            generator.set_state(state["rng_loader"])
        print(f"resumed after epoch {self.epoch}")


@torch.no_grad()
def predict_proba(model: nn.Module, X, p, batch_size: int = 65536, device: str = "cpu") -> np.ndarray:
    """Probabilities for arrays (memory-mapped or not), in order, under eval() and no_grad()."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        # np.array copies: a slice of a memory-mapped file is read-only, which PyTorch warns about
        xb = torch.from_numpy(np.array(X[i:i + batch_size], dtype=np.float32)).to(device)
        pb = torch.from_numpy(np.array(p[i:i + batch_size], dtype=np.float32)).to(device)
        out.append(torch.sigmoid(model(xb, pb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
