"""The booking model.

  logit = base(x) - slope(x) * log_price_ratio,   slope(x) = softplus(...) >= 0

base(x) is the booking chance at the listing's typical price, from everything except price.
slope(x) is how strongly price matters for this night, learned from the same features but
never negative. So for any night, a higher price can never give a higher booking probability.

Why: hosts and pricing tools cut prices on nights that are already struggling, so in the data
low prices go together with weak demand. An unconstrained model could learn "cheaper means
less likely to be booked" and then suggest raising prices to get bookings. The sign constraint
rules that out; it limits the confounding, it does not remove it (see the report, question 6).
"""
import torch
from torch import nn
from torch.nn import functional as F


class Standardize(nn.Module):
    """(x - mean) / std with the training rows' mean and std, stored as buffers."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        std = std.clone().float()
        active = (std >= 1e-6).float()
        self.register_buffer("mean", mean.clone().float())
        self.register_buffer("std", torch.where(active > 0, std, torch.ones_like(std)))
        self.register_buffer("active", active)

    def forward(self, x):
        return (x - self.mean) / self.std * self.active


class BookingModel(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float,
                 mean: torch.Tensor | None = None, std: torch.Tensor | None = None):
        super().__init__()
        mean = torch.zeros(n_features) if mean is None else mean
        std = torch.ones(n_features) if std is None else std
        self.scale = Standardize(mean, std)          # 1. put every input on a similar scale
        self.body = nn.Sequential(                   # 2. two hidden layers learn patterns in the inputs
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.base = nn.Linear(hidden, 1)             # 3a. the booking chance at the usual price
        self.slope = nn.Linear(hidden, 1)            # 3b. how strongly price matters for this night

    def forward(self, x: torch.Tensor, log_price_ratio: torch.Tensor) -> torch.Tensor:
        """Returns logits (the loss applies the sigmoid itself, which is numerically safer)."""
        z = self.body(self.scale(x))
        # softplus is never negative, so a higher price can only lower the result, never raise it.
        return self.base(z).squeeze(-1) - F.softplus(self.slope(z)).squeeze(-1) * log_price_ratio

    def price_slope(self, x: torch.Tensor) -> torch.Tensor:
        """How much the logit falls per unit of log price ratio (always >= 0)."""
        return F.softplus(self.slope(self.body(self.scale(x)))).squeeze(-1)
