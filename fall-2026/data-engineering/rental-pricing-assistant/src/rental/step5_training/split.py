"""Which snapshot days train, validate and test the model, and which listings are held out.

A label of day D looks 7 days ahead, so a training day closer than 7 days to the validation
window would carry information from inside it. Each boundary therefore leaves a gap of
`gap_days` days that belongs to no set:

  ... train ... | gap | ... validation ... | gap | ... test (for reporting) ...

With the supplied data: train 15 Aug - 20 Sep, validation 28 Sep - 11 Oct, test 19 Oct - 1 Nov.
"""
import hashlib
from dataclasses import asdict, dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Split:
    train: list
    val: list
    test: list

    def describe(self) -> dict:
        def span(days):
            return {"first": days[0].isoformat(), "last": days[-1].isoformat(), "days": len(days)} if days else None
        return {"train": span(self.train), "val": span(self.val), "test": span(self.test)}

    def as_json(self) -> dict:
        return {k: [d.isoformat() for d in v] for k, v in asdict(self).items()}


def _window(days, first: date, last: date) -> list:
    return [d for d in days if first <= d <= last]


def make_split(label_days: list[date], cfg) -> Split:
    """label_days: the usable (matured, reliable) label days."""
    s = cfg.split
    days = sorted(label_days)
    last = days[-1]
    test_first = last - timedelta(days=s["test_days"] - 1)
    val_last = test_first - timedelta(days=s["gap_days"] + 1)
    val_first = val_last - timedelta(days=s["val_days"] - 1)
    train_last = val_first - timedelta(days=s["gap_days"] + 1)
    split = Split(train=[d for d in days if d <= train_last], val=_window(days, val_first, val_last),
                  test=_window(days, test_first, last))
    if not split.train or not split.val:
        raise ValueError(f"not enough label days for this split: {split.describe()}")
    return split


def is_holdout(listing_id: str, cfg) -> bool:
    """A fixed hash, not a random draw: the same listings are held out in every run."""
    h = int(hashlib.sha256(str(listing_id).encode()).hexdigest()[:8], 16)
    return (h % 10_000) < cfg.split["holdout_share"] * 10_000
