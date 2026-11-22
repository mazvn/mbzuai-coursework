"""The split leaves a label window between training, validation and test."""
from datetime import date, timedelta

from rental.step5_training.split import make_split

DAYS = [date(2026, 8, 15) + timedelta(days=i) for i in range(78) if i != 21]   # one day missing


def test_split_leaves_a_label_window_between_sets(cfg):
    s = make_split(DAYS, cfg)
    gap = cfg.split["gap_days"]
    assert (s.val[0] - s.train[-1]).days > gap
    assert (s.test[0] - s.val[-1]).days > gap
    assert len(s.test) == cfg.split["test_days"] and s.test[-1] == DAYS[-1]
    assert not set(s.train) & set(s.val) and not set(s.val) & set(s.test)
