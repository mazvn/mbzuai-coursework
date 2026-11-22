"""The daily pipeline: safe to rerun, and robust to missing or partial snapshot days."""
from datetime import timedelta

import pandas.testing as pdt

from rental.step0_setup import io
from rental.step4_daily_pipeline import pipeline
from tests.synthetic import START, write_raw

TABLES = ["snapshots", "price_agg", "labels", "label_agg", "features"]


def test_running_a_day_twice_leaves_the_same_result(cfg):
    write_raw(cfg)
    pipeline.prepare_static(cfg)
    day = START + timedelta(days=10)
    pipeline.backfill(cfg, cfg.first_day, day)
    days = [day, day - timedelta(days=7)]
    before = {(t, d): io.read_partition(cfg, t, d) for t in TABLES for d in days}
    assert sum(df is not None for df in before.values()) == 8    # labels and label_agg exist only for day - 7
    pipeline.run_day(cfg, day)                                    # a retry of the same day
    for (t, d), df in before.items():
        if df is not None:
            pdt.assert_frame_equal(df, io.read_partition(cfg, t, d))
            assert not df.duplicated().any()
