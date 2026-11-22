"""Features must never use data from after their day (no leakage)."""
from datetime import timedelta

import pandas.testing as pdt

from rental.step0_setup import io
from rental.step4_daily_pipeline import pipeline
from tests.conftest import config_in
from tests.synthetic import START, write_raw


def test_features_of_a_day_do_not_use_later_data(tmp_path):
    """The leakage check."""
    day = START + timedelta(days=14)
    full, cut = config_in(tmp_path / "full"), config_in(tmp_path / "cut")
    write_raw(full)
    write_raw(cut, until=day)
    for c, last in [(full, full.last_day), (cut, day)]:
        pipeline.prepare_static(c)
        pipeline.backfill(c, c.first_day, last)
    pipeline.run_day(full, day)        # rebuild day D after the future has arrived
    pdt.assert_frame_equal(io.read_partition(full, "features", day), io.read_partition(cut, "features", day))
    label_day = day - timedelta(days=7)
    pdt.assert_frame_equal(io.read_partition(full, "labels", label_day), io.read_partition(cut, "labels", label_day))
