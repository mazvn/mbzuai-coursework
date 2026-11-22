"""A small model trained once per test module on synthetic data (needs PyTorch)."""
import pytest

from rental.step4_daily_pipeline import pipeline
from rental.step5_training import train
from tests.conftest import config_in
from tests.synthetic import write_raw

SMALL = dict(
    split={"val_days": 3, "test_days": 3, "holdout_share": 0.5},
    train={"seed": 0, "batch_size": 256, "learning_rate": 0.01, "max_epochs": 3, "patience": 5},
    evaluate={"calibration_bins": 5, "permutation_sample": 500},
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("e2e")
    cfg = config_in(folder, n_days=40, **SMALL)
    write_raw(cfg, n_days=40)
    pipeline.prepare_static(cfg)
    pipeline.backfill(cfg, cfg.first_day, cfg.last_day)
    summary = train.run(cfg, run_id="test-run")
    return cfg, summary
