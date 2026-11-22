"""Shared fixtures: a config whose folders live in pytest's tmp_path, and the synthetic data."""
from datetime import date, timedelta

import pytest

from rental.step0_setup.config import load_config

FIRST = date(2026, 8, 15)


def config_in(folder, n_days: int = 20, **sections):
    """A config for synthetic data of `n_days` days, writing into `folder`."""
    overrides = {
        "paths": {"raw_dir": str(folder / "raw"), "work_dir": str(folder / "work"),
                  "models_dir": str(folder / "models")},
        "data": {"first_day": FIRST.isoformat(),
                 "last_day": (FIRST + timedelta(days=n_days - 1)).isoformat()},
        "tracking": {"uri": str(folder / "mlflow.db")},       # each test gets its own MLflow store
    }
    overrides.update(sections)
    return load_config(overrides=overrides)


@pytest.fixture
def cfg(tmp_path):
    return config_in(tmp_path)
