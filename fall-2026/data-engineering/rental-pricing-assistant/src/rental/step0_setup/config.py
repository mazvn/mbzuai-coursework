"""Load configs/base.yaml into one frozen object, so every setting has a single home."""
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class Config:
    paths: dict
    data: dict
    label: dict
    clean: dict
    quality: dict
    fx_to_eur: dict
    features: dict
    split: dict
    model: dict
    train: dict
    evaluate: dict
    serve: dict
    tracking: dict
    monitor: dict
    source: str = field(default=str(DEFAULT_CONFIG))

    # paths
    def path(self, key: str) -> Path:
        p = Path(self.paths[key])
        return p if p.is_absolute() else ROOT / p

    @property
    def raw_dir(self) -> Path:
        return self.path("raw_dir")

    @property
    def work_dir(self) -> Path:
        return self.path("work_dir")

    @property
    def models_dir(self) -> Path:
        return self.path("models_dir")

    @property
    def tracking_uri(self) -> str:
        uri = str(self.tracking["uri"])
        if "://" in uri:
            return uri
        p = Path(uri)
        return f"sqlite:///{p if p.is_absolute() else ROOT / p}"

    # dates
    @property
    def first_day(self) -> date:
        return date.fromisoformat(self.data["first_day"])

    @property
    def last_day(self) -> date:
        return date.fromisoformat(self.data["last_day"])

    def days(self, start: date | None = None, end: date | None = None) -> list[date]:
        start, end = start or self.first_day, end or self.last_day
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]

    # money
    def to_eur(self, currency: str | None) -> float | None:
        """Rate that turns one unit of `currency` into EUR, or None for an unknown currency."""
        if currency is None:
            return None
        rate = self.fx_to_eur.get(str(currency).upper())
        return float(rate) if isinstance(rate, (int, float)) else None


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: dict | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    overrides = overrides or {}
    for section, values in overrides.items():
        raw[section] = {**raw[section], **values} if isinstance(values, dict) else values
    return Config(**raw, source=str(path))


def config_dict(cfg: Config) -> dict:
    """Every setting as a plain dict, for run records."""
    return {k: getattr(cfg, k) for k in ["paths", "data", "label", "clean", "quality", "fx_to_eur",
                                         "features", "split", "model", "train", "evaluate", "serve", "tracking", "monitor"]}
