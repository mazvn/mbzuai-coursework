"""Every read and write of the pipeline goes through this module.

Layout of the work folder:  work/<table>/date=YYYY-MM-DD/part.parquet
A task writes its result to a temporary file and renames it, so a rerun replaces the
partition instead of adding to it (idempotent), and a crash never leaves half a file.
"""
import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

RAW_FILES = {
    "snapshots": "snapshots.parquet",
    "reservations": "reservations.parquet",
    "listings": "listings.parquet",
}


# raw data
def raw_path(cfg, name: str) -> Path:
    return cfg.raw_dir / RAW_FILES[name]


def read_parquet(path: Path, columns=None, filters=None) -> pd.DataFrame:
    """One place that reads Parquet, so tests can swap the reader."""
    return pd.read_parquet(path, columns=columns, filters=filters)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False)


def read_raw_snapshot_day(cfg, day: date) -> pd.DataFrame:
    """Only the rows of one snapshot day."""
    return read_parquet(raw_path(cfg, "snapshots"), filters=[("snapshot_date", "==", day)])


def read_raw(cfg, name: str) -> pd.DataFrame:
    return read_parquet(raw_path(cfg, name))


# partitions
def partition_path(cfg, table: str, day: date, suffix: str = "parquet") -> Path:
    return cfg.work_dir / table / f"date={day.isoformat()}" / f"part.{suffix}"


def _atomic_write(path: Path, write) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)          # atomic on the same file system
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def write_partition(cfg, table: str, day: date, df: pd.DataFrame) -> Path:
    path = partition_path(cfg, table, day)
    return _atomic_write(path, lambda tmp: write_parquet(df.reset_index(drop=True), tmp))


def read_partition(cfg, table: str, day: date) -> pd.DataFrame | None:
    path = partition_path(cfg, table, day)
    return read_parquet(path) if path.exists() else None


def read_partitions(cfg, table: str, days) -> pd.DataFrame | None:
    frames = [f for f in (read_partition(cfg, table, d) for d in days) if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else None


def available_days(cfg, table: str) -> list[date]:
    folder = cfg.work_dir / table
    if not folder.exists():
        return []
    return sorted(date.fromisoformat(p.name.split("=", 1)[1])
                  for p in folder.glob("date=*") if (p / "part.parquet").exists())


# JSON reports
def write_json(path: Path, obj) -> Path:
    return _atomic_write(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2, default=str)))


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def report_path(cfg, kind: str, day: date) -> Path:
    return partition_path(cfg, kind, day, suffix="json")


# static tables written once
def static_path(cfg, table: str) -> Path:
    return cfg.work_dir / table / "part.parquet"


def write_static(cfg, table: str, df: pd.DataFrame) -> Path:
    return _atomic_write(static_path(cfg, table), lambda tmp: write_parquet(df.reset_index(drop=True), tmp))


def read_static(cfg, table: str) -> pd.DataFrame:
    return read_parquet(static_path(cfg, table))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
