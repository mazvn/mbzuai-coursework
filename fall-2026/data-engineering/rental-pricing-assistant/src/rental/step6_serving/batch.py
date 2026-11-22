"""Score a CSV of requests (the codebook's batch format) and write it back with a probability.

  uv run python -m rental.step6_serving.batch --input requests.csv --output scored.csv

Input columns: listing_id, night, snapshot_date, price, currency. Output: the same rows plus
probability, error (why a row was refused; empty if scored) and model_version.
"""
import argparse

import pandas as pd

from rental.step0_setup.config import load_config
from rental.step6_serving.predictor import load_server

REQUIRED = ["listing_id", "night", "snapshot_date", "price", "currency"]


def main(argv=None, cfg=None):
    a = argparse.ArgumentParser(prog="python -m rental.step6_serving.batch")
    a.add_argument("--input", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--model-dir", default=None)
    a.add_argument("--config", default=None)
    args = a.parse_args(argv)
    cfg = cfg or (load_config(args.config) if args.config else load_config())
    requests = pd.read_csv(args.input, dtype={"listing_id": str, "currency": str})
    missing = [c for c in REQUIRED if c not in requests.columns]
    if missing:
        raise SystemExit(f"input is missing columns: {missing}")
    out = load_server(cfg, args.model_dir).estimate_frame(requests)
    out.to_csv(args.output, index=False)
    print(f"{int(out['probability'].notna().sum())} of {len(out)} rows scored -> {args.output}")


if __name__ == "__main__":
    main()
