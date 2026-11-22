"""Simple predictions the model has to beat, all fitted on the training rows only.

  constant          the training booking rate for every night
  lead_weekday      the training booking rate of nights with the same lead time and weekday
                    (smoothed toward the overall rate), a rule a pricing team could write by hand
  listing_history   the listing's own smoothed past booking rate (the listing_rate feature)
"""
import numpy as np
import pandas as pd

from rental.step3_features.features import feature_columns


def fit_lead_weekday(meta: pd.DataFrame, y: np.ndarray, m: float) -> dict:
    df = pd.DataFrame({"lead": meta["lead"].to_numpy(), "dow": pd.to_datetime(meta["night"]).dt.day_of_week,
                       "y": y})
    overall = float(df["y"].mean())
    g = df.groupby(["lead", "dow"])["y"].agg(["sum", "size"])
    rate = (g["sum"] + m * overall) / (g["size"] + m)
    return {"overall": overall, "table": rate}


def predict_lead_weekday(model: dict, meta: pd.DataFrame) -> np.ndarray:
    idx = pd.MultiIndex.from_arrays([meta["lead"].to_numpy(), pd.to_datetime(meta["night"]).dt.day_of_week])
    return model["table"].reindex(idx).fillna(model["overall"]).to_numpy()


def baseline_predictions(train_meta, train_y, X, meta, cfg) -> dict[str, np.ndarray]:
    lw = fit_lead_weekday(train_meta, train_y, cfg.evaluate["baseline_smoothing_m"])
    col = feature_columns(cfg).index("listing_rate")
    return {
        "constant": np.full(len(meta), float(np.mean(train_y))),
        "lead_weekday": predict_lead_weekday(lw, meta),
        "listing_history": np.asarray(X[:, col], dtype=np.float64),
    }
