"""Metrics for a booking probability. Bookings are rare (about 10% of nights), so accuracy
says little: a model answering "not booked" every time is 90% accurate and useless.

  log_loss            how good the probabilities are; the training objective
  brier               mean squared error of the probability; easy to explain
  roc_auc             how well bookings are ranked above non-bookings (0.5 = random)
  average_precision   ranking quality focused on the rare booked nights
  calibration         per probability band: mean prediction vs share actually booked.
                      Prices are chosen from the probabilities, so they must mean what they say.
  at-risk flags       nights below the risk threshold: how many truly stayed empty (precision),
                      and how many booked nights were wrongly flagged
"""
import numpy as np
import pandas as pd

EPS = 1e-7


def log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def roc_auc(y, p) -> float:
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(p, dtype=np.float64)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, p) -> float:
    """Area under the precision-recall steps, one step per distinct score."""
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        return float("nan")
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    last_of_tie = np.r_[p[1:] != p[:-1], True]          # end of each group of equal scores
    tp = np.cumsum(y)[last_of_tie]
    seen = np.arange(1, len(y) + 1)[last_of_tie]
    precision = tp / seen
    recall_step = np.diff(np.r_[0, tp]) / y.sum()
    return float((precision * recall_step).sum())


def calibration_table(y, p, bins: int) -> pd.DataFrame:
    """Equal-count bands of predicted probability."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=np.float64), "p": np.asarray(p, dtype=np.float64)})
    df["band"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    t = df.groupby("band").agg(rows=("y", "size"), mean_predicted=("p", "mean"), share_booked=("y", "mean"))
    return t.reset_index(drop=True)


def expected_calibration_error(y, p, bins: int) -> float:
    t = calibration_table(y, p, bins)
    return float((t["rows"] * (t["mean_predicted"] - t["share_booked"]).abs()).sum() / t["rows"].sum())


def at_risk(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(p) < threshold
    return {
        "threshold": threshold,
        "flagged_share": round(float(flagged.mean()), 4),
        "flagged_that_stayed_empty": round(float((~y[flagged]).mean()), 4) if flagged.any() else None,
        "booked_nights_wrongly_flagged": round(float(flagged[y].mean()), 4) if y.any() else None,
    }


def evaluate(y, p, cfg) -> dict:
    e = cfg.evaluate
    return {
        "rows": int(len(y)),
        "booked_share": round(float(np.mean(y)), 4),
        "mean_predicted": round(float(np.mean(p)), 4),
        "log_loss": round(log_loss(y, p), 5),
        "brier": round(brier(y, p), 5),
        "roc_auc": round(roc_auc(y, p), 4),
        "average_precision": round(average_precision(y, p), 4),
        "calibration_error": round(expected_calibration_error(y, p, e["calibration_bins"]), 4),
        "at_risk": at_risk(y, p, e["risk_threshold"]),
    }
