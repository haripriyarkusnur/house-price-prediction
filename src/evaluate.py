"""Regression metrics, rupee formatting and diagnostic plots."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

LAKH = 100_000
CRORE = 10_000_000


def format_inr(amount):
    """Rupees the Indian way: 85,00,000 -> '₹85.0 L', 1,25,00,000 -> '₹1.25 Cr'."""
    amount = float(amount)
    sign = "-" if amount < 0 else ""
    amount = abs(amount)
    if amount >= CRORE:
        return f"{sign}₹{amount / CRORE:.2f} Cr"
    if amount >= LAKH:
        return f"{sign}₹{amount / LAKH:.1f} L"
    return f"{sign}₹{amount:,.0f}"


def regression_metrics(y_true, y_pred):
    """MAE and RMSE are in rupees (MSE in rupees squared). R² has no unit.

    Typical % error = the median of |actual - predicted| / actual. Half of all flats
    are predicted closer than this, half further away.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "median_pct_error": float(np.median(np.abs(y_true - y_pred) / y_true) * 100),
    }


def print_metrics(metrics, title="Metrics"):
    print(title)
    print(f"  MAE  : {format_inr(metrics['MAE'])}")
    print(f"  RMSE : {format_inr(metrics['RMSE'])}")
    print(f"  MSE  : {metrics['MSE']:.3e}  (rupees squared)")
    print(f"  R²   : {metrics['R2']:.3f}")
    print(f"  Typical error: {metrics['median_pct_error']:.1f}% of the price")


def rupee_log_axis(ax, axis="both"):
    """Log-scale axis labelled the Indian way: ₹20.0 L, ₹1.00 Cr, ₹10.00 Cr ..."""
    ticks = [20 * LAKH, 50 * LAKH, CRORE, 2 * CRORE, 5 * CRORE, 10 * CRORE, 20 * CRORE, 50 * CRORE]
    fmt = plt.FuncFormatter(lambda v, _: format_inr(v))
    for name in ("x", "y"):
        if axis in (name, "both"):
            getattr(ax, f"set_{name}scale")("log")
            target = getattr(ax, f"{name}axis")
            target.set_major_locator(plt.FixedLocator(ticks))
            target.set_major_formatter(fmt)
            target.set_minor_formatter(plt.NullFormatter())


def plot_actual_vs_predicted(y_true, y_pred, ax=None, title="Actual vs predicted"):
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    ax.scatter(y_true, y_pred, alpha=0.3, s=10)
    low = min(np.min(y_true), np.min(y_pred))
    high = max(np.max(y_true), np.max(y_pred))
    ax.plot([low, high], [low, high], color="red", linestyle="--", label="perfect prediction")
    rupee_log_axis(ax)
    ax.set_xlim(low * 0.9, high * 1.1)
    ax.set_ylim(low * 0.9, high * 1.1)
    ax.set_xlabel("Actual price (log scale)")
    ax.set_ylabel("Predicted price (log scale)")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_residuals(y_true, y_pred, ax=None, title="Error in % (actual vs predicted)"):
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    y_true = np.asarray(y_true, dtype=float)
    pct = (np.asarray(y_pred) - y_true) / y_true * 100
    ax.hist(np.clip(pct, -100, 200), bins=60)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Prediction error (% of actual price; over +200% shown at +200%)")
    ax.set_ylabel("Number of flats")
    ax.set_title(title)
    return ax
