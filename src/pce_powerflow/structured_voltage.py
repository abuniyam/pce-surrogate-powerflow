"""Training-only critical-node screening and paired overvoltage metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def select_critical_nodes(train_voltages):
    """Select all nodes attaining the largest voltage on training scenarios.

    Exact ties are included; do not pass validation or reference voltages.
    The selected set is empirical, not a guarantee of network-wide coverage.
    """
    v = np.asarray(train_voltages, dtype=float)
    if v.ndim != 2 or min(v.shape) < 1 or not np.isfinite(v).all():
        raise ValueError("Expected a finite nonempty scenario-by-node matrix")
    return np.flatnonzero(np.any(v == v.max(axis=1, keepdims=True), axis=0))


def overvoltage_metrics(truth, predicted, threshold=253.0):
    """Paired prediction and exceedance metrics; percentages use all samples."""
    truth, predicted = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if truth.ndim != 1 or truth.shape != predicted.shape or len(truth) < 2:
        raise ValueError("Expected matching one-dimensional arrays")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite predictions or reference")
    actual, estimated = truth > threshold, predicted > threshold
    rmse = float(np.sqrt(np.mean((truth-predicted)**2)))
    std = float(np.std(truth, ddof=1))
    return dict(rmse_v=rmse, nrmse_pct=100*rmse/std if std else float("nan"),
                mean_bias_v=float(np.mean(predicted-truth)),
                ks=float(ks_2samp(truth,predicted).statistic),
                reference_p95_v=float(np.quantile(truth,.95)),
                predicted_p95_v=float(np.quantile(predicted,.95)),
                reference_risk_pct=float(100*actual.mean()),
                predicted_risk_pct=float(100*estimated.mean()),
                missed_pct=float(100*np.mean(actual & ~estimated)),
                false_alarm_pct=float(100*np.mean(~actual & estimated)),
                recall_pct=float(100*np.sum(actual & estimated)/actual.sum()) if actual.any() else float("nan"))
